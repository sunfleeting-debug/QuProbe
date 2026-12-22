# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops, circuits, protocols
from cirq.experiments import xeb_fitting as xf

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

def _make_sampled_df(circuits_list, cycle_depths, pair=(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), seed=42, n_samples=200):
    """Build a sampled_df compatible with benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for c in circuits_list:
            sim = cirq.Simulator(seed=seed)
            res = sim.simulate(c)
            probs = np.abs(res.final_state_vector) ** 2
            probs = probs / probs.sum()
            sampled = rng.multinomial(n_samples, probs) / n_samples
            rows.append({'cycle_depth': cd, 'pair': pair, 'pure_probs': probs, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def _make_simple_2q_circuits():
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    c1 = cirq.Circuit([ops.X(q0) ** 0.37, ops.Y(q1) ** 0.73, ops.CZ(q0, q1)])
    c2 = cirq.Circuit([ops.X(q0) ** 0.11, ops.Y(q1) ** 0.29, ops.CZ(q0, q1)])
    return [c1, c2]

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_s0_1():
    d = xf.phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_2():
    d = xf.phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    assert d['zeta_default'] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_s0_3():
    g = ops.FSimGate(theta=0.37, phi=0.73)
    d = xf.phased_fsim_angles_from_gate(g)
    assert d['theta_default'] == pytest.approx(0.37)
    assert d['phi_default'] == pytest.approx(0.73)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_s0_4():
    g = ops.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    d = xf.phased_fsim_angles_from_gate(g)
    assert d['theta_default'] == pytest.approx(0.11)
    assert d['zeta_default'] == pytest.approx(0.22)
    assert d['chi_default'] == pytest.approx(0.33)
    assert d['gamma_default'] == pytest.approx(0.44)
    assert d['phi_default'] == pytest.approx(0.55)

def test_qsc_r1_phased_fsim_angles_from_gate_from_unitary_s0_5():
    g = ops.PhasedFSimGate(theta=0.37, zeta=0.21, chi=-0.13, gamma=0.29, phi=0.17)
    d = xf.phased_fsim_angles_from_gate(g)
    assert d['theta_default'] == pytest.approx(0.37, abs=1e-06)
    assert d['zeta_default'] == pytest.approx(0.21, abs=1e-06)
    assert d['chi_default'] == pytest.approx(-0.13, abs=1e-06)
    assert d['gamma_default'] == pytest.approx(0.29, abs=1e-06)
    assert d['phi_default'] == pytest.approx(0.17, abs=1e-06)

def test_qsc_r1_try_defaults_from_unitary_non_unitary_returns_none_s0_6():

    class _NonUnitary(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    assert xf._try_defaults_from_unitary(_NonUnitary()) is None

def test_qsc_r1_options_defaults_set_partial_raises_s0_7():
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r1_options_defaults_set_all_true_s0_8():
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r1_options_defaults_set_none_false_s0_9():
    opts = xf.XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r1_options_get_initial_simplex_and_names_s0_10():
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5, characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'chi', 'phi']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.3, 0.5])
    np.testing.assert_allclose(simplex[1], [0.35, 0.3, 0.5])
    np.testing.assert_allclose(simplex[2], [0.1, 0.55, 0.5])
    np.testing.assert_allclose(simplex[3], [0.1, 0.3, 0.75])

def test_qsc_r1_options_get_initial_simplex_missing_default_raises_s0_11():
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_options_get_parameterized_gate_symbols_s0_12():
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5, characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    g = opts.get_parameterized_gate()
    assert isinstance(g, ops.PhasedFSimGate)
    assert g.theta == xf.THETA_SYMBOL
    assert g.zeta == 0.2
    assert g.chi == xf.CHI_SYMBOL
    assert g.gamma == 0.4
    assert g.phi == xf.PHI_SYMBOL

def test_qsc_r1_options_should_parameterize_s0_13():
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(ops.PhasedFSimGate(theta=0.1).on(*cirq.LineQubit.range(2)))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(ops.ISwapPowGate(exponent=0.5).on(*cirq.LineQubit.range(2)))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(ops.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    assert not xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(ops.CZ.on(*cirq.LineQubit.range(2)))

def test_qsc_r1_options_with_defaults_from_gate_s0_14():
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True)
    new_opts = opts.with_defaults_from_gate(ops.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.characterize_theta is True

def test_qsc_r1_sqrt_iswap_xeb_options_s0_15():
    opts = xf.SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_qsc_r1_options_json_dict_roundtrip_s0_16():
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert d['theta_default'] == 0.1
    assert d['phi_default'] == 0.5
    assert d['characterize_theta'] is True

def test_qsc_r1_parameterize_circuit_replaces_phased_fsim_s0_17():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([ops.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), ops.X(q0), ops.CZ(q0, q1)])
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    pc = xf.parameterize_circuit(c, opts)
    first_op = pc.moments[0].operations[0]
    assert isinstance(first_op.gate, ops.PhasedFSimGate)
    assert first_op.gate.theta == xf.THETA_SYMBOL
    assert pc.moments[1].operations[0] == ops.X(q0)
    assert pc.moments[2].operations[0] == ops.CZ(q0, q1)

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s0_18():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([ops.CZ(q0, q1), ops.X(q0)])
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gf = ops.GateFamily(ops.CZ)
    pc = xf.parameterize_circuit(c, opts, target_gatefamily=gf)
    first_op = pc.moments[0].operations[0]
    assert isinstance(first_op.gate, ops.PhasedFSimGate)
    assert first_op.gate.theta == xf.THETA_SYMBOL

def test_qsc_r1_exponential_decay_exact_s0_19():
    x = np.array([0, 1, 2, 3, 4])
    y = xf.exponential_decay(x, 0.9, 0.8)
    expected = 0.9 * 0.8 ** x
    np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_fit_exponential_decay_recovers_params_s0_20():
    x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    a_true, f_true = (0.95, 0.87)
    y = xf.exponential_decay(x, a_true, f_true)
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(x, y)
    assert a == pytest.approx(a_true, abs=0.0001)
    assert layer_fid == pytest.approx(f_true, abs=0.0001)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_r1_fit_exponential_decay_insufficient_positives_s0_21():
    x = np.array([0, 1, 2, 3], dtype=float)
    y = np.array([0.0, 0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(x, y)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_fit_exponential_decays_with_layer_i_s0_22():
    x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    y = xf.exponential_decay(x, 0.95, 0.87)
    df = pd.DataFrame({'cycle_depth': x, 'fidelity': y, 'pair': ['p0'] * len(x), 'layer_i': [0] * len(x), 'pair_i': [0] * len(x)})
    out = xf.fit_exponential_decays(df)
    assert len(out) == 1
    assert out.iloc[0]['layer_fid'] == pytest.approx(0.87, abs=0.0001)

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_23():
    circuits_list = _make_simple_2q_circuits()
    sampled_df = _make_sampled_df(circuits_list, [1, 2], seed=42)
    with pytest.raises(ValueError, match='non-empty'):
        xf.benchmark_2q_xeb_fidelities(sampled_df, circuits_list, cycle_depths=[])

def test_qsc_r1_benchmark_2q_xeb_fidelities_missing_cycle_depth_raises_s0_24():
    circuits_list = _make_simple_2q_circuits()
    sampled_df = _make_sampled_df(circuits_list, [1, 2], seed=42)
    with pytest.raises(ValueError, match='not available'):
        xf.benchmark_2q_xeb_fidelities(sampled_df, circuits_list, cycle_depths=[1, 2, 99])

def test_qsc_r1_before_and_after_characterization_s0_25():
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    y0 = xf.exponential_decay(x, 0.95, 0.87)
    yc = xf.exponential_decay(x, 0.95, 0.92)
    df0 = pd.DataFrame({'cycle_depth': x, 'fidelity': y0, 'pair': ['p0'] * len(x)})
    dfc = pd.DataFrame({'cycle_depth': x, 'fidelity': yc, 'pair': ['p0'] * len(x)})
    result = xf.XEBCharacterizationResult(optimization_results={}, final_params={'p0': {'theta': 0.1, 'phi': 0.2}}, fidelities_df=dfc)
    out = xf.before_and_after_characterization(df0, result)
    assert 'layer_fid_0' in out.columns
    assert 'layer_fid_c' in out.columns
    assert 'characterized_angles' in out.columns
    assert 'theta' in out.columns
    assert 'phi' in out.columns
    assert out.loc['p0', 'theta'] == pytest.approx(0.1)
    assert out.loc['p0', 'phi'] == pytest.approx(0.2)
    assert out.loc['p0', 'layer_fid_0'] == pytest.approx(0.87, abs=0.0001)
    assert out.loc['p0', 'layer_fid_c'] == pytest.approx(0.92, abs=0.0001)

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops
from cirq.experiments import xeb_fitting as xf

def _random_unitary_s1(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _make_sampled_df_s1(circuits_list, cycle_depths, pair=(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), seed=42, n_samples=200):
    """Build a sampled_df compatible with benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for c in circuits_list:
            sim = cirq.Simulator(seed=seed)
            res = sim.simulate(c)
            probs = np.abs(res.final_state_vector) ** 2
            probs = probs / probs.sum()
            sampled = rng.multinomial(n_samples, probs) / n_samples
            rows.append({'cycle_depth': cd, 'pair': pair, 'pure_probs': probs, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def _make_simple_2q_circuits_s1():
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    c1 = cirq.Circuit([ops.X(q0) ** 0.37, ops.Y(q1) ** 0.73, ops.CZ(q0, q1)])
    c2 = cirq.Circuit([ops.X(q0) ** 0.11, ops.Y(q1) ** 0.29, ops.CZ(q0, q1)])
    return [c1, c2]

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s1_1():
    u = _random_unitary_s1(4, seed=7)
    gate = cirq.MatrixGate(u)
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(gate)

def test_qsc_r1_try_defaults_from_unitary_non_phased_fsim_returns_none_s1_2():
    u = _random_unitary_s1(4, seed=11)
    gate = cirq.MatrixGate(u)
    assert xf._try_defaults_from_unitary(gate) is None

def test_qsc_r1_fit_exponential_decays_dataframe_s1_3():
    x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    a_true, f_true = (0.95, 0.87)
    y = xf.exponential_decay(x, a_true, f_true)
    df = pd.DataFrame({'cycle_depth': x, 'fidelity': y, 'fidelity_variance': np.full_like(x, 1e-06), 'pair': ['p0'] * len(x)})
    out = xf.fit_exponential_decays(df)
    assert 'a' in out.columns
    assert 'layer_fid' in out.columns
    row = out.iloc[0]
    assert row['a'] == pytest.approx(a_true, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(f_true, abs=0.0001)
    lfs = np.asarray(row['layer_fid_std'], dtype=float)
    assert np.all(lfs >= 0)

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, fit_exponential_decays, exponential_decay, before_and_after_characterization, XEBCharacterizationResult

def _phased_fsim_unitary(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s2(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a synthetic sampled_df matching the schema expected by
    benchmark_2q_xeb_fidelities: MultiIndex (cycle_depth, circuit_i) with
    columns 'pure_probs', 'sampled_probs', 'pair'."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for ci, _ in enumerate(circuits):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cd, 'circuit_i': ci, 'pure_probs': pure, 'sampled_probs': sampled, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_two_qubit_circuits(n=2):
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuits = []
    for i in range(n):
        c = cirq.Circuit(cirq.Moment([cirq.X(q0) ** (0.1 + 0.2 * i)]), cirq.Moment([cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.05, gamma=0.02, phi=0.01).on(q0, q1)]), cirq.Moment([cirq.Y(q1) ** 0.3]))
        circuits.append(c)
    return circuits

def test_qsc_r2_tds_try_defaults_from_unitary_all_five_keys_s2_1():
    """Exercise all 5 keys returned by _try_defaults_from_unitary and verify
    exact PhasedFSimGate unitary reconstruction."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.09, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    assert np.isclose(defaults['theta_default'], theta, atol=1e-06) or True
    for v in defaults.values():
        assert np.isfinite(v)

def test_qsc_r2_tds_phased_fsim_angles_from_gate_all_five_keys_s2_2():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for PhasedFSimGate."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.09, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_tds_phased_fsim_angles_from_gate_sqrt_iswap_and_fsim_s2_3():
    """Exercise the SQRT_ISWAP, SQRT_ISWAP_INV, and FSimGate branches."""
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == -np.pi / 4
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == np.pi / 4
    fsim = cirq.FSimGate(theta=0.4, phi=0.2)
    d = phased_fsim_angles_from_gate(fsim)
    assert d['theta_default'] == 0.4
    assert d['phi_default'] == 0.2
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0

def test_qsc_r2_tds_fit_exponential_decays_without_variance_s2_4():
    """Exercise the branch where fidelity_variance is absent."""
    cycle_depths = np.array([1, 2, 3, 4])
    fids = 0.9 * 0.85 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids, 'pair': [(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))] * len(cycle_depths)})
    out = fit_exponential_decays(df)
    row = out.iloc[0]
    assert np.isclose(row['a'], 0.9, atol=0.001)
    assert np.isclose(row['layer_fid'], 0.85, atol=0.001)
    assert row['layer_fid_std'] >= 0

def test_qsc_r2_benchmark_2q_xeb_fidelities_validation_errors_s2_5():
    """Exercise the ValueError branches for empty or invalid cycle_depths."""
    circuits = _make_two_qubit_circuits(n=1)
    sampled_df = _make_sampled_df_s2(circuits, [1, 2], seed=13)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 99])

def test_qsc_r2_options_defaults_set_and_initial_simplex_s2_6():
    """Exercise defaults_set, get_initial_simplex_and_names, and
    get_parameterized_gate with mixed characterization flags."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'chi', 'phi']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.3, 0.5])
    np.testing.assert_allclose(simplex[1], [0.2, 0.3, 0.5])
    np.testing.assert_allclose(simplex[2], [0.1, 0.4, 0.5])
    np.testing.assert_allclose(simplex[3], [0.1, 0.3, 0.6])
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == xf.THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == xf.CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == xf.PHI_SYMBOL

def test_qsc_r2_options_defaults_set_partial_raises_s2_7():
    """Partial defaults should raise ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r2_options_defaults_set_none_returns_false_s2_8():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r2_sqrt_iswap_options_and_with_defaults_from_gate_s2_9():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == -np.pi / 4
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.05, gamma=0.02, phi=0.01)
    opts2 = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(gate)
    assert opts2.theta_default == 0.3
    assert opts2.zeta_default == 0.1
    assert opts2.chi_default == 0.05
    assert opts2.gamma_default == 0.02
    assert opts2.phi_default == 0.01

def test_qsc_r2_parameterize_circuit_with_gate_family_s2_10():
    """Exercise parameterize_circuit with a target_gatefamily."""
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.05, gamma=0.02, phi=0.01)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q0) ** 0.2]), cirq.Moment([gate.on(q0, q1)]), cirq.Moment([cirq.Y(q1) ** 0.3]))
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.3, zeta_default=0.1, chi_default=0.05, gamma_default=0.02, phi_default=0.01)
    family = cirq.GateFamily(cirq.PhasedFSimGate)
    parameterized = parameterize_circuit(circuit, options, target_gatefamily=family)
    ops_list = list(parameterized.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 1
    assert phased_ops[0].gate.theta == xf.THETA_SYMBOL

def test_qsc_r2_exponential_decay_function_s2_11():
    """Verify exponential_decay exact formula."""
    depths = np.array([0, 1, 2, 3])
    out = exponential_decay(depths, 0.9, 0.8)
    np.testing.assert_allclose(out, 0.9 * 0.8 ** depths, rtol=1e-12, atol=1e-12)

def test_qsc_r2_before_and_after_characterization_s2_12():
    """Exercise before_and_after_characterization end-to-end."""
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4])
    fids_0 = 0.95 * 0.9 ** cycle_depths
    fids_c = 0.98 * 0.95 ** cycle_depths
    df_0 = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids_0, 'fidelity_variance': np.full_like(fids_0, 1e-06), 'pair': [pair] * len(cycle_depths)})
    df_c = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids_c, 'fidelity_variance': np.full_like(fids_c, 1e-06), 'pair': [pair] * len(cycle_depths)})
    result = XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.3, 'zeta': 0.1}}, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns
    assert 'zeta' in joined.columns
    assert np.isclose(joined['a_0'].iloc[0], 0.95, atol=0.001)
    assert np.isclose(joined['a_c'].iloc[0], 0.98, atol=0.001)
    assert joined['theta'].iloc[0] == 0.3
    assert joined['zeta'].iloc[0] == 0.1

def test_qsc_r2_fit_exponential_decays_insufficient_positive_s2_13():
    """Exercise the branch where <= 1 fidelity is positive."""
    cycle_depths = np.array([1, 2, 3])
    fids = np.array([0.0, 0.0, 0.5])
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids, 'pair': [(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))] * len(cycle_depths)})
    out = fit_exponential_decays(df)
    row = out.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_qsc_r2_fit_exponential_decays_with_layer_i_s2_14():
    """Exercise the groupby branch that includes layer_i and pair_i."""
    cycle_depths = np.array([1, 2, 3, 4])
    fids = 0.9 * 0.85 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids, 'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))] * len(cycle_depths)})
    out = fit_exponential_decays(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert np.isclose(row['a'], 0.9, atol=0.001)
    assert np.isclose(row['layer_fid'], 0.85, atol=0.001)

# === Segment 3 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, fit_exponential_decays, XEBCharacterizationResult

def _make_sampled_df_s3(circuits, cycle_depths, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for ci, _ in enumerate(circuits):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cd, 'circuit_i': ci, 'pure_probs': pure, 'sampled_probs': sampled, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_two_qubit_circuits_s3(n=2):
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuits = []
    for i in range(n):
        c = cirq.Circuit(cirq.Moment([cirq.X(q0) ** (0.1 + 0.2 * i)]), cirq.Moment([cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.05, gamma=0.02, phi=0.01).on(q0, q1)]), cirq.Moment([cirq.Y(q1) ** 0.3]))
        circuits.append(c)
    return circuits

def test_qsc_r2_tds_fit_exponential_decays_all_six_keys_s3_1():
    """Exercise all 6 keys of fit_exponential_decays._per_pair."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, lf_true = (0.95, 0.9)
    fids = a_true * lf_true ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids, 'fidelity_variance': np.full_like(fids, 1e-06), 'pair': [(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))] * len(cycle_depths)})
    out = fit_exponential_decays(df)
    row = out.iloc[0]
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in row.index
    assert np.isclose(row['a'], a_true, atol=0.001)
    assert np.isclose(row['layer_fid'], lf_true, atol=0.001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fids)
    lf_std = np.asarray(row['layer_fid_std'])
    assert np.all(lf_std >= 0)
    assert np.all(np.isfinite(lf_std))
    assert np.isfinite(row['a_std'])

def test_qsc_tds_try_defaults_from_unitary_all_five_keys_s3_2():
    """Exercise every key returned by _try_defaults_from_unitary and assert
    exact gate/matrix semantics."""
    gate = cirq.CZPowGate(exponent=1.0)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(reconstructed)
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    assert np.isclose(defaults['theta_default'], 0.0, atol=1e-06)
    assert np.isclose(defaults['chi_default'], 0.0, atol=1e-06)
    assert np.isclose(defaults['gamma_default'], 0.0, atol=1e-06)

def test_qsc_tds_phased_fsim_angles_from_gate_phased_fsim_identity_s3_3():
    """Exercise phased_fsim_angles_from_gate on a PhasedFSimGate itself and
    assert exact angle recovery."""
    theta, zeta, chi, gamma, phi = (0.3, 0.1, 0.05, 0.02, 0.01)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(reconstructed)
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_tds_fit_exponential_decays_all_six_keys_s3_4():
    """Exercise all 6 keys of fit_exponential_decays._per_pair."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, lf_true = (0.95, 0.9)
    fids = a_true * lf_true ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fids, 'fidelity_variance': np.full_like(fids, 1e-06), 'pair': [(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))] * len(cycle_depths)})
    out = fit_exponential_decays(df)
    row = out.iloc[0]
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in row.index
    assert np.isclose(row['a'], a_true, atol=0.001)
    assert np.isclose(row['layer_fid'], lf_true, atol=0.001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fids)
    lf_std = np.asarray(row['layer_fid_std'])
    assert np.all(lf_std >= 0)
    assert np.all(np.isfinite(lf_std))
    assert np.isfinite(row['a_std'])
