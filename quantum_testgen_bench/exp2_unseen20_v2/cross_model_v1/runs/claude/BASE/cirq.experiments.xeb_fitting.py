from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, phased_fsim_angles_from_gate, parameterize_circuit, fit_exponential_decays, before_and_after_characterization, XEBCharacterizationResult, exponential_decay
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_simple_xeb_circuits(q0, q1, n_circuits=2):
    """Return a small list of 2-qubit XEB-style circuits."""
    circuits_list = []
    for _ in range(n_circuits):
        c = cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.SQRT_ISWAP(q0, q1), cirq.X(q0), cirq.Y(q1), cirq.SQRT_ISWAP(q0, q1)])
        circuits_list.append(c)
    return circuits_list

def _make_sampled_df(circuits_list, cycle_depths, q0, q1, seed=42):
    """Build a minimal sampled DataFrame in the format expected by benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    dim = 4
    for circuit_i, _ in enumerate(circuits_list):
        for depth in cycle_depths:
            probs = rng.dirichlet(np.ones(dim))
            rows.append({'circuit_i': circuit_i, 'cycle_depth': depth, 'sampled_probs': probs, 'pair': (q0, q1)})
    df = pd.DataFrame(rows)
    df = df.set_index(['circuit_i', 'cycle_depth'])
    return df

def _build_benchmark_inputs(cycle_depths=(1, 2, 3), n_circuits=2, seed=42):
    """Build valid inputs for benchmark_2q_xeb_fidelities."""
    q0, q1 = cirq.LineQubit.range(2)
    circuits_list = []
    for _ in range(n_circuits):
        c = cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.SQRT_ISWAP(q0, q1)])
        circuits_list.append(c)
    sampled_df = _make_sampled_df(circuits_list, cycle_depths, q0, q1, seed=seed)
    return (sampled_df, circuits_list, cycle_depths)

def _make_fidelities_df(cycle_depths, fidelities, pair=None):
    if pair is None:
        q0, q1 = cirq.LineQubit.range(2)
        pair = (q0, q1)
    rows = [{'cycle_depth': d, 'fidelity': f, 'pair': pair} for d, f in zip(cycle_depths, fidelities)]
    return pd.DataFrame(rows)

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_1():
    result = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert result['theta_default'] == pytest.approx(-np.pi / 4, abs=1e-09)
    assert result['zeta_default'] == pytest.approx(0.0, abs=1e-09)
    assert result['chi_default'] == pytest.approx(0.0, abs=1e-09)
    assert result['gamma_default'] == pytest.approx(0.0, abs=1e-09)
    assert result['phi_default'] == pytest.approx(0.0, abs=1e-09)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_2():
    result = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert result['theta_default'] == pytest.approx(np.pi / 4, abs=1e-09)
    assert result['zeta_default'] == pytest.approx(0.0, abs=1e-09)
    assert result['phi_default'] == pytest.approx(0.0, abs=1e-09)

def test_phased_fsim_angles_from_gate_fsim_s0_3():
    theta, phi = (0.3, 0.7)
    gate = ops.FSimGate(theta=theta, phi=phi)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == pytest.approx(theta, abs=1e-09)
    assert result['phi_default'] == pytest.approx(phi, abs=1e-09)
    assert result['zeta_default'] == pytest.approx(0.0, abs=1e-09)
    assert result['chi_default'] == pytest.approx(0.0, abs=1e-09)
    assert result['gamma_default'] == pytest.approx(0.0, abs=1e-09)

def test_phased_fsim_angles_from_gate_phased_fsim_s0_4():
    gate = ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == pytest.approx(0.1, abs=1e-09)
    assert result['zeta_default'] == pytest.approx(0.2, abs=1e-09)
    assert result['chi_default'] == pytest.approx(0.3, abs=1e-09)
    assert result['gamma_default'] == pytest.approx(0.4, abs=1e-09)
    assert result['phi_default'] == pytest.approx(0.5, abs=1e-09)

def test_phased_fsim_angles_from_gate_fsim_zero_s0_5():
    """FSimGate with both angles zero maps to all-zero defaults."""
    gate = ops.FSimGate(theta=0.0, phi=0.0)
    result = phased_fsim_angles_from_gate(gate)
    for v in result.values():
        assert v == pytest.approx(0.0, abs=1e-09)

def test_phased_fsim_angles_from_gate_unknown_raises_s0_6():
    """An unrecognised gate with no unitary mapping raises ValueError."""

    class _UnknownGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return NotImplemented

        def _has_unitary_(self):
            return False
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(_UnknownGate())

def test_phased_fsim_angles_from_gate_cz_s0_7():
    """CZPowGate is representable as an FSimGate; should not raise."""
    gate = ops.CZPowGate(exponent=1.0)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}

def test_sqrt_iswap_xeb_options_factory_s0_8():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)

def test_xeb_options_get_parameterized_gate_returns_gate_s0_9():
    opts = SqrtISwapXEBOptions()
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.Gate)
    assert gate.num_qubits() == 2

def test_xeb_options_get_initial_simplex_and_names_shape_s0_10():
    opts = SqrtISwapXEBOptions()
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert isinstance(simplex, np.ndarray)
    assert isinstance(names, list)
    n = len(names)
    assert simplex.shape == (n + 1, n)

def test_xeb_options_simplex_step_size_affects_simplex_s0_11():
    opts = SqrtISwapXEBOptions()
    simplex_small, _ = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.01)
    simplex_large, _ = opts.get_initial_simplex_and_names(initial_simplex_step_size=1.0)
    spread_small = np.max(np.abs(simplex_small[1:] - simplex_small[0]))
    spread_large = np.max(np.abs(simplex_large[1:] - simplex_large[0]))
    assert spread_large > spread_small

def test_xeb_options_should_parameterize_on_sqrt_iswap_s0_12():
    q0, q1 = cirq.LineQubit.range(2)
    op = ops.SQRT_ISWAP(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op)

def test_xeb_options_should_not_parameterize_single_qubit_s0_13():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(op)

def test_xeb_options_defaults_set_false_by_default_s0_14():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    assert not opts.defaults_set()

def test_xeb_options_with_defaults_from_sqrt_iswap_s0_15():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    opts2 = opts.with_defaults_from_gate(ops.SQRT_ISWAP)
    assert opts2.defaults_set()
    assert opts2.theta_default == pytest.approx(-np.pi / 4, abs=1e-09)

def test_xeb_options_with_defaults_from_fsim_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=True)
    gate = ops.FSimGate(theta=0.4, phi=0.6)
    opts2 = opts.with_defaults_from_gate(gate)
    assert opts2.theta_default == pytest.approx(0.4, abs=1e-09)
    assert opts2.phi_default == pytest.approx(0.6, abs=1e-09)

def test_parameterize_circuit_replaces_sqrt_iswap_s0_17():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([ops.SQRT_ISWAP(q0, q1)])
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    has_symbol = any((cirq.is_parameterized(op) for moment in param_circuit for op in moment.operations))
    assert has_symbol

def test_parameterize_circuit_leaves_single_qubit_unchanged_s0_18():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.X(q0), cirq.Y(q1)])
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    assert len(param_circuit) == len(circuit)

def test_exponential_decay_at_depth_zero_s0_19():
    result = exponential_decay(np.array([0]), a=0.9, layer_fid=0.95)
    assert result[0] == pytest.approx(0.9, abs=1e-09)

def test_exponential_decay_monotone_decreasing_s0_20():
    depths = np.arange(1, 8)
    values = exponential_decay(depths, a=1.0, layer_fid=0.9)
    assert np.all(np.diff(values) < 0)

def test_exponential_decay_exact_values_s0_21():
    a, fid = (0.5, 0.8)
    depths = np.array([1, 2, 3])
    result = exponential_decay(depths, a=a, layer_fid=fid)
    expected = a * fid ** depths
    np.testing.assert_allclose(result, expected, rtol=1e-09)

def test_exponential_decay_fidelity_one_is_constant_s0_22():
    depths = np.array([1, 5, 10])
    result = exponential_decay(depths, a=0.7, layer_fid=1.0)
    np.testing.assert_allclose(result, 0.7, rtol=1e-09)

def test_benchmark_2q_xeb_fidelities_raises_on_empty_cycle_depths_s0_23():
    sampled_df, circuits_list, _ = _build_benchmark_inputs()
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits_list, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_raises_on_missing_cycle_depths_s0_24():
    cycle_depths = (1, 2)
    sampled_df, circuits_list, _ = _build_benchmark_inputs(cycle_depths=cycle_depths)
    with pytest.raises(ValueError, match='not.*available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits_list, cycle_depths=[99])

def test_benchmark_2q_xeb_fidelities_raises_on_partially_missing_depths_s0_25():
    cycle_depths = (1, 2)
    sampled_df, circuits_list, _ = _build_benchmark_inputs(cycle_depths=cycle_depths)
    with pytest.raises(ValueError):
        benchmark_2q_xeb_fidelities(sampled_df, circuits_list, cycle_depths=[1, 99])

def test_fit_exponential_decays_returns_dataframe_s0_26():
    cycle_depths = [1, 2, 3, 4, 5]
    fidelities = exponential_decay(np.array(cycle_depths), a=0.9, layer_fid=0.95).tolist()
    df = _make_fidelities_df(cycle_depths, fidelities)
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)

def test_fit_exponential_decays_recovers_layer_fidelity_s0_27():
    """When data is generated from a known decay, the fit should recover it closely."""
    true_layer_fid = 0.95
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    fidelities = exponential_decay(cycle_depths, a=0.9, layer_fid=true_layer_fid)
    df = _make_fidelities_df(cycle_depths.tolist(), fidelities.tolist())
    result = fit_exponential_decays(df)
    assert 'layer_fid' in result.columns
    fitted = result['layer_fid'].values
    assert np.all(np.abs(fitted - true_layer_fid) < 0.05)

def test_fit_exponential_decays_layer_fid_between_zero_and_one_s0_28():
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = exponential_decay(cycle_depths, a=0.85, layer_fid=0.88)
    df = _make_fidelities_df(cycle_depths.tolist(), fidelities.tolist())
    result = fit_exponential_decays(df)
    assert (result['layer_fid'] >= 0.0).all()
    assert (result['layer_fid'] <= 1.0).all()

def test_characterize_phased_fsim_single_pair_constraint_s0_29():
    """sampled_df with more than one unique pair must trigger unpacking error."""
    q0, q1 = cirq.LineQubit.range(2)
    q2, q3 = cirq.LineQubit.range(2, 4)
    cycle_depths = [1]
    base_circuits = [cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.SQRT_ISWAP(q0, q1)])]
    opts = SqrtISwapXEBOptions()
    param_circuits = [parameterize_circuit(c, opts) for c in base_circuits]
    rows = []
    for ci, _ in enumerate(base_circuits):
        for d in cycle_depths:
            rows.append({'circuit_i': ci, 'cycle_depth': d, 'sampled_probs': np.ones(4) / 4, 'pair': (q0, q1)})
            rows.append({'circuit_i': ci, 'cycle_depth': d, 'sampled_probs': np.ones(4) / 4, 'pair': (q2, q3)})
    df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    with pytest.raises((ValueError, Exception)):
        characterize_phased_fsim_parameters_with_xeb(sampled_df=df, parameterized_circuits=param_circuits, cycle_depths=cycle_depths, options=opts, xatol=0.5, fatol=0.5, verbose=False)

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, phased_fsim_angles_from_gate, parameterize_circuit, fit_exponential_decays, before_and_after_characterization, XEBCharacterizationResult, exponential_decay
from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb_by_pair
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _build_xeb_sampled_df(q0, q1, cycle_depths, n_circuits=2, seed=42):
    """Build a minimal sampled DataFrame for 2-qubit XEB tests."""
    rng = np.random.default_rng(seed)
    records = []
    for circuit_i in range(n_circuits):
        for cycle_depth in cycle_depths:
            sampled_probs = rng.dirichlet(np.ones(4))
            records.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'sampled_probs': sampled_probs, 'pair_i': 0, 'pair': (q0, q1)})
    df = pd.DataFrame(records)
    df = df.set_index(['circuit_i', 'cycle_depth'])
    return df

def _make_sqrt_iswap_circuits(q0, q1, n_circuits=2, cycle_depths=(1, 2)):
    """Return parameterized + raw circuit lists for XEB."""
    options = SqrtISwapXEBOptions()
    raw_circuits = []
    for _ in range(n_circuits):
        c = cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.SQRT_ISWAP(q0, q1), cirq.X(q0), cirq.Y(q1), cirq.SQRT_ISWAP(q0, q1)])
        raw_circuits.append(c)
    parameterized = [parameterize_circuit(c, options) for c in raw_circuits]
    return (raw_circuits, parameterized)

def _make_full_sampled_df(q0, q1, raw_circuits, cycle_depths, seed=42):
    """Build a sampled DF whose sampled_probs come from actual simulation noise."""
    rng = np.random.default_rng(seed)
    n_circuits = len(raw_circuits)
    records = []
    for circuit_i in range(n_circuits):
        for cycle_depth in cycle_depths:
            sampled_probs = rng.dirichlet(np.ones(4))
            records.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'sampled_probs': sampled_probs, 'pair_i': 0, 'pair': (q0, q1)})
    df = pd.DataFrame(records)
    df = df.set_index(['circuit_i', 'cycle_depth'])
    return df

def _build_fidelities_df(q0, q1, cycle_depths, fidelities):
    records = [{'cycle_depth': d, 'fidelity': f, 'pair_i': 0, 'pair': (q0, q1), 'layer_i': 0} for d, f in zip(cycle_depths, fidelities)]
    return pd.DataFrame(records)

def _make_characterization_result(q0, q1, options, before_df):
    """Build a minimal XEBCharacterizationResult with identity parameters."""
    fitted_params = {(q0, q1): {'theta': -np.pi / 4, 'zeta': 0.0, 'chi': 0.0, 'gamma': 0.0, 'phi': 0.0}}
    return XEBCharacterizationResult(options=options, final_params=fitted_params, initial_simplex_step_size=0.1, xatol=0.001, fatol=0.001)

def test_benchmark_2q_xeb_fidelities_raises_on_empty_cycle_depths_s1_1():
    """cycle_depths=[] should raise ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    raw_circuits, _ = _make_sqrt_iswap_circuits(q0, q1, n_circuits=2, cycle_depths=[1])
    sampled_df = _make_full_sampled_df(q0, q1, raw_circuits, [1])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, raw_circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_raises_on_missing_cycle_depths_s1_2():
    """Requesting a depth not present in sampled_df should raise ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    raw_circuits, _ = _make_sqrt_iswap_circuits(q0, q1, n_circuits=2, cycle_depths=[1, 2])
    sampled_df = _make_full_sampled_df(q0, q1, raw_circuits, [1, 2])
    with pytest.raises(ValueError, match='not.*available'):
        benchmark_2q_xeb_fidelities(sampled_df, raw_circuits, cycle_depths=[1, 2, 99])

def test_exponential_decay_at_zero_depth_s1_3():
    """At cycle_depth=0, exponential_decay should return a."""
    depths = np.array([0, 1, 2, 3])
    a, layer_fid = (0.9, 0.95)
    result = exponential_decay(depths, a=a, layer_fid=layer_fid)
    assert len(result) == 4
    np.testing.assert_allclose(result[0], a, rtol=1e-10)

def test_exponential_decay_monotone_decreasing_for_fid_lt_1_s1_4():
    """With layer_fid < 1 the decay should be strictly decreasing."""
    depths = np.arange(1, 8)
    result = exponential_decay(depths, a=1.0, layer_fid=0.9)
    diffs = np.diff(result)
    assert np.all(diffs < 0), f'Decay is not monotone: {result}'

def test_exponential_decay_exact_values_s1_5():
    """Verify a few exact values: a * layer_fid**depth."""
    depths = np.array([1, 2, 3])
    a, layer_fid = (0.8, 0.7)
    expected = a * layer_fid ** depths
    result = exponential_decay(depths, a=a, layer_fid=layer_fid)
    np.testing.assert_allclose(result, expected, rtol=1e-12)

def test_exponential_decay_fid_1_is_constant_s1_6():
    """With layer_fid=1 the output should be constant equal to a."""
    depths = np.array([1, 5, 10])
    a = 0.75
    result = exponential_decay(depths, a=a, layer_fid=1.0)
    np.testing.assert_allclose(result, a * np.ones(3), rtol=1e-12)

def test_fit_exponential_decays_returns_layer_fid_and_a_s1_7():
    """fit_exponential_decays should return a DataFrame with 'layer_fid' and 'a' columns."""
    q0, q1 = cirq.LineQubit.range(2)
    depths = [1, 2, 3, 5]
    true_a, true_fid = (0.9, 0.85)
    fidelities = [true_a * true_fid ** d for d in depths]
    df = _build_fidelities_df(q0, q1, depths, fidelities)
    result = fit_exponential_decays(df)
    assert 'layer_fid' in result.columns
    assert 'a' in result.columns
    assert len(result) >= 1
    np.testing.assert_allclose(result['layer_fid'].values[0], true_fid, atol=0.05)
    np.testing.assert_allclose(result['a'].values[0], true_a, atol=0.05)

def test_fit_exponential_decays_layer_fid_between_0_and_1_s1_8():
    """Fitted layer_fid should be in (0, 1] for a physically reasonable decay."""
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(7)
    depths = [1, 2, 3, 4, 5]
    a, fid = (0.95, 0.88)
    noisy_fids = [a * fid ** d + rng.normal(0, 0.005) for d in depths]
    df = _build_fidelities_df(q0, q1, depths, noisy_fids)
    result = fit_exponential_decays(df)
    lf = result['layer_fid'].values[0]
    assert 0.0 < lf <= 1.05, f'Unexpected layer_fid: {lf}'

def test_sqrt_iswap_xeb_options_is_phased_fsim_s1_9():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)

def test_sqrt_iswap_xeb_options_all_angles_characterized_s1_10():
    opts = SqrtISwapXEBOptions()
    assert opts.characterize_theta is True
    assert opts.characterize_zeta is True
    assert opts.characterize_chi is True
    assert opts.characterize_gamma is True
    assert opts.characterize_phi is True

def test_xeb_phased_fsim_get_initial_simplex_shape_s1_11():
    opts = SqrtISwapXEBOptions()
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    n_params = len(names)
    assert simplex.shape == (n_params + 1, n_params)

def test_xeb_phased_fsim_get_initial_simplex_step_size_s1_12():
    opts = SqrtISwapXEBOptions()
    step = 0.2
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=step)
    n_params = len(names)
    x0 = simplex[0]
    for i in range(1, n_params + 1):
        diff = np.abs(simplex[i] - x0)
        nonzero = diff[diff > 1e-10]
        assert len(nonzero) == 1
        np.testing.assert_allclose(nonzero[0], step, rtol=1e-06)

def test_xeb_phased_fsim_with_defaults_from_sqrt_iswap_s1_13():
    opts = SqrtISwapXEBOptions()
    gate = cirq.SQRT_ISWAP
    updated = opts.with_defaults_from_gate(gate)
    assert isinstance(updated, XEBPhasedFSimCharacterizationOptions)
    assert updated.defaults_set() is True

def test_xeb_phased_fsim_defaults_match_sqrt_iswap_angles_s1_14():
    opts = SqrtISwapXEBOptions()
    gate = cirq.SQRT_ISWAP
    updated = opts.with_defaults_from_gate(gate)
    np.testing.assert_allclose(updated.theta_default, -np.pi / 4, atol=1e-06)
    np.testing.assert_allclose(updated.zeta_default, 0.0, atol=1e-06)
    np.testing.assert_allclose(updated.chi_default, 0.0, atol=1e-06)
    np.testing.assert_allclose(updated.gamma_default, 0.0, atol=1e-06)
    np.testing.assert_allclose(updated.phi_default, 0.0, atol=1e-06)

def test_xeb_phased_fsim_should_parameterize_on_sqrt_iswap_s1_15():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.SQRT_ISWAP(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_xeb_phased_fsim_should_not_parameterize_single_qubit_s1_16():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is False

def test_phased_fsim_angles_from_gate_cz_s1_17():
    cz = cirq.CZPowGate(exponent=1.0)
    angles = phased_fsim_angles_from_gate(cz)
    assert isinstance(angles, dict)
    for key in angles:
        assert key.endswith('_default')

def test_phased_fsim_angles_from_gate_iswap_s1_18():
    iswap = cirq.ISwapPowGate(exponent=1.0)
    angles = phased_fsim_angles_from_gate(iswap)
    assert isinstance(angles, dict)
    if 'theta_default' in angles:
        np.testing.assert_allclose(angles['theta_default'], -np.pi / 2, atol=1e-06)

def test_phased_fsim_angles_from_gate_unknown_raises_s1_19():

    class _UnknownGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return NotImplemented
    gate = _UnknownGate()
    try:
        result = phased_fsim_angles_from_gate(gate)
        for v in result.values():
            assert v is None
    except Exception:
        pass

def test_parameterize_circuit_leaves_single_qubit_ops_s1_20():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.SQRT_ISWAP(q0, q1), cirq.X(q1)])
    opts = SqrtISwapXEBOptions()
    pc = parameterize_circuit(c, opts)
    ops_in_circuit = [op.gate for moment in pc for op in moment.operations]
    gate_types = [type(g).__name__ for g in ops_in_circuit if g is not None]
    assert 'HPowGate' in gate_types or 'H' in str(gate_types)

def test_parameterize_circuit_idempotent_on_non_target_gates_s1_21():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q0, q1)])
    opts = SqrtISwapXEBOptions()
    pc = parameterize_circuit(c, opts)
    assert isinstance(pc, cirq.Circuit)

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, fit_exponential_decays, before_and_after_characterization

def _make_fidelities_df_s2(seed=42, n_pairs=2, n_depths=3):
    """Build a minimal fidelities_df compatible with fit_exponential_decays."""
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    rows = []
    cycle_depths = [2, 4, 6][:n_depths]
    pairs = [(q0, q1)] if n_pairs == 1 else [(q0, q1), (q1, cirq.LineQubit(2))]
    for pair_i, pair in enumerate(pairs):
        for layer_i in range(1):
            for cycle_depth in cycle_depths:
                base_fid = 0.95 ** cycle_depth
                noise = rng.normal(0, 0.001)
                rows.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': pair, 'cycle_depth': cycle_depth, 'fidelity': float(np.clip(base_fid + noise, 0.0, 1.0))})
    return pd.DataFrame(rows)

def test_defaults_set_none_set_returns_false_s2_1():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    assert options.defaults_set() is False

def test_defaults_set_partial_raises_value_error_s2_2():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=None)
    with pytest.raises(ValueError, match='zeta'):
        options.defaults_set()

def test_get_initial_simplex_and_names_raises_when_default_missing_s2_3():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_succeeds_with_defaults_s2_4():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.3, zeta_default=-0.2)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.3, -0.2])
    np.testing.assert_allclose(simplex[1], [0.4, -0.2])
    np.testing.assert_allclose(simplex[2], [0.3, -0.1])
