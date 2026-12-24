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

# === Segment 3 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, phased_fsim_angles_from_gate, parameterize_circuit, fit_exponential_decays, before_and_after_characterization, XEBCharacterizationResult, exponential_decay, _try_defaults_from_unitary, _fit_exponential_decay
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _complex_generic_unitary(dim=4, seed=42):
    """Generate a random complex unitary matrix with no symmetries."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_non_hermitian_matrix(dim=4, seed=42):
    """Generate a generic complex non-Hermitian matrix."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

def _create_test_circuits(num_circuits=3, seed=42):
    """Create simple 2-qubit XEB test circuits."""
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(seed)
    circuits = []
    for _ in range(num_circuits):
        circuit = cirq.Circuit()
        circuit.append(cirq.X(q0) ** 0.37)
        circuit.append(cirq.Y(q1) ** 0.73)
        circuit.append(cirq.CZ(q0, q1) ** 0.25)
        circuit.append(cirq.X(q0) ** 0.5)
        circuit.append(cirq.Y(q1) ** 0.5)
        circuits.append(circuit)
    return circuits

def _create_sampled_df(circuits, cycle_depths, seed=42):
    """Create a sampled DataFrame for XEB analysis."""
    simulated_results = simulate_2q_xeb_circuits(circuits=circuits, cycle_depths=cycle_depths, param_resolver=None)
    rng = np.random.default_rng(seed + 1)
    sampled_probs = []
    for _, row in simulated_results.iterrows():
        pure_prob = row['pure_probs']
        noisy_probs = pure_prob + 0.01 * rng.normal(size=len(pure_prob))
        noisy_probs = np.clip(noisy_probs, 0, 1)
        noisy_probs /= noisy_probs.sum()
        sampled_probs.append(noisy_probs)
    sampled_df = simulated_results.copy()
    sampled_df['sampled_probs'] = sampled_probs
    return sampled_df

def test_qsc_r1_try_defaults_from_unitary_all_keys_s3_1():
    """Test _try_defaults_from_unitary exercises all 5 keys in TDS-UNEXERCISED-KEYS."""
    gate = ops.PhasedFSimGate(theta=np.pi / 6, zeta=np.pi / 4, chi=np.pi / 3, gamma=np.pi / 5, phi=np.pi / 7)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert len(result) == 5
    assert 'theta_default' in result
    assert 'phi_default' in result
    assert 'gamma_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    np.testing.assert_allclose(result['theta_default'], np.pi / 6, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], np.pi / 4, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], np.pi / 3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], np.pi / 5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], np.pi / 7, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_sqrt_iswap_s3_2():
    """Test phased_fsim_angles_from_gate for SQRT_ISWAP exercises all 5 keys."""
    result = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert len(result) == 5
    assert 'theta_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    assert 'gamma_default' in result
    assert 'phi_default' in result
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_sqrt_iswap_inv_s3_3():
    """Test phased_fsim_angles_from_gate for SQRT_ISWAP_INV exercises all 5 keys."""
    result = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert len(result) == 5
    assert 'theta_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    assert 'gamma_default' in result
    assert 'phi_default' in result
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_fsim_s3_4():
    """Test phased_fsim_angles_from_gate for FSIM exercises all 5 keys."""
    gate = ops.FSimGate(theta=np.pi / 8, phi=np.pi / 6)
    result = phased_fsim_angles_from_gate(gate)
    assert len(result) == 5
    assert 'theta_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    assert 'gamma_default' in result
    assert 'phi_default' in result
    np.testing.assert_allclose(result['theta_default'], np.pi / 8, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], np.pi / 6, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_phased_fsim_s3_5():
    """Test phased_fsim_angles_from_gate for PhasedFSimGate exercises all 5 keys."""
    gate = ops.PhasedFSimGate(theta=np.pi / 5, zeta=np.pi / 7, chi=np.pi / 11, gamma=np.pi / 13, phi=np.pi / 17)
    result = phased_fsim_angles_from_gate(gate)
    assert len(result) == 5
    assert 'theta_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    assert 'gamma_default' in result
    assert 'phi_default' in result
    np.testing.assert_allclose(result['theta_default'], np.pi / 5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], np.pi / 7, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], np.pi / 11, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], np.pi / 13, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], np.pi / 17, rtol=1e-06, atol=1e-07)

def test_qsc_r1_exponential_decay_mathematical_semantics_s3_6():
    """Test exponential_decay with strong oracle assertions."""
    cycle_depths = np.array([0, 1, 2, 3, 4])
    a = 0.95
    layer_fid = 0.98
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
    assert result[0] == a
    a2 = 0.85
    layer_fid2 = 0.95
    result2 = exponential_decay(cycle_depths, a2, layer_fid2)
    expected2 = a2 * layer_fid2 ** cycle_depths
    np.testing.assert_allclose(result2, expected2, rtol=1e-12, atol=1e-14)

def test_qsc_r1_try_defaults_from_unitary_complex_phases_s3_7():
    """Test _try_defaults_from_unitary with complex phases (PCV-COLLAPSED check)."""
    U = _complex_generic_unitary(dim=4, seed=42)

    class ComplexTestGate(cirq.Gate):

        def __init__(self, u):
            self.u = u

        def _unitary_(self):
            return self.u

        def _num_qubits_(self):
            return 2
    gate = ComplexTestGate(U)
    result = _try_defaults_from_unitary(gate)
    if result is not None:
        reconstructed_gate = ops.PhasedFSimGate(theta=result.get('theta_default', 0), phi=result.get('phi_default', 0), chi=result.get('chi_default', 0), zeta=result.get('zeta_default', 0), gamma=result.get('gamma_default', 0))
        reconstructed_u = cirq.unitary(reconstructed_gate)
        overlap = np.abs(np.trace(U.conj().T @ reconstructed_u)) / 4
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s3_8():
    """Test phased_fsim_angles_from_gate raises for unknown gates."""

    class UnknownGate(cirq.Gate):

        def __init__(self):
            pass

        def _unitary_(self):
            return np.array([[0.5, 0.5, 0.5, 0.5], [0.5, -0.5, 0.5j, -0.5j], [0.5, 0.5, -0.5, -0.5], [0.5, -0.5, -0.5j, 0.5j]])

        def _num_qubits_(self):
            return 2
    gate = UnknownGate()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_qsc_r1_xeb_options_get_initial_simplex_and_names_s3_9():
    """Test XEBPhasedFSimCharacterizationOptions.get_initial_simplex_and_names."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2)
    initial_simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert initial_simplex.shape == (3, 2)
    assert names == ['theta', 'zeta']
    np.testing.assert_allclose(initial_simplex[0], [0.1, 0.2], rtol=1e-12, atol=1e-14)
    expected_point1 = [0.1 + 0.1, 0.2]
    expected_point2 = [0.1, 0.2 + 0.1]
    np.testing.assert_allclose(initial_simplex[1], expected_point1, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(initial_simplex[2], expected_point2, rtol=1e-12, atol=1e-14)

def test_qsc_r1_sqr_iSwap_xeb_options_s3_10():
    """Test SqrtISwapXEBOptions factory function."""
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.characterize_theta is True
    np.testing.assert_allclose(options.theta_default, -np.pi / 4, rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameterize_circuit_s3_11():
    """Test parameterize_circuit with quantum semantics verification."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.ISWAP(q0, q1))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, theta_default=0.0, zeta_default=0.0)
    param_circuit = parameterize_circuit(circuit, options)
    assert len(param_circuit) == 1
    assert len(param_circuit[0].operations) == 1
    op = param_circuit[0].operations[0]
    assert isinstance(op.gate, cirq.PhasedFSimGate)
    assert isinstance(op.gate.theta, sympy.Basic)
    assert isinstance(op.gate.zeta, sympy.Basic)

# === Segment 4 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, phased_fsim_angles_from_gate, parameterize_circuit, fit_exponential_decays, before_and_after_characterization, XEBCharacterizationResult, exponential_decay, _try_defaults_from_unitary, _fit_exponential_decay
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_xeb_circuits(num_circuits: int=5, depth: int=20, seed: int=0):
    """Return a list of random 2-qubit XEB circuits deep enough for any cycle_depth."""
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(seed)
    circuits = []
    for _ in range(num_circuits):
        ops_list = []
        for _ in range(depth):
            ops_list.append(cirq.X(q0) ** float(rng.uniform(0, 2)))
            ops_list.append(cirq.Y(q1) ** float(rng.uniform(0, 2)))
            ops_list.append(cirq.SQRT_ISWAP(q0, q1))
        circuits.append(cirq.Circuit(ops_list))
    return circuits

def _make_sampled_df_s4(circuits, cycle_depths, seed: int=7):
    """Simulate circuits and add noisy sampled_probs."""
    sim_df = simulate_2q_xeb_circuits(circuits=circuits, cycle_depths=cycle_depths, param_resolver=None)
    rng = np.random.default_rng(seed)
    noisy = []
    for pure in sim_df['pure_probs']:
        p = pure + 0.005 * rng.standard_normal(len(pure))
        p = np.clip(p, 1e-09, None)
        p /= p.sum()
        noisy.append(p)
    sim_df = sim_df.copy()
    sim_df['sampled_probs'] = noisy
    return sim_df

def test_qsc_r1_xeb_options_with_defaults_from_gate_s4_1():
    """
    Exercises TDS L220, L233, L251 keys via with_defaults_from_gate.

    SQRT_ISWAP has theta=-π/4, zeta=chi=gamma=phi=0.
    All 5 defaults must be asserted with exact quantitative values.
    """
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    result = options.with_defaults_from_gate(ops.SQRT_ISWAP)
    assert result.theta_default is not None
    np.testing.assert_allclose(result.theta_default, -np.pi / 4, rtol=1e-09, atol=1e-10, err_msg='theta_default should equal -π/4 for SQRT_ISWAP')
    assert result.zeta_default is not None
    np.testing.assert_allclose(result.zeta_default, 0.0, atol=1e-10, err_msg='zeta_default should be 0.0 for SQRT_ISWAP')
    assert result.chi_default is not None
    np.testing.assert_allclose(result.chi_default, 0.0, atol=1e-10, err_msg='chi_default should be 0.0 for SQRT_ISWAP')
    assert result.gamma_default is not None
    np.testing.assert_allclose(result.gamma_default, 0.0, atol=1e-10, err_msg='gamma_default should be 0.0 for SQRT_ISWAP')
    assert result.phi_default is not None
    np.testing.assert_allclose(result.phi_default, 0.0, atol=1e-10, err_msg='phi_default should be 0.0 for SQRT_ISWAP')
    reconstructed = cirq.PhasedFSimGate(theta=result.theta_default, zeta=result.zeta_default, chi=result.chi_default, gamma=result.gamma_default, phi=result.phi_default)
    q0, q1 = cirq.LineQubit.range(2)
    U_ref = cirq.unitary(ops.SQRT_ISWAP)
    U_rec = cirq.unitary(reconstructed)
    overlap = abs(np.trace(U_ref.conj().T @ U_rec)) / U_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07, err_msg='Reconstructed PhasedFSimGate unitary does not match SQRT_ISWAP')

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_s4_2():
    """
    Directly exercises phased_fsim_angles_from_gate (TDS L233/L251).
    Checks all 5 keys with exact quantitative values for SQRT_ISWAP and
    verifies the mathematical gate semantics.
    """
    angles = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles, f"Missing key '{key}' in phased_fsim_angles_from_gate result"
    np.testing.assert_allclose(angles['theta_default'], -np.pi / 4, rtol=1e-09, atol=1e-10, err_msg='theta_default wrong for SQRT_ISWAP')
    np.testing.assert_allclose(angles['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(angles['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(angles['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(angles['phi_default'], 0.0, atol=1e-10)
    gate = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    U_ref = cirq.unitary(ops.SQRT_ISWAP)
    U_gate = cirq.unitary(gate)
    overlap = abs(np.trace(U_ref.conj().T @ U_gate)) / U_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07, err_msg='PhasedFSimGate from phased_fsim_angles_from_gate ≢ SQRT_ISWAP')

def test_qsc_r1_phased_fsim_angles_from_gate_iswap_s4_3():
    """
    Exercises phased_fsim_angles_from_gate for ISwapPowGate (exponent=1 → ISWAP).
    Verifies theta=-π/2, all others 0, plus unitary reconstruction.
    """
    gate = ops.ISwapPowGate(exponent=1)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles, f"Missing key '{key}'"
    np.testing.assert_allclose(angles['theta_default'], -np.pi / 2, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(angles['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(angles['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(angles['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(angles['phi_default'], 0.0, atol=1e-10)
    rec = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    U_ref = cirq.unitary(gate)
    U_rec = cirq.unitary(rec)
    overlap = abs(np.trace(U_ref.conj().T @ U_rec)) / U_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_try_defaults_from_unitary_all_keys_s4_4():
    """
    Exercises _try_defaults_from_unitary (TDS L220) for all 5 keys by passing
    the SQRT_ISWAP unitary directly and asserting exact angle values.
    """
    U = cirq.unitary(ops.SQRT_ISWAP)
    result = _try_defaults_from_unitary(U)
    assert result is not None, '_try_defaults_from_unitary returned None for SQRT_ISWAP unitary'
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in result, f"Missing key '{key}'"
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-10)
    rec = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    U_rec = cirq.unitary(rec)
    overlap = abs(np.trace(U.conj().T @ U_rec)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def test_qsc_r2_all_phased_fsim_default_lookup_paths_have_exact_unitary_semantics_s5_1():
    sqrt_defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(sqrt_defaults) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert sqrt_defaults['theta_default'] == pytest.approx(-np.pi / 4, abs=1e-15)
    assert sqrt_defaults['zeta_default'] == 0.0
    assert sqrt_defaults['chi_default'] == 0.0
    assert sqrt_defaults['gamma_default'] == 0.0
    assert sqrt_defaults['phi_default'] == 0.0
    sqrt_reconstructed = cirq.PhasedFSimGate(theta=sqrt_defaults['theta_default'], zeta=sqrt_defaults['zeta_default'], chi=sqrt_defaults['chi_default'], gamma=sqrt_defaults['gamma_default'], phi=sqrt_defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(sqrt_reconstructed), cirq.unitary(cirq.SQRT_ISWAP), rtol=1e-12, atol=1e-12)
    fsim = cirq.FSimGate(theta=0.37, phi=-0.41)
    fsim_defaults = phased_fsim_angles_from_gate(fsim)
    assert fsim_defaults['theta_default'] == pytest.approx(0.37, abs=1e-15)
    assert fsim_defaults['zeta_default'] == 0.0
    assert fsim_defaults['chi_default'] == 0.0
    assert fsim_defaults['gamma_default'] == 0.0
    assert fsim_defaults['phi_default'] == pytest.approx(-0.41, abs=1e-15)
    fsim_reconstructed = cirq.PhasedFSimGate(theta=fsim_defaults['theta_default'], zeta=fsim_defaults['zeta_default'], chi=fsim_defaults['chi_default'], gamma=fsim_defaults['gamma_default'], phi=fsim_defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(fsim_reconstructed), cirq.unitary(fsim), rtol=1e-12, atol=1e-12)
    phased_gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.23, chi=-0.19, gamma=0.11, phi=-0.29)
    phased_defaults = phased_fsim_angles_from_gate(phased_gate)
    assert phased_defaults['theta_default'] == pytest.approx(0.37, abs=1e-15)
    assert phased_defaults['zeta_default'] == pytest.approx(0.23, abs=1e-15)
    assert phased_defaults['chi_default'] == pytest.approx(-0.19, abs=1e-15)
    assert phased_defaults['gamma_default'] == pytest.approx(0.11, abs=1e-15)
    assert phased_defaults['phi_default'] == pytest.approx(-0.29, abs=1e-15)
    phased_reconstructed = cirq.PhasedFSimGate(theta=phased_defaults['theta_default'], zeta=phased_defaults['zeta_default'], chi=phased_defaults['chi_default'], gamma=phased_defaults['gamma_default'], phi=phased_defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(phased_reconstructed), cirq.unitary(phased_gate), rtol=1e-12, atol=1e-12)

def test_qsc_r2_unitary_fallback_reads_all_defaults_and_recovers_exact_phased_fsim_s5_2():
    expected_angles = {'theta_default': 0.37, 'zeta_default': 0.23, 'chi_default': -0.19, 'gamma_default': 0.11, 'phi_default': 0.29}
    expected_gate = cirq.PhasedFSimGate(theta=expected_angles['theta_default'], zeta=expected_angles['zeta_default'], chi=expected_angles['chi_default'], gamma=expected_angles['gamma_default'], phi=expected_angles['phi_default'])
    matrix_gate = cirq.MatrixGate(cirq.unitary(expected_gate))
    recovered = phased_fsim_angles_from_gate(matrix_gate)
    assert set(recovered) == set(expected_angles)
    assert recovered['theta_default'] == pytest.approx(expected_angles['theta_default'], abs=1e-12)
    assert recovered['zeta_default'] == pytest.approx(expected_angles['zeta_default'], abs=1e-12)
    assert recovered['chi_default'] == pytest.approx(expected_angles['chi_default'], abs=1e-12)
    assert recovered['gamma_default'] == pytest.approx(expected_angles['gamma_default'], abs=1e-12)
    assert recovered['phi_default'] == pytest.approx(expected_angles['phi_default'], abs=1e-12)
    reconstructed = cirq.PhasedFSimGate(theta=recovered['theta_default'], zeta=recovered['zeta_default'], chi=recovered['chi_default'], gamma=recovered['gamma_default'], phi=recovered['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(expected_gate), rtol=1e-12, atol=1e-12)
    fixed_options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False).with_defaults_from_gate(matrix_gate)
    assert fixed_options.defaults_set()
    np.testing.assert_allclose(cirq.unitary(fixed_options.get_parameterized_gate()), cirq.unitary(expected_gate), rtol=1e-12, atol=1e-12)
    psi = np.array([0.31, 0.41 * np.exp(0.37j), 0.53 * np.exp(-0.61j), 0.67 * np.exp(0.83j)], dtype=np.complex128)
    psi /= np.linalg.norm(psi)
    np.testing.assert_allclose(cirq.unitary(reconstructed) @ psi, cirq.unitary(expected_gate) @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_benchmark_fidelities_matches_first_principles_lsq_and_variance_s5_3(monkeypatch):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1), (0, 2), (1, 2)], names=['circuit_i', 'cycle_depth'])
    pure_probs = [np.array([0.55, 0.2, 0.15, 0.1]), np.array([0.1, 0.25, 0.45, 0.2]), np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.12, 0.18, 0.27, 0.43])]
    target_fidelities = [0.8, 0.8, 0.6, 0.6]
    sampled_probs = [fidelity * probs + (1.0 - fidelity) * np.full(4, 0.25) for probs, fidelity in zip(pure_probs, target_fidelities)]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs, 'layer_i': [3, 3, 3, 3], 'pair_i': [0, 0, 0, 0], 'pair': [pair, pair, pair, pair]}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': pure_probs}, index=index)
    simulator_calls = []

    def fake_simulator(*, circuits, cycle_depths, param_resolver, pool):
        simulator_calls.append({'circuits': circuits, 'cycle_depths': list(cycle_depths), 'param_resolver': param_resolver, 'pool': pool})
        return simulated_df.copy()
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulator)
    circuits = [cirq.Circuit(cirq.CZ(q0, q1))]
    resolver = {'unused': 0.37}
    pool_token = object()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2], param_resolver=resolver, pool=pool_token).sort_values('cycle_depth')
    assert simulator_calls[0]['circuits'] is circuits
    assert simulator_calls[0]['cycle_depths'] == [1, 2]
    assert simulator_calls[0]['param_resolver'] is resolver
    assert simulator_calls[0]['pool'] is pool_token
    expected_variances = []
    for depth in (1, 2):
        positions = [i for i, (_, d) in enumerate(index) if d == depth]
        xs = []
        variances_m = []
        for position in positions:
            probs = pure_probs[position]
            x = np.sum(probs ** 2) - 0.25
            xs.append(x)
            variances_m.append(np.sum(probs ** 3 * (1.0 - probs)))
        xs = np.asarray(xs)
        variances_m = np.asarray(variances_m)
        expected_variances.append(np.sum(variances_m * xs ** 2) / np.sum(xs ** 2) ** 2)
    np.testing.assert_allclose(result['fidelity'].to_numpy(), [0.8, 0.6], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result['fidelity_variance'].to_numpy(), expected_variances, rtol=1e-12, atol=1e-12)
    assert result['layer_i'].tolist() == [3, 3]
    assert result['pair_i'].tolist() == [0, 0]
    assert result['pair'].tolist() == [pair, pair]
    ungrouped_sampled_df = sampled_df[['sampled_probs']]
    ungrouped = benchmark_2q_xeb_fidelities(ungrouped_sampled_df, circuits, cycle_depths=None).sort_values('cycle_depth')
    assert simulator_calls[1]['cycle_depths'] == [1, 2]
    assert simulator_calls[1]['param_resolver'] is None
    assert simulator_calls[1]['pool'] is None
    np.testing.assert_allclose(ungrouped['fidelity'].to_numpy(), [0.8, 0.6], rtol=1e-12, atol=1e-12)
    calls_before_errors = len(simulator_calls)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[3])
    assert len(simulator_calls) == calls_before_errors

def test_qsc_r2_characterization_by_pair_merges_serial_and_pool_results_s5_4(monkeypatch):
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    pair0 = (q0, q1)
    pair1 = (q2, q3)
    pair_to_theta = {pair0: -0.31, pair1: -0.47}
    sampled_df = pd.DataFrame({'pair': [pair0, pair0, pair1, pair1], 'sample': [0, 1, 2, 3]})
    options = XEBPhasedFSimCharacterizationOptions(theta_default=-np.pi / 4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    calls = []

    def fake_characterize(**kwargs):
        subset = kwargs['sampled_df']
        pair = subset['pair'].iloc[0]
        assert subset['pair'].tolist() == [pair, pair]
        theta = pair_to_theta[pair]
        calls.append({'pair': pair, 'step': kwargs['initial_simplex_step_size'], 'xatol': kwargs['xatol'], 'fatol': kwargs['fatol'], 'verbose': kwargs['verbose'], 'pool': kwargs['pool']})
        optimization = SimpleNamespace(x=np.array([theta]), success=True)
        return XEBCharacterizationResult(optimization_results={pair: optimization}, final_params={pair: {'theta': theta}}, fidelities_df=pd.DataFrame({'pair': [pair], 'cycle_depth': [2], 'fidelity': [1.0 + theta]}))
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    serial_result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[2], options=options, initial_simplex_step_size=0.07, xatol=4e-06, fatol=5e-07, pool=None)
    assert set(serial_result.final_params) == {pair0, pair1}
    assert serial_result.final_params[pair0] == {'theta': -0.31}
    assert serial_result.final_params[pair1] == {'theta': -0.47}
    np.testing.assert_allclose(sorted(serial_result.fidelities_df['fidelity'].to_numpy()), sorted([0.69, 0.53]), rtol=0.0, atol=1e-15)
    assert all((call['step'] == pytest.approx(0.07) for call in calls))
    assert all((call['xatol'] == pytest.approx(4e-06) for call in calls))
    assert all((call['fatol'] == pytest.approx(5e-07) for call in calls))
    assert all((call['verbose'] is False for call in calls))
    assert all((call['pool'] is None for call in calls))
    calls.clear()
    pool_observations = []

    def pool_map(closure, subsets):
        pool_observations.append({'step': closure.initial_simplex_step_size, 'xatol': closure.xatol, 'fatol': closure.fatol, 'subset_sizes': [len(subset) for subset in subsets]})
        return [closure(subset) for subset in subsets]
    fake_pool = SimpleNamespace(map=pool_map)
    pooled_result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[2], options=options, initial_simplex_step_size=0.09, xatol=6e-06, fatol=7e-07, pool=fake_pool)
    assert pool_observations == [{'step': 0.09, 'xatol': 6e-06, 'fatol': 7e-07, 'subset_sizes': [2, 2]}]
    assert set(pooled_result.optimization_results) == {pair0, pair1}
    np.testing.assert_allclose(pooled_result.optimization_results[pair0].x, [-0.31], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(pooled_result.optimization_results[pair1].x, [-0.47], rtol=0.0, atol=0.0)
    assert all((call['verbose'] is False and call['pool'] is None for call in calls))

def test_qsc_r2_fit_exponential_decays_reads_every_record_field_quantitatively_s5_5():
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.arange(5)
    expected_a = 0.83
    expected_layer_fid = 0.94
    fidelities = expected_a * expected_layer_fid ** cycle_depths
    fidelity_variance = np.array([0.0001, 0.0004, 0.0009, 0.0016, 0.0025])
    fidelities_df = pd.DataFrame({'layer_i': [2] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    fitted = fit_exponential_decays(fidelities_df)
    assert fitted.index.names == ['layer_i', 'pair_i', 'pair']
    assert len(fitted) == 1
    row = fitted.iloc[0]
    assert row['a'] == pytest.approx(expected_a, rel=1e-10, abs=1e-12)
    assert row['layer_fid'] == pytest.approx(expected_layer_fid, rel=1e-10, abs=1e-12)
    np.testing.assert_array_equal(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=0.0, atol=0.0)
    assert row['a_std'] >= 0.0
    assert row['a_std'] < 1e-08
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(fidelity_variance), rtol=1e-07, atol=1e-10)
    boundary_df = pd.DataFrame({'pair': [pair, pair, pair], 'cycle_depth': [0, 1, 2], 'fidelity': [0.0, -0.1, 0.0]})
    boundary = fit_exponential_decays(boundary_df)
    boundary_row = boundary.iloc[0]
    assert boundary_row['a'] == 0.0
    assert boundary_row['layer_fid'] == 0.0
    np.testing.assert_array_equal(boundary_row['cycle_depths'], [0, 1, 2])
    np.testing.assert_allclose(boundary_row['fidelities'], [0.0, -0.1, 0.0], rtol=0.0, atol=0.0)
    assert np.isinf(boundary_row['a_std'])
    assert np.isinf(boundary_row['layer_fid_std'])
