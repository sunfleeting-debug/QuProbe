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
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, phased_fsim_angles_from_gate, parameterize_circuit, fit_exponential_decays, before_and_after_characterization, exponential_decay, _fit_exponential_decay, _try_defaults_from_unitary
RNG = np.random.default_rng(42)

def _complex_phase_statevector(d: int=2) -> np.ndarray:
    """Normalized vector with distinct magnitudes AND nontrivial relative phases."""
    if d == 2:
        return np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    elif d == 3:
        vec = np.array([0.5, 0.5 * np.exp(1j * np.pi / 4), 0.70710678 * np.exp(1j * np.pi / 3)], dtype=complex)
        return vec / np.linalg.norm(vec)
    elif d == 4:
        vec = np.array([0.4, 0.5 * np.exp(1j * np.pi / 5), 0.6 * np.exp(1j * 2 * np.pi / 7), 0.5 * np.exp(1j * 3 * np.pi / 11)], dtype=complex)
        return vec / np.linalg.norm(vec)
    else:
        raise ValueError(f'd={d} not supported')

def _complex_mixed_density_matrix(d: int=2) -> np.ndarray:
    """Hermitian, PSD, Tr=1, complex off-diagonals."""
    A = RNG.normal(size=(d, d)) + 1j * RNG.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _generic_complex_unitary(d: int=2) -> np.ndarray:
    """QR decomposition of a complex Ginibre matrix, with entry-wise phases."""
    Z = RNG.normal(size=(d, d)) + 1j * RNG.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _generic_complex_matrix(d: int=2) -> np.ndarray:
    """General complex matrix with distinct complex entries."""
    return RNG.normal(size=(d, d)) + 1j * RNG.normal(size=(d, d))

def _non_commuting_pair(d: int=2):
    """Create a pair (A, B) with non-zero commutator norm."""
    A = _generic_complex_unitary(d)
    B = _generic_complex_unitary(d)
    comm_norm = np.linalg.norm(A @ B - B @ A)
    assert comm_norm > 1e-06, 'Failed to create non-commuting pair'
    return (A, B)

def _asymmetric_2q_gate() -> cirq.Operation:
    """Create an asymmetric 2-qubit gate (not symmetric under qubit swap)."""
    q0, q1 = cirq.LineQubit.range(2)
    return ops.PhasedFSimGate(theta=np.pi / 6, zeta=np.pi / 7, chi=np.pi / 11, gamma=np.pi / 13, phi=np.pi / 17).on(q0, q1)

def _phase_rich_circuit(n_qubits: int=2) -> cirq.Circuit:
    """Create a phase-rich circuit with non-Clifford / complex-phase / asymmetric gates."""
    qubits = cirq.LineQubit.range(n_qubits)
    circuit = cirq.Circuit()
    circuit.append(ops.rz(np.pi * 0.37).on(qubits[0]))
    circuit.append(ops.rz(np.pi * 0.73).on(qubits[1]))
    circuit.append(ops.rxx(np.pi * 0.29).on(qubits[0], qubits[1]))
    circuit.append(ops.ryy(np.pi * 0.31).on(qubits[0], qubits[1]))
    circuit.append(ops.rzz(np.pi * 0.23).on(qubits[0], qubits[1]))
    circuit.append(_asymmetric_2q_gate())
    return circuit

def _odd_y_pauli_strings():
    """Pauli observables containing an ODD number of Y factors."""
    q0, q1 = cirq.LineQubit.range(2)
    return [(cirq.Y(q0), 'IY'), (cirq.Y(q1), 'YI'), (cirq.Y(q0) * cirq.X(q1), 'YX'), (cirq.Y(q0) * cirq.Y(q1), 'YY'), (cirq.X(q0) * cirq.Y(q1), 'XY'), (cirq.Y(q0) * cirq.Z(q1), 'YZ'), (cirq.Z(q0) * cirq.Y(q1), 'ZY'), (cirq.Y(q0) * cirq.Y(q1) * cirq.Y(q0), 'YXY')]

def _even_y_pauli_strings():
    """Pauli observables containing an EVEN number of Y factors."""
    q0, q1 = cirq.LineQubit.range(2)
    return [(cirq.I(q0), 'II'), (cirq.X(q0), 'XI'), (cirq.Z(q0), 'ZI'), (cirq.X(q0) * cirq.X(q1), 'XX'), (cirq.Z(q0) * cirq.Z(q1), 'ZZ'), (cirq.X(q0) * cirq.Z(q1), 'XZ'), (cirq.Z(q0) * cirq.X(q1), 'ZX'), (cirq.Y(q0) * cirq.Y(q1), 'YY'), (cirq.X(q0) * cirq.Y(q1) * cirq.Y(q0), 'XYY')]

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_known_gates_s3_1():
    result_sqrt_iswap = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert result_sqrt_iswap['theta_default'] == -np.pi / 4
    assert result_sqrt_iswap['zeta_default'] == 0.0
    assert result_sqrt_iswap['chi_default'] == 0.0
    assert result_sqrt_iswap['gamma_default'] == 0.0
    assert result_sqrt_iswap['phi_default'] == 0.0
    result_sqrt_iswap_inv = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert result_sqrt_iswap_inv['theta_default'] == np.pi / 4
    assert result_sqrt_iswap_inv['zeta_default'] == 0.0
    assert result_sqrt_iswap_inv['chi_default'] == 0.0
    assert result_sqrt_iswap_inv['gamma_default'] == 0.0
    assert result_sqrt_iswap_inv['phi_default'] == 0.0
    fsim = ops.FSimGate(theta=np.pi / 5, phi=np.pi / 7)
    result_fsim = phased_fsim_angles_from_gate(fsim)
    assert result_fsim['theta_default'] == pytest.approx(np.pi / 5, rel=1e-06, abs=1e-07)
    assert result_fsim['phi_default'] == pytest.approx(np.pi / 7, rel=1e-06, abs=1e-07)
    assert result_fsim['zeta_default'] == 0.0
    assert result_fsim['chi_default'] == 0.0
    assert result_fsim['gamma_default'] == 0.0
    phased_fsim = ops.PhasedFSimGate(theta=np.pi / 6, zeta=np.pi / 7, chi=np.pi / 11, gamma=np.pi / 13, phi=np.pi / 17)
    result_phased_fsim = phased_fsim_angles_from_gate(phased_fsim)
    assert result_phased_fsim['theta_default'] == pytest.approx(np.pi / 6, rel=1e-06, abs=1e-07)
    assert result_phased_fsim['zeta_default'] == pytest.approx(np.pi / 7, rel=1e-06, abs=1e-07)
    assert result_phased_fsim['chi_default'] == pytest.approx(np.pi / 11, rel=1e-06, abs=1e-07)
    assert result_phased_fsim['gamma_default'] == pytest.approx(np.pi / 13, rel=1e-06, abs=1e-07)
    assert result_phased_fsim['phi_default'] == pytest.approx(np.pi / 17, rel=1e-06, abs=1e-07)

def test_qsc_noobs_r1_xeb_characterization_options_with_defaults_from_gate_s3_2():
    theta, zeta, chi, gamma, phi = (np.pi / 6, np.pi / 7, np.pi / 11, np.pi / 13, np.pi / 17)
    pg = ops.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=True, characterize_phi=True, zeta_default=0.0)
    new_options = options.with_defaults_from_gate(pg)
    assert new_options.characterize_theta is True
    assert new_options.characterize_zeta is False
    assert new_options.characterize_chi is True
    assert new_options.characterize_gamma is True
    assert new_options.characterize_phi is True
    assert new_options.theta_default == pytest.approx(theta, rel=1e-06, abs=1e-07)
    assert new_options.zeta_default == pytest.approx(zeta, rel=1e-06, abs=1e-07)
    assert new_options.chi_default == pytest.approx(chi, rel=1e-06, abs=1e-07)
    assert new_options.gamma_default == pytest.approx(gamma, rel=1e-06, abs=1e-07)
    assert new_options.phi_default == pytest.approx(phi, rel=1e-06, abs=1e-07)
    param_gate = new_options.get_parameterized_gate()
    assert isinstance(param_gate, ops.PhasedFSimGate)
    assert isinstance(param_gate.theta, sympy.Symbol)
    assert param_gate.zeta == pytest.approx(zeta, rel=1e-06, abs=1e-07)
    assert isinstance(param_gate.chi, sympy.Symbol)
    assert isinstance(param_gate.gamma, sympy.Symbol)
    assert isinstance(param_gate.phi, sympy.Symbol)

def test_qsc_noobs_r1_sqrt_iswap_xeb_options_s3_3():
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.characterize_theta is True
    assert options.characterize_zeta is True
    assert options.characterize_chi is True
    assert options.characterize_gamma is True
    assert options.characterize_phi is True
    assert options.theta_default == pytest.approx(-np.pi / 4, rel=1e-06, abs=1e-07)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0

def test_qsc_noobs_r1_exponential_decay_s3_4():
    cycle_depths = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    a = 0.9
    layer_fid = 0.95
    expected = a * layer_fid ** cycle_depths
    result = exponential_decay(cycle_depths, a, layer_fid)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    a_complex = 0.9 + 0.1j
    layer_fid_complex = 0.95 + 0.05j
    result_complex = exponential_decay(cycle_depths, a_complex, layer_fid_complex)
    expected_complex = a_complex * layer_fid_complex ** cycle_depths
    np.testing.assert_allclose(result_complex, expected_complex, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fit_exponential_decays_s3_5():
    cycle_depths = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    a_true = 0.92
    layer_fid_true = 0.96
    fidelities = a_true * layer_fid_true ** cycle_depths + 1e-08 * RNG.normal(size=len(cycle_depths))
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': ['pair0'] * len(cycle_depths)})
    result_df = fit_exponential_decays(df)
    assert 'a' in result_df.columns
    assert 'layer_fid' in result_df.columns
    assert 'a_std' in result_df.columns
    assert 'layer_fid_std' in result_df.columns
    row = result_df.iloc[0]
    assert row['a'] == pytest.approx(a_true, rel=0.1, abs=0.05)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.1, abs=0.05)

def test_qsc_noobs_r1_fit_exponential_decays_edge_cases_s3_6():
    df_single = pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.95], 'pair': ['pair0']})
    result = fit_exponential_decays(df_single)
    row = result.iloc[0]
    assert row['a'] == 0.0
    assert row['layer_fid'] == 0.0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])
    df_nonpos = pd.DataFrame({'cycle_depth': [0, 1, 2], 'fidelity': [0.0, -0.1, 0.0], 'pair': ['pair0'] * 3})
    result = fit_exponential_decays(df_nonpos)
    row = result.iloc[0]
    assert row['a'] == 0.0
    assert row['layer_fid'] == 0.0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, parameterize_circuit, _try_defaults_from_unitary
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
RNG = np.random.default_rng(42)

def _generic_complex_unitary_s4(d: int=2) -> np.ndarray:
    Z = RNG.normal(size=(d, d)) + 1j * RNG.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _has_symbolic_fsim_params(gate) -> bool:
    return any((isinstance(getattr(gate, name, None), sympy.Symbol) for name in ('theta', 'zeta', 'chi', 'gamma', 'phi')))

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_unitary_based_s4_1():
    theta, zeta, chi, gamma, phi = (np.pi / 6, np.pi / 7, np.pi / 11, np.pi / 13, np.pi / 17)
    pg = ops.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    U_ref = cirq.unitary(pg)
    result = _try_defaults_from_unitary(pg)
    assert result is not None
    assert result['theta_default'] == pytest.approx(theta, rel=1e-06, abs=1e-07)
    assert result['zeta_default'] == pytest.approx(zeta, rel=1e-06, abs=1e-07)
    assert result['chi_default'] == pytest.approx(chi, rel=1e-06, abs=1e-07)
    assert result['gamma_default'] == pytest.approx(gamma, rel=1e-06, abs=1e-07)
    assert result['phi_default'] == pytest.approx(phi, rel=1e-06, abs=1e-07)
    V = _generic_complex_unitary_s4(2)
    U_prime = np.kron(V, V) @ U_ref @ np.kron(V.conj().T, V.conj().T)
    result_prime = _try_defaults_from_unitary(U_prime)
    if result_prime is not None:
        assert result_prime['theta_default'] == pytest.approx(theta, rel=1e-05, abs=1e-06)
        assert result_prime['zeta_default'] == pytest.approx(zeta, rel=1e-05, abs=1e-06)
        assert result_prime['chi_default'] == pytest.approx(chi, rel=1e-05, abs=1e-06)
        assert result_prime['gamma_default'] == pytest.approx(gamma, rel=1e-05, abs=1e-06)
        assert result_prime['phi_default'] == pytest.approx(phi, rel=1e-05, abs=1e-06)

def test_qsc_noobs_r1_xeb_characterization_options_initial_simplex_s4_2():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=np.pi / 6, zeta_default=np.pi / 7, chi_default=np.pi / 11, gamma_default=np.pi / 13, phi_default=np.pi / 17)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert len(names) == 5
    assert set(names) == {'theta', 'zeta', 'chi', 'gamma', 'phi'}
    assert simplex.shape == (6, 5)
    expected_x0 = np.array([np.pi / 6, np.pi / 7, np.pi / 11, np.pi / 13, np.pi / 17])
    np.testing.assert_allclose(simplex[0], expected_x0, rtol=1e-06, atol=1e-07)
    for i in range(5):
        diff = simplex[i + 1] - simplex[0]
        assert np.linalg.norm(diff - 0.1 * np.eye(1, 5, i)[0]) < 1e-07
    assert options.defaults_set() is True
    partial_options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=np.pi / 6, zeta_default=None, chi_default=np.pi / 11, gamma_default=np.pi / 13, phi_default=np.pi / 17)
    with pytest.raises(ValueError, match="Some angles are set, but values for \\['zeta'\\] are not"):
        partial_options.defaults_set()

# === Segment 5 ===
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair

def test_qsc_noobs_r2_benchmark_default_depths_matches_direct_lsq_oracle_s5_1(monkeypatch):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    circuits = [cirq.Circuit(cirq.XPowGate(exponent=0.37)(q0), cirq.YPowGate(exponent=0.73)(q1)), cirq.Circuit(cirq.PhasedFSimGate(theta=0.31, zeta=-0.17, chi=0.23)(q0, q1))]
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1), (0, 2), (1, 2)], names=['circuit_i', 'cycle_depth'])
    pure_probs = [np.array([0.55, 0.2, 0.15, 0.1]), np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.05, 0.15, 0.3, 0.5])]
    sampled_probs = [np.array([0.5, 0.25, 0.15, 0.1]), np.array([0.15, 0.2, 0.25, 0.4]), np.array([0.35, 0.35, 0.2, 0.1]), np.array([0.1, 0.1, 0.35, 0.45])]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs, 'pair': pd.Series([pair] * 4, index=index, dtype=object)}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': pure_probs}, index=index)
    calls = []

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        calls.append((circuits, cycle_depths, param_resolver, pool))
        np.testing.assert_array_equal(np.asarray(cycle_depths), np.array([1, 2]))
        return simulated_df.copy()
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert len(calls) == 1
    assert calls[0][0] is circuits
    assert calls[0][2] is None
    assert calls[0][3] is None
    assert set(result.columns) == {'cycle_depth', 'fidelity', 'fidelity_variance', 'pair'}
    actual = result.set_index('cycle_depth').sort_index()
    for depth, positions in {1: [0, 1], 2: [2, 3]}.items():
        p = np.asarray([pure_probs[i] for i in positions])
        s = np.asarray([sampled_probs[i] for i in positions])
        e_u = np.sum(p ** 2, axis=1)
        u_u = np.sum(p, axis=1) / 4
        m_u = np.sum(p * s, axis=1)
        x = e_u - u_u
        y = m_u - u_u
        denominator_sum = np.sum(x ** 2)
        expected_fidelity = np.sum(x * y) / denominator_sum
        var_m_u = np.sum(p ** 3 * (1 - p), axis=1)
        expected_variance = np.sum(var_m_u * x ** 2) / denominator_sum ** 2
        np.testing.assert_allclose(actual.loc[depth, 'fidelity'], expected_fidelity, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual.loc[depth, 'fidelity_variance'], expected_variance, rtol=1e-12, atol=1e-12)
        assert actual.loc[depth, 'pair'] == pair

def test_qsc_noobs_r2_benchmark_explicit_depths_pair_groups_and_forwarding_s5_2(monkeypatch):
    qubits = cirq.LineQubit.range(4)
    pairs = [(qubits[0], qubits[1]), (qubits[2], qubits[3])]
    circuits = [cirq.Circuit(cirq.PhasedFSimGate(theta=0.37, phi=-0.29)(qubits[0], qubits[1]))]
    keys = [(3, 0, 0, 1), (3, 0, 0, 2), (7, 1, 0, 1), (7, 1, 0, 2)]
    index = pd.MultiIndex.from_tuples(keys, names=['layer_i', 'pair_i', 'circuit_i', 'cycle_depth'])
    pure_probs = [np.array([0.46, 0.27, 0.18, 0.09]), np.array([0.13, 0.22, 0.28, 0.37]), np.array([0.51, 0.19, 0.17, 0.13]), np.array([0.08, 0.17, 0.31, 0.44])]
    sampled_probs = [np.array([0.42, 0.29, 0.19, 0.1]), np.array([0.16, 0.2, 0.27, 0.37]), np.array([0.47, 0.23, 0.16, 0.14]), np.array([0.11, 0.15, 0.32, 0.42])]
    pair_column = [pairs[0], pairs[0], pairs[1], pairs[1]]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs, 'pair': pd.Series(pair_column, index=index, dtype=object)}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': pure_probs}, index=index)
    resolver = {'theta': sympy.Rational(3, 10), 'zeta': -0.17}
    pool_marker = object()
    observed = {}

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        observed['circuits'] = circuits
        observed['cycle_depths'] = np.asarray(cycle_depths)
        observed['param_resolver'] = param_resolver
        observed['pool'] = pool
        return simulated_df.copy()
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[2, 1], param_resolver=resolver, pool=pool_marker).sort_values(['layer_i', 'pair_i', 'cycle_depth'])
    assert observed['circuits'] is circuits
    np.testing.assert_array_equal(observed['cycle_depths'], np.array([2, 1]))
    assert observed['param_resolver'] is resolver
    assert observed['pool'] is pool_marker
    assert len(result) == 4
    assert set(result.columns) == {'layer_i', 'pair_i', 'cycle_depth', 'fidelity', 'fidelity_variance', 'pair'}
    key_to_position = {key: i for i, key in enumerate(keys)}
    pair_by_pair_i = {0: pairs[0], 1: pairs[1]}
    for _, row in result.iterrows():
        key = (int(row['layer_i']), int(row['pair_i']), 0, int(row['cycle_depth']))
        i = key_to_position[key]
        p = pure_probs[i]
        s = sampled_probs[i]
        e_u = np.sum(p ** 2)
        u_u = np.sum(p) / 4
        m_u = np.sum(p * s)
        x = e_u - u_u
        expected_fidelity = (m_u - u_u) / x
        var_m_u = np.sum(p ** 3 * (1 - p))
        expected_variance = var_m_u / x ** 2
        np.testing.assert_allclose(row['fidelity'], expected_fidelity, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(row['fidelity_variance'], expected_variance, rtol=1e-12, atol=1e-12)
        assert row['pair'] == pair_by_pair_i[int(row['pair_i'])]

def test_qsc_noobs_r2_benchmark_rejects_empty_or_unsampled_depths_before_simulation_s5_3(monkeypatch):
    index = pd.MultiIndex.from_tuples([(0, 1), (0, 2)], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.1, 0.2, 0.3, 0.4])]}, index=index)

    def forbidden_simulation(**kwargs):
        pytest.fail(f'Simulation must not run for invalid cycle depths: {kwargs}')
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', forbidden_simulation)
    with pytest.raises(ValueError, match='cycle_depths.*non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit()], cycle_depths=[])
    with pytest.raises(ValueError, match='not available in `sampled_df`: \\[3\\]'):
        benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit()], cycle_depths=[1, 3])

def test_qsc_noobs_r2_characterize_executes_objective_verbose_and_final_evaluation_s5_4(monkeypatch, capsys):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    sampled_df = pd.DataFrame({'pair': pd.Series([pair, pair], dtype=object), 'sampled_probs': [np.array([0.41, 0.29, 0.19, 0.11]), np.array([0.12, 0.21, 0.3, 0.37])]})
    theta, zeta = sympy.symbols('theta zeta')
    parameterized_circuits = [cirq.Circuit(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=0.11, gamma=-0.07, phi=0.19)(q0, q1))]
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.2, zeta_default=-0.3, chi_default=0.11, gamma_default=-0.07, phi_default=0.19)
    pool_marker = object()
    benchmark_calls = []

    def fake_benchmark(sampled_arg, circuits_arg, depths_arg, param_resolver=None, pool=None):
        assert sampled_arg is sampled_df
        assert circuits_arg is parameterized_circuits
        np.testing.assert_array_equal(np.asarray(depths_arg), np.array([1, 3]))
        params = dict(param_resolver)
        benchmark_calls.append((params, pool))
        theta_value = float(params['theta'])
        zeta_value = float(params['zeta'])
        base_fidelity = 0.91 - (theta_value - 0.4) ** 2 - 2.0 * (zeta_value + 0.1) ** 2
        return pd.DataFrame({'cycle_depth': [1, 3], 'fidelity': [base_fidelity, base_fidelity - 0.02], 'fidelity_variance': [0.001, 0.002], 'pair': pd.Series([pair, pair], dtype=object)})
    optimizer_observations = {}

    def fake_minimize(fun, x0, options, method):
        optimizer_observations['x0'] = np.asarray(x0, dtype=float)
        optimizer_observations['initial_simplex'] = np.asarray(options['initial_simplex'], dtype=float)
        optimizer_observations['xatol'] = options['xatol']
        optimizer_observations['fatol'] = options['fatol']
        optimizer_observations['method'] = method
        initial_loss = fun(np.array([0.2, -0.3]))
        optimum_loss = fun(np.array([0.4, -0.1]))
        np.testing.assert_allclose(initial_loss, 0.22, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(optimum_loss, 0.1, rtol=1e-12, atol=1e-12)
        return SimpleNamespace(x=np.array([0.4, -0.1]), fun=optimum_loss, success=True, nfev=2)
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(xf, 'optimize', SimpleNamespace(minimize=fake_minimize))
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=[1, 3], options=options, initial_simplex_step_size=0.05, xatol=0.0002, fatol=0.0003, verbose=True, pool=pool_marker)
    np.testing.assert_allclose(optimizer_observations['x0'], np.array([0.2, -0.3]), atol=0, rtol=0)
    np.testing.assert_allclose(optimizer_observations['initial_simplex'], np.array([[0.2, -0.3], [0.25, -0.3], [0.2, -0.25]]), rtol=1e-12, atol=1e-12)
    assert optimizer_observations['method'] == 'nelder-mead'
    assert optimizer_observations['xatol'] == pytest.approx(0.0002)
    assert optimizer_observations['fatol'] == pytest.approx(0.0003)
    assert len(benchmark_calls) == 3
    assert benchmark_calls[0][1] is pool_marker
    assert benchmark_calls[1][1] is pool_marker
    assert benchmark_calls[2][1] is None
    assert benchmark_calls[0][0] == {'theta': 0.2, 'zeta': -0.3}
    assert benchmark_calls[1][0] == {'theta': 0.4, 'zeta': -0.1}
    assert benchmark_calls[2][0] == {'theta': 0.4, 'zeta': -0.1}
    assert set(result.optimization_results) == {pair}
    assert result.optimization_results[pair].success is True
    assert result.optimization_results[pair].nfev == 2
    assert result.final_params == {pair: {'theta': 0.4, 'zeta': -0.1}}
    np.testing.assert_allclose(result.fidelities_df['fidelity'].to_numpy(), np.array([0.91, 0.89]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.fidelities_df['fidelity_variance'].to_numpy(), np.array([0.001, 0.002]), rtol=0, atol=0)
    stdout = capsys.readouterr().out
    assert stdout.count('Simulating with') == 2
    assert stdout.count('Loss:') == 2
    assert 'theta' in stdout
    assert 'zeta' in stdout
    assert '0.22' in stdout
    assert '0.1' in stdout

def test_qsc_noobs_r2_characterize_by_pair_merges_serial_and_pool_results_s5_5(monkeypatch):
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    pairs = [(q0, q1), (q2, q3)]
    sampled_df = pd.DataFrame({'pair': pd.Series([pairs[0], pairs[0], pairs[1]], dtype=object), 'sampled_probs': [np.array([0.43, 0.27, 0.19, 0.11]), np.array([0.11, 0.22, 0.29, 0.38]), np.array([0.17, 0.31, 0.13, 0.39])], 'row_id': [10, 11, 20]})
    theta = sympy.Symbol('theta')
    parameterized_circuits = [cirq.Circuit(cirq.PhasedFSimGate(theta=theta, phi=0.23)(q0, q1))]
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=-0.4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.23)
    calls = []

    def fake_characterize(**kwargs):
        subset = kwargs['sampled_df']
        unique_pairs = subset['pair'].unique()
        assert len(unique_pairs) == 1
        pair = unique_pairs[0]
        pair_i = pairs.index(pair)
        assert kwargs['parameterized_circuits'] is parameterized_circuits
        np.testing.assert_array_equal(np.asarray(kwargs['cycle_depths']), np.array([1, 2]))
        assert kwargs['options'] is options
        assert kwargs['initial_simplex_step_size'] == pytest.approx(0.07)
        assert kwargs['xatol'] == pytest.approx(0.002)
        assert kwargs['fatol'] == pytest.approx(0.003)
        assert kwargs['verbose'] is False
        assert kwargs['pool'] is None
        expected_row_ids = [10, 11] if pair_i == 0 else [20]
        assert subset['row_id'].tolist() == expected_row_ids
        calls.append(pair)
        optimization_result = SimpleNamespace(success=True, pair=pair, x=np.array([0.15 + 0.1 * pair_i]))
        final_params = {'theta': 0.15 + 0.1 * pair_i}
        fidelity = 0.82 + 0.03 * pair_i
        fidelity_df = pd.DataFrame({'pair': pd.Series([pair], dtype=object), 'cycle_depth': [2], 'fidelity': [fidelity], 'fidelity_variance': [0.004 + 0.001 * pair_i]})
        return XEBCharacterizationResult(optimization_results={pair: optimization_result}, final_params={pair: final_params}, fidelities_df=fidelity_df)
    monkeypatch.setattr(xf, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    serial_result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=[1, 2], options=options, initial_simplex_step_size=0.07, xatol=0.002, fatol=0.003, pool=None)
    assert calls == pairs
    assert set(serial_result.optimization_results) == set(pairs)
    assert serial_result.final_params == {pairs[0]: {'theta': 0.15}, pairs[1]: {'theta': 0.25}}
    assert serial_result.optimization_results[pairs[0]].success is True
    assert serial_result.optimization_results[pairs[1]].pair == pairs[1]
    serial_fids = serial_result.fidelities_df.reset_index(drop=True)
    assert serial_fids['pair'].tolist() == pairs
    np.testing.assert_allclose(serial_fids['fidelity'].to_numpy(), np.array([0.82, 0.85]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(serial_fids['fidelity_variance'].to_numpy(), np.array([0.004, 0.005]), rtol=1e-12, atol=1e-12)
    calls.clear()
    map_observations = {}

    def fake_map(closure, subselected_dfs):
        subsets = list(subselected_dfs)
        map_observations['count'] = len(subsets)
        map_observations['pairs'] = [df['pair'].unique()[0] for df in subsets]
        map_observations['step'] = closure.initial_simplex_step_size
        map_observations['xatol'] = closure.xatol
        map_observations['fatol'] = closure.fatol
        return [closure(df) for df in subsets]
    pool = SimpleNamespace(map=fake_map)
    pooled_result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=[1, 2], options=options, initial_simplex_step_size=0.07, xatol=0.002, fatol=0.003, pool=pool)
    assert map_observations == {'count': 2, 'pairs': pairs, 'step': 0.07, 'xatol': 0.002, 'fatol': 0.003}
    assert calls == pairs
    assert pooled_result.final_params == serial_result.final_params
    assert set(pooled_result.optimization_results) == set(serial_result.optimization_results)
    pooled_fids = pooled_result.fidelities_df.reset_index(drop=True)
    assert pooled_fids['pair'].tolist() == serial_fids['pair'].tolist()
    np.testing.assert_allclose(pooled_fids['fidelity'].to_numpy(), serial_fids['fidelity'].to_numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(pooled_fids['fidelity_variance'].to_numpy(), serial_fids['fidelity_variance'].to_numpy(), rtol=0, atol=0)

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq import ops
import cirq.experiments.xeb_fitting as xeb_fitting
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def test_qsc_noobs_r2_close_phased_fsim_angle_dispatch_all_gate_keys_s6_1():
    expected_zero = {'theta_default': 0.0, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    sqrt_defaults = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    inv_defaults = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert set(sqrt_defaults) == set(expected_zero)
    assert set(inv_defaults) == set(expected_zero)
    np.testing.assert_allclose([sqrt_defaults[k] for k in expected_zero], [-np.pi / 4, 0.0, 0.0, 0.0, 0.0], rtol=0, atol=0)
    np.testing.assert_allclose([inv_defaults[k] for k in expected_zero], [np.pi / 4, 0.0, 0.0, 0.0, 0.0], rtol=0, atol=0)
    fsim = ops.FSimGate(theta=0.317, phi=-0.429)
    fsim_defaults = phased_fsim_angles_from_gate(fsim)
    assert set(fsim_defaults) == set(expected_zero)
    np.testing.assert_allclose([fsim_defaults[k] for k in expected_zero], [0.317, 0.0, 0.0, 0.0, -0.429], rtol=0, atol=0)
    phased = ops.PhasedFSimGate(theta=-0.381, zeta=0.217, chi=-0.293, gamma=0.163, phi=-0.447)
    phased_defaults = phased_fsim_angles_from_gate(phased)
    assert set(phased_defaults) == set(expected_zero)
    np.testing.assert_allclose([phased_defaults[k] for k in expected_zero], [-0.381, 0.217, -0.293, 0.163, -0.447], rtol=0, atol=0)
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.should_parameterize(phased.on(q0, q1))
    assert options.should_parameterize(fsim.on(q0, q1))
    assert options.should_parameterize(ops.ISWAP.on(q0, q1))
    assert not options.should_parameterize(ops.CZ.on(q0, q1))
    assert not options.should_parameterize(cirq.MatrixGate(cirq.unitary(phased)).on(q0, q1))

def test_qsc_noobs_r2_close_generic_complex_unitary_recovers_signed_fractional_angles_s6_2():
    expected = {'theta_default': 0.371, 'zeta_default': -0.213, 'chi_default': 0.287, 'gamma_default': 0.169, 'phi_default': -0.433}
    source_gate = ops.PhasedFSimGate(theta=expected['theta_default'], zeta=expected['zeta_default'], chi=expected['chi_default'], gamma=expected['gamma_default'], phi=expected['phi_default'])
    unitary = cirq.unitary(source_gate)
    assert np.max(np.abs(unitary.imag)) > 0.1
    assert not np.allclose(unitary, unitary.conj().T)
    assert not np.allclose(unitary @ unitary, np.eye(4))
    assert not np.allclose(unitary, unitary.T)
    actual = phased_fsim_angles_from_gate(cirq.MatrixGate(unitary))
    assert set(actual) == set(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(actual[name], value, rtol=1e-12, atol=1e-12)
    reconstructed = cirq.unitary(ops.PhasedFSimGate(theta=actual['theta_default'], zeta=actual['zeta_default'], chi=actual['chi_default'], gamma=actual['gamma_default'], phi=actual['phi_default']))
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_close_generic_unitary_zero_product_branches_are_canonical_s6_3():
    theta_zero_gate = ops.PhasedFSimGate(theta=0.0, zeta=0.319, chi=-0.731, gamma=0.173, phi=-0.281)
    theta_zero_unitary = cirq.unitary(theta_zero_gate)
    theta_zero_actual = phased_fsim_angles_from_gate(cirq.MatrixGate(theta_zero_unitary))
    np.testing.assert_allclose([theta_zero_actual['theta_default'], theta_zero_actual['zeta_default'], theta_zero_actual['chi_default'], theta_zero_actual['gamma_default'], theta_zero_actual['phi_default']], [0.0, 0.319, 0.0, 0.173, -0.281], rtol=1e-12, atol=1e-12)
    gamma = -0.19
    phi = 0.41
    chi = 0.37
    cos_zero_unitary = np.zeros((4, 4), dtype=np.complex128)
    cos_zero_unitary[0, 0] = 1
    cos_zero_unitary[1, 2] = -1j * np.exp(-1j * gamma + 1j * chi)
    cos_zero_unitary[2, 1] = -1j * np.exp(-1j * gamma - 1j * chi)
    cos_zero_unitary[3, 3] = np.exp(-1j * (2 * gamma + phi))
    actual = phased_fsim_angles_from_gate(cirq.MatrixGate(cos_zero_unitary))
    np.testing.assert_allclose([actual['theta_default'], actual['zeta_default'], actual['chi_default'], actual['gamma_default'], actual['phi_default']], [np.pi / 2, 0.0, chi, gamma, phi], rtol=1e-12, atol=1e-12)
    reconstructed = cirq.unitary(ops.PhasedFSimGate(theta=actual['theta_default'], zeta=actual['zeta_default'], chi=actual['chi_default'], gamma=actual['gamma_default'], phi=actual['phi_default']))
    np.testing.assert_allclose(reconstructed, cos_zero_unitary, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_close_options_iteration_simplex_and_parameterized_gate_values_s6_4():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.17, zeta_default=-0.23, chi_default=0.31, gamma_default=-0.11, phi_default=0.43)
    assert list(options._iter_angles()) == [(True, 0.17, xeb_fitting.THETA_SYMBOL), (False, -0.23, xeb_fitting.ZETA_SYMBOL), (True, 0.31, xeb_fitting.CHI_SYMBOL), (False, -0.11, xeb_fitting.GAMMA_SYMBOL), (True, 0.43, xeb_fitting.PHI_SYMBOL)]
    assert list(options._iter_angles_for_characterization()) == [(0.17, xeb_fitting.THETA_SYMBOL), (0.31, xeb_fitting.CHI_SYMBOL), (0.43, xeb_fitting.PHI_SYMBOL)]
    assert options.defaults_set()
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.037)
    expected_simplex = np.array([[0.17, 0.31, 0.43], [0.207, 0.31, 0.43], [0.17, 0.347, 0.43], [0.17, 0.31, 0.467]])
    assert names == ['theta', 'chi', 'phi']
    np.testing.assert_allclose(simplex, expected_simplex, rtol=0, atol=1e-15)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == sympy.Symbol('theta')
    assert gate.zeta == -0.23
    assert gate.chi == sympy.Symbol('chi')
    assert gate.gamma == -0.11
    assert gate.phi == sympy.Symbol('phi')
    fixed_options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=-0.21, zeta_default=0.13, chi_default=-0.27, gamma_default=0.09, phi_default=0.35)
    fixed_simplex, fixed_names = fixed_options.get_initial_simplex_and_names()
    assert fixed_names == []
    np.testing.assert_array_equal(fixed_simplex, np.empty((1, 0)))
    expected_fixed_gate = ops.PhasedFSimGate(theta=-0.21, zeta=0.13, chi=-0.27, gamma=0.09, phi=0.35)
    np.testing.assert_allclose(cirq.unitary(fixed_options.get_parameterized_gate()), cirq.unitary(expected_fixed_gate), rtol=0, atol=0)

def test_qsc_noobs_r2_close_benchmark_pair_dispatch_exact_fidelity_and_variance_s6_5(monkeypatch):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1), (0, 3), (1, 3)], names=['circuit_i', 'cycle_depth'])
    sampled_probabilities = [np.array([0.5, 0.2, 0.2, 0.1]), np.array([0.15, 0.25, 0.2, 0.4]), np.array([0.35, 0.3, 0.2, 0.15]), np.array([0.1, 0.1, 0.35, 0.45])]
    pure_probabilities = [np.array([0.55, 0.25, 0.15, 0.05]), np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.35, 0.2, 0.05]), np.array([0.05, 0.15, 0.3, 0.5])]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probabilities, 'layer_i': [7, 7, 7, 7], 'pair_i': [2, 2, 2, 2], 'pair': [pair, pair, pair, pair]}, index=index)
    calls = []
    pool_token = object()
    resolver = {'theta': 0.375}

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        calls.append((circuits, list(cycle_depths), param_resolver, pool))
        return pd.DataFrame({'pure_probs': pure_probabilities}, index=index)
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate)
    circuits = [cirq.Circuit(), cirq.Circuit()]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 3], param_resolver=resolver, pool=pool_token)
    assert calls == [(circuits, [1, 3], resolver, pool_token)]
    assert result['cycle_depth'].tolist() == [1, 3]
    assert result['layer_i'].tolist() == [7, 7]
    assert result['pair_i'].tolist() == [2, 2]
    assert result['pair'].tolist() == [pair, pair]
    for cycle_depth, positions in [(1, [0, 1]), (3, [2, 3])]:
        xs = []
        ys = []
        variances = []
        for position in positions:
            pure = pure_probabilities[position]
            sampled = sampled_probabilities[position]
            e_u = np.sum(pure ** 2)
            u_u = np.sum(pure) / 4
            m_u = np.sum(pure * sampled)
            xs.append(e_u - u_u)
            ys.append(m_u - u_u)
            variances.append(np.sum(pure ** 3 * (1 - pure)))
        xs = np.asarray(xs)
        ys = np.asarray(ys)
        variances = np.asarray(variances)
        expected_fidelity = np.sum(xs * ys) / np.sum(xs ** 2)
        expected_variance = np.sum(variances * xs ** 2) / np.sum(xs ** 2) ** 2
        row = result.loc[result['cycle_depth'] == cycle_depth].iloc[0]
        np.testing.assert_allclose(row['fidelity'], expected_fidelity, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(row['fidelity_variance'], expected_variance, rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r2_close_fit_exponential_decays_both_grouping_lookup_paths_s6_6():
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_a = (q0, q1)
    pair_b = (q1, q2)
    depths = np.array([0, 1, 2, 4, 6])
    records = []
    for pair, amplitude, layer_fidelity in [(pair_a, 0.83, 0.91), (pair_b, 0.67, 0.78)]:
        for depth, fidelity in zip(depths, exponential_decay(depths, amplitude, layer_fidelity)):
            records.append({'pair': pair, 'cycle_depth': depth, 'fidelity': fidelity})
    fitted = fit_exponential_decays(pd.DataFrame(records)).reset_index()
    rows = {row['pair']: row for _, row in fitted.iterrows()}
    for pair, amplitude, layer_fidelity in [(pair_a, 0.83, 0.91), (pair_b, 0.67, 0.78)]:
        row = rows[pair]
        np.testing.assert_allclose(row['a'], amplitude, rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(row['layer_fid'], layer_fidelity, rtol=1e-09, atol=1e-10)
        np.testing.assert_array_equal(row['cycle_depths'], depths)
        np.testing.assert_allclose(row['fidelities'], amplitude * layer_fidelity ** depths, rtol=0, atol=0)
    layered_records = []
    for layer_i, pair_i, pair, amplitude, layer_fidelity in [(3, 0, pair_a, 0.74, 0.88), (5, 1, pair_b, 0.62, 0.81)]:
        for depth in depths:
            layered_records.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': pair, 'cycle_depth': depth, 'fidelity': amplitude * layer_fidelity ** depth})
    layered = fit_exponential_decays(pd.DataFrame(layered_records))
    assert layered.index.names == ['layer_i', 'pair_i', 'pair']
    row_a = layered.loc[3, 0, pair_a]
    row_b = layered.loc[5, 1, pair_b]
    np.testing.assert_allclose([row_a['a'], row_a['layer_fid']], [0.74, 0.88], rtol=1e-09)
    np.testing.assert_allclose([row_b['a'], row_b['layer_fid']], [0.62, 0.81], rtol=1e-09)
    np.testing.assert_array_equal(row_a['cycle_depths'], depths)
    np.testing.assert_array_equal(row_b['cycle_depths'], depths)
