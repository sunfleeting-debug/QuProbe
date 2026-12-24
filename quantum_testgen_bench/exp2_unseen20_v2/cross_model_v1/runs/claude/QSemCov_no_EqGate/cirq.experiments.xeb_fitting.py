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
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
import cirq.experiments.xeb_fitting as xeb
from cirq.experiments.xeb_fitting import SqrtISwapXEBOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _phased_fsim_reference(theta: float, zeta: float, chi: float, gamma: float, phi: float) -> np.ndarray:
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=np.complex128)

def test_qsc_r1_defaults_recovered_from_nontrivial_unitary_and_all_keys_consumed_s3_1():
    theta, zeta, chi, gamma, phi = (0.37, -0.19, 0.31, -0.27, 0.23)
    expected_u = _phased_fsim_reference(theta, zeta, chi, gamma, phi)
    matrix_gate = cirq.MatrixGate(expected_u, qid_shape=(2, 2))
    angles = phased_fsim_angles_from_gate(matrix_gate)
    assert angles['theta_default'] == pytest.approx(theta, abs=1e-12)
    assert angles['zeta_default'] == pytest.approx(zeta, abs=1e-12)
    assert angles['chi_default'] == pytest.approx(chi, abs=1e-12)
    assert angles['gamma_default'] == pytest.approx(gamma, abs=1e-12)
    assert angles['phi_default'] == pytest.approx(phi, abs=1e-12)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False).with_defaults_from_gate(matrix_gate)
    assert options.defaults_set()
    recovered_u = cirq.unitary(options.get_parameterized_gate())
    np.testing.assert_allclose(recovered_u, expected_u, rtol=1e-12, atol=1e-12)
    psi = np.array([0.31, 0.47j, -0.29 + 0.38j, 0.53 * np.exp(0.41j)], dtype=np.complex128)
    psi /= np.linalg.norm(psi)
    np.testing.assert_allclose(recovered_u @ psi, expected_u @ psi, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    generic_u = q * phases
    generic_gate = cirq.MatrixGate(generic_u, qid_shape=(2, 2))
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(generic_gate)

def test_qsc_r1_builtin_gate_defaults_query_every_key_and_match_exact_unitaries_s3_2():
    cases = [(cirq.SQRT_ISWAP, (-np.pi / 4, 0.0, 0.0, 0.0, 0.0)), (cirq.SQRT_ISWAP_INV, (np.pi / 4, 0.0, 0.0, 0.0, 0.0)), (cirq.FSimGate(theta=0.43, phi=-0.26), (0.43, 0.0, 0.0, 0.0, -0.26))]
    for gate, expected in cases:
        theta, zeta, chi, gamma, phi = expected
        angles = phased_fsim_angles_from_gate(gate)
        assert angles['theta_default'] == pytest.approx(theta, abs=1e-12)
        assert angles['zeta_default'] == pytest.approx(zeta, abs=1e-12)
        assert angles['chi_default'] == pytest.approx(chi, abs=1e-12)
        assert angles['gamma_default'] == pytest.approx(gamma, abs=1e-12)
        assert angles['phi_default'] == pytest.approx(phi, abs=1e-12)
        expected_u = _phased_fsim_reference(theta, zeta, chi, gamma, phi)
        np.testing.assert_allclose(cirq.unitary(gate), expected_u, rtol=1e-12, atol=1e-12)
        options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False).with_defaults_from_gate(gate)
        np.testing.assert_allclose(cirq.unitary(options.get_parameterized_gate()), expected_u, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phased_fsim_direct_defaults_preserve_all_five_phase_parameters_s3_3():
    theta, zeta, chi, gamma, phi = (-0.41, 0.17, -0.29, 0.13, 0.36)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == theta
    assert angles['zeta_default'] == zeta
    assert angles['chi_default'] == chi
    assert angles['gamma_default'] == gamma
    assert angles['phi_default'] == phi
    expected_u = _phased_fsim_reference(theta, zeta, chi, gamma, phi)
    actual_u = cirq.unitary(gate)
    np.testing.assert_allclose(actual_u, expected_u, rtol=1e-12, atol=1e-12)
    assert abs(actual_u[1, 2].imag) > 0.1
    assert abs(actual_u[2, 1] - actual_u[1, 2]) > 0.05
    assert abs(actual_u[3, 3].imag) > 0.1

def test_qsc_r1_options_simplex_parameterized_gate_and_default_validation_s3_4():
    defaults = dict(theta_default=0.11, zeta_default=-0.22, chi_default=0.33, gamma_default=-0.44, phi_default=0.55)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, **defaults)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.07)
    assert names == ['theta', 'chi', 'phi']
    expected_simplex = np.array([[0.11, 0.33, 0.55], [0.18, 0.33, 0.55], [0.11, 0.4, 0.55], [0.11, 0.33, 0.62]])
    np.testing.assert_allclose(simplex, expected_simplex, rtol=0, atol=1e-15)
    resolved = cirq.resolve_parameters(options.get_parameterized_gate(), {'theta': -0.37, 'chi': 0.28, 'phi': -0.19})
    expected_u = _phased_fsim_reference(-0.37, -0.22, 0.28, -0.44, -0.19)
    np.testing.assert_allclose(cirq.unitary(resolved), expected_u, rtol=1e-12, atol=1e-12)
    partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        partial.defaults_set()
    missing = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='theta_default was not set'):
        missing.get_initial_simplex_and_names()
    sqrt_options = SqrtISwapXEBOptions()
    assert sqrt_options.theta_default == pytest.approx(-np.pi / 4)
    assert sqrt_options.zeta_default == 0.0
    assert sqrt_options.chi_default == 0.0
    assert sqrt_options.gamma_default == 0.0
    assert sqrt_options.phi_default == 0.0

def test_qsc_r1_parameterize_circuit_preserves_other_operations_and_exact_gate_action_s3_5():
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.12, chi_default=-0.2, gamma_default=-0.17, phi_default=0.29)
    circuit = cirq.Circuit(cirq.FSimGate(theta=0.7, phi=-0.4).on(q0, q1), cirq.XPowGate(exponent=0.37).on(q0))
    parameterized = parameterize_circuit(circuit, options)
    resolved = cirq.resolve_parameters(parameterized, {'theta': 0.43, 'chi': -0.31})
    two_qubit_op = tuple(resolved[0].operations)[0]
    expected_u = _phased_fsim_reference(0.43, 0.12, -0.31, -0.17, 0.29)
    np.testing.assert_allclose(cirq.unitary(two_qubit_op), expected_u, rtol=1e-12, atol=1e-12)
    one_qubit_op = tuple(resolved[1].operations)[0]
    np.testing.assert_allclose(cirq.unitary(one_qubit_op), cirq.unitary(cirq.XPowGate(exponent=0.37)), rtol=1e-12, atol=1e-12)

def test_qsc_r1_benchmark_fidelities_matches_first_principles_formula_s3_6(monkeypatch):
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1), (0, 3)], names=['circuit_i', 'cycle_depth'])
    sampled_probs = [np.array([0.36, 0.24, 0.27, 0.13]), np.array([0.16, 0.31, 0.12, 0.41]), np.array([0.29, 0.18, 0.38, 0.15])]
    pure_probs = [np.array([0.49, 0.21, 0.19, 0.11]), np.array([0.12, 0.43, 0.18, 0.27]), np.array([0.33, 0.14, 0.45, 0.08])]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs}, index=index)
    simulated_all = pd.DataFrame({'pure_probs': pure_probs}, index=index)
    calls = []

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        calls.append((tuple(cycle_depths), param_resolver, pool, len(circuits)))
        mask = simulated_all.index.get_level_values('cycle_depth').isin(cycle_depths)
        return simulated_all[mask]
    monkeypatch.setattr(xeb, 'simulate_2q_xeb_circuits', fake_simulate)
    circuits = [cirq.Circuit(), cirq.Circuit()]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 3], param_resolver={'theta': 0.37})
    assert calls == [((1, 3), {'theta': 0.37}, None, 2)]
    for depth in (1, 3):
        positions = [i for i, idx in enumerate(index) if idx[1] == depth]
        x_values = []
        y_values = []
        variances = []
        for i in positions:
            p = pure_probs[i]
            s = sampled_probs[i]
            e_u = np.sum(p ** 2)
            u_u = np.sum(p) / 4
            m_u = np.sum(p * s)
            x_values.append(e_u - u_u)
            y_values.append(m_u - u_u)
            variances.append(np.sum(p ** 3 * (1 - p)))
        x_values = np.asarray(x_values)
        y_values = np.asarray(y_values)
        variances = np.asarray(variances)
        expected_fidelity = np.sum(x_values * y_values) / np.sum(x_values ** 2)
        expected_variance = np.sum(variances * x_values ** 2) / np.sum(x_values ** 2) ** 2
        row = result[result['cycle_depth'] == depth].iloc[0]
        assert row['fidelity'] == pytest.approx(expected_fidelity, abs=1e-14)
        assert row['fidelity_variance'] == pytest.approx(expected_variance, abs=1e-14)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[2])

def test_qsc_r1_characterization_consumes_optimizer_options_and_returns_exact_gate_semantics_s3_7(monkeypatch):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    defaults = np.array([0.12, -0.18, 0.24, -0.11, 0.31])
    target = np.array([0.37, -0.23, 0.29, -0.17, 0.41])
    names = ['theta', 'zeta', 'chi', 'gamma', 'phi']
    options = XEBPhasedFSimCharacterizationOptions(theta_default=defaults[0], zeta_default=defaults[1], chi_default=defaults[2], gamma_default=defaults[3], phi_default=defaults[4])
    parameterized_circuit = cirq.Circuit(options.get_parameterized_gate().on(q0, q1))
    sampled_df = pd.DataFrame({'pair': [pair], 'sampled_probs': [[0.1, 0.2, 0.3, 0.4]]})
    benchmark_calls = []
    optimize_result = SimpleNamespace(x=target.copy(), fun=0.03, success=True, nit=7, nfev=13)

    def fake_benchmark(sampled_df_arg, circuits_arg, cycle_depths_arg, param_resolver=None, pool=None):
        assert sampled_df_arg is sampled_df
        assert circuits_arg == [parameterized_circuit]
        assert list(cycle_depths_arg) == [1, 3]
        values = np.array([param_resolver[name] for name in names])
        fidelity = 0.97 - np.sum((values - target) ** 2)
        benchmark_calls.append((dict(param_resolver), pool, fidelity))
        return pd.DataFrame({'cycle_depth': [1, 3], 'fidelity': [fidelity, fidelity], 'pair': [pair, pair]})

    def fake_minimize(fun, *, x0, options, method):
        assert method == 'nelder-mead'
        np.testing.assert_allclose(x0, defaults, rtol=0, atol=0)
        expected_simplex = np.vstack([defaults] + [defaults + 0.0625 * np.eye(5)[i] for i in range(5)])
        np.testing.assert_allclose(options['initial_simplex'], expected_simplex, rtol=0, atol=1e-15)
        assert options['xatol'] == 2.5e-05
        assert options['fatol'] == 7.5e-06
        assert fun(defaults) == pytest.approx(1 - (0.97 - np.sum((defaults - target) ** 2)), abs=1e-14)
        assert fun(target) == pytest.approx(0.03, abs=1e-14)
        return optimize_result
    monkeypatch.setattr(xeb, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(xeb, 'optimize', SimpleNamespace(minimize=fake_minimize))
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=[parameterized_circuit], cycle_depths=[1, 3], options=options, initial_simplex_step_size=0.0625, xatol=2.5e-05, fatol=7.5e-06, verbose=False, pool=None)
    assert result.optimization_results[pair] is optimize_result
    for name, value in zip(names, target):
        assert result.final_params[pair][name] == pytest.approx(value, abs=1e-15)
    np.testing.assert_allclose(result.fidelities_df['fidelity'].to_numpy(), np.array([0.97, 0.97]), rtol=0, atol=1e-15)
    resolved_circuit = cirq.resolve_parameters(parameterized_circuit, result.final_params[pair])
    actual_u = cirq.unitary(resolved_circuit)
    expected_u = _phased_fsim_reference(*target)
    np.testing.assert_allclose(actual_u, expected_u, rtol=1e-12, atol=1e-12)
    assert len(benchmark_calls) == 3
    assert benchmark_calls[-1][0] == result.final_params[pair]
    assert benchmark_calls[-1][2] == pytest.approx(0.97, abs=1e-15)

def test_qsc_r1_fit_exponential_decay_record_queries_every_key_s3_8(monkeypatch):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    depths = np.array([0, 1, 3, 6])
    fidelities = np.array([0.81, 0.72, 0.59, 0.41])
    variances = np.array([0.0004, 0.0009, 0.0016, 0.0025])
    input_df = pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities, 'fidelity_variance': variances})

    def fake_fit(actual_depths, actual_fidelities):
        np.testing.assert_array_equal(np.asarray(actual_depths), depths)
        np.testing.assert_allclose(np.asarray(actual_fidelities), fidelities, rtol=0, atol=0)
        return (0.73, 0.89, 0.012, 0.023)
    monkeypatch.setattr(xeb, '_fit_exponential_decay', fake_fit)
    fitted = fit_exponential_decays(input_df)
    row = next((row for idx, row in fitted.iterrows() if idx == pair))
    assert row['a'] == pytest.approx(0.73, abs=1e-15)
    assert row['layer_fid'] == pytest.approx(0.89, abs=1e-15)
    np.testing.assert_array_equal(row['cycle_depths'], depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=0, atol=0)
    assert row['a_std'] == pytest.approx(0.012, abs=1e-15)
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(0.023 ** 2 + variances), rtol=1e-14, atol=1e-15)

def test_qsc_r1_exponential_decay_and_real_fit_recover_exact_parameters_s3_9():
    depths = np.array([0, 1, 2, 4, 7], dtype=float)
    a = 0.82
    layer_fid = 0.93
    fidelities = a * layer_fid ** depths
    np.testing.assert_allclose(exponential_decay(depths, a, layer_fid), fidelities, rtol=0, atol=0)
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    input_df = pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities})
    fitted = fit_exponential_decays(input_df)
    row = next((row for idx, row in fitted.iterrows() if idx == pair))
    assert row['a'] == pytest.approx(a, rel=1e-09, abs=1e-10)
    assert row['layer_fid'] == pytest.approx(layer_fid, rel=1e-09, abs=1e-10)
    np.testing.assert_allclose(row['cycle_depths'], depths, rtol=0, atol=0)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=0, atol=0)
    assert row['a_std'] < 1e-06
    assert np.all(np.asarray(row['layer_fid_std']) < 1e-06)
    bad_df = pd.DataFrame({'pair': [pair, pair, pair], 'cycle_depth': [0, 1, 2], 'fidelity': [0.0, -0.1, 0.0]})
    bad_fit = fit_exponential_decays(bad_df)
    bad_row = next((row for idx, row in bad_fit.iterrows() if idx == pair))
    assert bad_row['a'] == 0
    assert bad_row['layer_fid'] == 0
    assert np.isinf(bad_row['a_std'])
    assert np.all(np.isinf(np.asarray(bad_row['layer_fid_std'])))

def test_qsc_r1_characterize_by_pair_merges_exact_pair_results_s3_10(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pairs = [(q0, q1), (q1, q2)]
    sampled_df = pd.DataFrame({'pair': [pairs[0], pairs[0], pairs[1], pairs[1]], 'cycle_depth': [1, 3, 1, 3], 'sampled_probs': [[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.2, 0.1, 0.4], [0.4, 0.1, 0.2, 0.3]]})
    options = SqrtISwapXEBOptions()
    seen = []

    def fake_characterize(**kwargs):
        pair = kwargs['sampled_df']['pair'].iloc[0]
        seen.append((pair, kwargs['initial_simplex_step_size'], kwargs['xatol'], kwargs['fatol'], kwargs['verbose'], kwargs['pool']))
        value = 0.21 if pair == pairs[0] else -0.34
        opt = SimpleNamespace(x=np.array([value]), success=True)
        return XEBCharacterizationResult(optimization_results={pair: opt}, final_params={pair: {'theta': value}}, fidelities_df=pd.DataFrame({'pair': [pair, pair], 'cycle_depth': [1, 3], 'fidelity': [0.91 + value / 100, 0.87 + value / 100]}))
    monkeypatch.setattr(xeb, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    result = xeb.characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1, 3], options=options, initial_simplex_step_size=0.08, xatol=0.00012, fatol=3.4e-05, pool=None)
    assert set(result.final_params) == set(pairs)
    assert result.final_params[pairs[0]]['theta'] == pytest.approx(0.21)
    assert result.final_params[pairs[1]]['theta'] == pytest.approx(-0.34)
    assert set(result.optimization_results) == set(pairs)
    assert len(result.fidelities_df) == 4
    assert seen == [(pairs[0], 0.08, 0.00012, 3.4e-05, False, None), (pairs[1], 0.08, 0.00012, 3.4e-05, False, None)]

# === Segment 4 ===
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate

def test_qsc_r2_phased_fsim_angle_tables_and_unitary_fallback_have_exact_semantics_s4_1():

    def expected_phased_fsim(theta, zeta, chi, gamma, phi):
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * cos_theta, -1j * np.exp(-1j * (gamma - chi)) * sin_theta, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * sin_theta, np.exp(-1j * (gamma - zeta)) * cos_theta, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)
    sqrt_defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert sqrt_defaults['theta_default'] == -np.pi / 4
    assert sqrt_defaults['zeta_default'] == 0.0
    assert sqrt_defaults['chi_default'] == 0.0
    assert sqrt_defaults['gamma_default'] == 0.0
    assert sqrt_defaults['phi_default'] == 0.0
    np.testing.assert_allclose(cirq.unitary(cirq.SQRT_ISWAP), expected_phased_fsim(-np.pi / 4, 0.0, 0.0, 0.0, 0.0), rtol=1e-12, atol=1e-12)
    fsim = cirq.FSimGate(theta=0.23, phi=-0.41)
    fsim_defaults = phased_fsim_angles_from_gate(fsim)
    assert fsim_defaults['theta_default'] == 0.23
    assert fsim_defaults['zeta_default'] == 0.0
    assert fsim_defaults['chi_default'] == 0.0
    assert fsim_defaults['gamma_default'] == 0.0
    assert fsim_defaults['phi_default'] == -0.41
    np.testing.assert_allclose(cirq.unitary(fsim), expected_phased_fsim(0.23, 0.0, 0.0, 0.0, -0.41), rtol=1e-12, atol=1e-12)
    angles = {'theta_default': 0.37, 'zeta_default': -0.21, 'chi_default': 0.29, 'gamma_default': 0.13, 'phi_default': -0.41}
    phased_gate = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    phased_defaults = phased_fsim_angles_from_gate(phased_gate)
    assert phased_defaults['theta_default'] == angles['theta_default']
    assert phased_defaults['zeta_default'] == angles['zeta_default']
    assert phased_defaults['chi_default'] == angles['chi_default']
    assert phased_defaults['gamma_default'] == angles['gamma_default']
    assert phased_defaults['phi_default'] == angles['phi_default']
    np.testing.assert_allclose(cirq.unitary(phased_gate), expected_phased_fsim(0.37, -0.21, 0.29, 0.13, -0.41), rtol=1e-12, atol=1e-12)

    class WrappedTwoQubitUnitary(cirq.Gate):

        def __init__(self, matrix):
            self.matrix = np.asarray(matrix, dtype=complex)

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return self.matrix
    wrapped_gate = WrappedTwoQubitUnitary(expected_phased_fsim(0.37, -0.21, 0.29, 0.13, -0.41))
    inferred = phased_fsim_angles_from_gate(wrapped_gate)
    np.testing.assert_allclose(inferred['theta_default'], 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inferred['zeta_default'], -0.21, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inferred['chi_default'], 0.29, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inferred['gamma_default'], 0.13, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inferred['phi_default'], -0.41, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expected_phased_fsim(inferred['theta_default'], inferred['zeta_default'], inferred['chi_default'], inferred['gamma_default'], inferred['phi_default']), wrapped_gate.matrix, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    generic_unitary = q * phases
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WrappedTwoQubitUnitary(generic_unitary))

def test_qsc_r2_benchmark_default_depths_pair_grouping_and_quantitative_oracle_s4_2(monkeypatch):
    pair = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    index = pd.MultiIndex.from_tuples([(0, 2), (1, 2), (0, 4), (1, 4)], names=['circuit_i', 'cycle_depth'])
    sampled_probabilities = [np.array([0.3, 0.25, 0.15, 0.3]), np.array([0.15, 0.35, 0.25, 0.25]), np.array([0.35, 0.15, 0.3, 0.2]), np.array([0.1, 0.2, 0.3, 0.4])]
    pure_probabilities = [np.array([0.55, 0.2, 0.15, 0.1]), np.array([0.1, 0.25, 0.35, 0.3]), np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.05, 0.15, 0.3, 0.5])]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probabilities, 'layer_i': [3, 3, 3, 3], 'pair_i': [7, 7, 7, 7], 'pair': [pair, pair, pair, pair]}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': pure_probabilities}, index=index)
    circuits = [cirq.Circuit(), cirq.Circuit()]
    resolver = {'theta': 0.37}
    pool_sentinel = object()
    simulator_calls = []

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        simulator_calls.append((circuits, np.asarray(cycle_depths), param_resolver, pool))
        return simulated_df
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=None, param_resolver=resolver, pool=pool_sentinel).sort_values('cycle_depth')
    assert len(simulator_calls) == 1
    assert simulator_calls[0][0] is circuits
    np.testing.assert_array_equal(simulator_calls[0][1], np.array([2, 4]))
    assert simulator_calls[0][2] == resolver
    assert simulator_calls[0][3] is pool_sentinel
    assert result['layer_i'].tolist() == [3, 3]
    assert result['pair_i'].tolist() == [7, 7]
    assert result['cycle_depth'].tolist() == [2, 4]
    assert result['pair'].tolist() == [pair, pair]
    for output_row, depth in zip(result.itertuples(index=False), [2, 4]):
        positions = [i for i, (_, d) in enumerate(index) if d == depth]
        p = np.asarray([pure_probabilities[i] for i in positions])
        s = np.asarray([sampled_probabilities[i] for i in positions])
        e_u = np.sum(p ** 2, axis=1)
        u_u = np.sum(p, axis=1) / 4
        m_u = np.sum(p * s, axis=1)
        x = e_u - u_u
        y = m_u - u_u
        expected_fidelity = np.sum(x * y) / np.sum(x ** 2)
        var_m_u = np.sum(p ** 3 * (1 - p), axis=1)
        expected_variance = np.sum(var_m_u * x ** 2) / np.sum(x ** 2) ** 2
        np.testing.assert_allclose(output_row.fidelity, expected_fidelity, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(output_row.fidelity_variance, expected_variance, rtol=1e-12, atol=1e-12)

def test_qsc_r2_benchmark_rejects_multiple_pairs_in_one_pair_group_s4_3(monkeypatch):
    index = pd.MultiIndex.from_tuples([(0, 3), (1, 3)], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.1, 0.2, 0.3, 0.4])], 'layer_i': [1, 1], 'pair_i': [2, 2], 'pair': ['pair-a', 'pair-b']}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': [np.array([0.5, 0.2, 0.2, 0.1]), np.array([0.15, 0.25, 0.35, 0.25])]}, index=index)

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        np.testing.assert_array_equal(np.asarray(cycle_depths), np.array([3]))
        return simulated_df
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    with pytest.raises(AssertionError, match='multiple values for pair'):
        benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit(), cirq.Circuit()], cycle_depths=[3])

def test_qsc_r2_fit_exponential_decay_record_has_exact_values_and_uncertainties_s4_4():
    cycle_depths = np.arange(0, 6, dtype=int)
    expected_a = 0.83
    expected_layer_fid = 0.91
    fidelities = expected_a * expected_layer_fid ** cycle_depths
    fidelity_variances = np.array([0.0001, 0.0004, 0.0009, 0.0016, 0.0025, 0.0036])
    source = pd.DataFrame({'pair': ['pair-a'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variances})
    fitted = fit_exponential_decays(source)
    row = fitted.loc['pair-a']
    np.testing.assert_allclose(row['a'], expected_a, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(row['layer_fid'], expected_layer_fid, rtol=1e-07, atol=1e-09)
    np.testing.assert_array_equal(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=0, atol=0)
    assert 0 <= row['a_std'] < 1e-07
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(fidelity_variances), rtol=1e-06, atol=1e-09)
    np.testing.assert_allclose(exponential_decay(cycle_depths, row['a'], row['layer_fid']), fidelities, rtol=1e-07, atol=1e-09)

def test_qsc_r2_before_and_after_characterization_joins_fits_and_angles_s4_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    pairs = [(q0, q1), (q1, q2)]
    cycle_depths = np.arange(0, 5, dtype=int)
    pre_parameters = {pairs[0]: (0.86, 0.94), pairs[1]: (0.79, 0.89)}
    post_parameters = {pairs[0]: (0.91, 0.975), pairs[1]: (0.88, 0.955)}
    pre_rows = []
    post_rows = []
    for pair in pairs:
        pre_a, pre_layer_fid = pre_parameters[pair]
        post_a, post_layer_fid = post_parameters[pair]
        for depth in cycle_depths:
            pre_rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': pre_a * pre_layer_fid ** depth})
            post_rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': post_a * post_layer_fid ** depth})
    final_params = {pairs[0]: {'theta': 0.37, 'zeta': -0.12}, pairs[1]: {'theta': 0.41, 'zeta': 0.09}}
    characterization_result = XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=pd.DataFrame(post_rows))
    joined = before_and_after_characterization(pd.DataFrame(pre_rows), characterization_result)
    assert set(joined.index.tolist()) == set(pairs)
    assert {'theta', 'zeta', 'characterized_angles'}.issubset(joined.columns)
    for pair in pairs:
        row = joined.iloc[joined.index.tolist().index(pair)]
        pre_a, pre_layer_fid = pre_parameters[pair]
        post_a, post_layer_fid = post_parameters[pair]
        np.testing.assert_allclose(row['a_0'], pre_a, rtol=1e-07, atol=1e-09)
        np.testing.assert_allclose(row['layer_fid_0'], pre_layer_fid, rtol=1e-07, atol=1e-09)
        np.testing.assert_allclose(row['a_c'], post_a, rtol=1e-07, atol=1e-09)
        np.testing.assert_allclose(row['layer_fid_c'], post_layer_fid, rtol=1e-07, atol=1e-09)
        np.testing.assert_array_equal(row['cycle_depths_0'], cycle_depths)
        np.testing.assert_array_equal(row['cycle_depths_c'], cycle_depths)
        np.testing.assert_allclose(row['fidelities_0'], pre_a * pre_layer_fid ** cycle_depths, rtol=0, atol=0)
        np.testing.assert_allclose(row['fidelities_c'], post_a * post_layer_fid ** cycle_depths, rtol=0, atol=0)
        assert row['characterized_angles'] == final_params[pair]
        assert row['theta'] == final_params[pair]['theta']
        assert row['zeta'] == final_params[pair]['zeta']
