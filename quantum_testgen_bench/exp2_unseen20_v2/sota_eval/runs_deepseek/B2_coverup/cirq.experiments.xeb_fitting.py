# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
from cirq.experiments.xeb_sampling import sample_2q_xeb_circuits
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit

def _make_circuits(n=3, depth=4, seed=0):
    q0, q1 = cirq.LineQubit.range(2)
    return [random_rotations_between_two_qubit_circuit(q0, q1, depth=depth, seed=seed + i) for i in range(n)]

def _make_sampled_df(circuits, cycle_depths, seed=0):
    """Produce a valid sampled_df via sample_2q_xeb_circuits using a simulator."""
    sampler = cirq.Simulator(seed=seed)
    return sample_2q_xeb_circuits(sampler=sampler, circuits=circuits, cycle_depths=cycle_depths, repetitions=100, progress_bar=None)

def test_benchmark_2q_xeb_fidelities_cycle_depths_none_s0_1():
    """Covers the `cycle_depths is None` branch (line 93) and the default groupby (line 145)."""
    circuits = _make_circuits()
    cycle_depths = [1, 2, 3]
    sampled_df = _make_sampled_df(circuits, cycle_depths)
    assert 'pair_i' not in sampled_df.columns
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=None)
    assert isinstance(result, pd.DataFrame)
    assert 'cycle_depth' in result.columns
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    assert set(result['cycle_depth']) == set(cycle_depths)
    assert np.all(np.isfinite(result['fidelity'].to_numpy()))
    assert np.all(np.isfinite(result['fidelity_variance'].to_numpy()))

def test_benchmark_2q_xeb_fidelities_cycle_depths_provided_s0_2():
    """Covers the `cycle_depths is not None` valid branch (lines 82-91)."""
    circuits = _make_circuits()
    all_cycle_depths = [1, 2, 3, 4]
    sampled_df = _make_sampled_df(circuits, all_cycle_depths)
    subset = [2, 3]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=subset)
    assert isinstance(result, pd.DataFrame)
    assert set(result['cycle_depth']) == set(subset)
    assert np.all(np.isfinite(result['fidelity'].to_numpy()))

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_3():
    """Covers the empty cycle_depths ValueError branch (lines 83-84)."""
    circuits = _make_circuits()
    cycle_depths = [1, 2, 3]
    sampled_df = _make_sampled_df(circuits, cycle_depths)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s0_4():
    """Covers the not_in_sampled ValueError branch (lines 85-88)."""
    circuits = _make_circuits()
    cycle_depths = [1, 2, 3]
    sampled_df = _make_sampled_df(circuits, cycle_depths)
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 99])

def test_benchmark_2q_xeb_fidelities_with_pair_i_s0_5():
    """Covers the `pair_i in df.columns` branch (lines 142-143) and _try_keep keeping 'pair'."""
    circuits = _make_circuits(n=2, depth=4)
    cycle_depths = [1, 2, 3]
    q0, q1 = cirq.LineQubit.range(2)
    records = []
    for circuit_i, circuit in enumerate(circuits):
        for cycle_depth in cycle_depths:
            probs = np.random.RandomState(circuit_i * 10 + cycle_depth).dirichlet(np.ones(4))
            records.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'layer_i': 0, 'pair_i': 0, 'sampled_probs': probs})
    sampled_df = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth'])
    assert 'pair_i' in sampled_df.columns
    assert 'layer_i' in sampled_df.columns
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=cycle_depths)
    assert isinstance(result, pd.DataFrame)
    assert 'cycle_depth' in result.columns
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    assert 'pair_i' in result.columns
    assert set(result['pair_i'].unique()) == {0}
    assert set(result['cycle_depth']) == set(cycle_depths)

def test_benchmark_2q_xeb_fidelities_try_keep_missing_key_s0_6():
    """Covers the `_try_keep` early-return branch (line 128-129) via 'pair' not in columns."""
    circuits = _make_circuits(n=2, depth=4)
    cycle_depths = [1, 2]
    q0, q1 = cirq.LineQubit.range(2)
    records = []
    for circuit_i, circuit in enumerate(circuits):
        for cycle_depth in cycle_depths:
            probs = np.random.RandomState(circuit_i * 7 + cycle_depth).dirichlet(np.ones(4))
            records.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'layer_i': 0, 'pair_i': 0, 'sampled_probs': probs})
    sampled_df = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth'])
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=cycle_depths)
    assert 'pair' not in result.columns
    assert 'pair_i' in result.columns
    assert np.all(np.isfinite(result['fidelity'].to_numpy()))

def test_benchmark_2q_xeb_fidelities_with_pool_s0_7():
    """Covers the pool argument path through simulate_2q_xeb_circuits."""
    from concurrent import futures
    circuits = _make_circuits()
    cycle_depths = [1, 2, 3]
    sampled_df = _make_sampled_df(circuits, cycle_depths)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=cycle_depths, pool=pool)
    assert isinstance(result, pd.DataFrame)
    assert set(result['cycle_depth']) == set(cycle_depths)
    assert np.all(np.isfinite(result['fidelity'].to_numpy()))

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate

def test_phased_fsim_angles_from_gate_sqrt_iswap_s1_1():
    """Covers lines 240-242: SQRT_ISWAP branch."""
    result = phased_fsim_angles_from_gate(cirq.ops.SQRT_ISWAP)
    assert result == {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s1_2():
    """Covers lines 243-245: SQRT_ISWAP_INV branch."""
    result = phased_fsim_angles_from_gate(cirq.ops.SQRT_ISWAP_INV)
    assert result == {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}

def test_phased_fsim_angles_from_gate_fsim_gate_s1_3():
    """Covers lines 246-249: FSimGate branch."""
    theta = 0.3
    phi = 0.7
    gate = cirq.ops.FSimGate(theta=theta, phi=phi)
    result = phased_fsim_angles_from_gate(gate)
    assert result == {'theta_default': theta, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': phi}

def test_phased_fsim_angles_from_gate_phased_fsim_gate_s1_4():
    """Covers lines 250-258: PhasedFSimGate branch."""
    gate = cirq.ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert result == {'theta_default': 0.1, 'zeta_default': 0.2, 'chi_default': 0.3, 'gamma_default': 0.4, 'phi_default': 0.5}

def test_phased_fsim_angles_from_gate_from_unitary_s1_5():
    """Covers lines 260-262: gate representable via unitary (not FSim/PhasedFSim)."""
    target = cirq.ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    unitary = cirq.unitary(target)

    class UnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return unitary
    result = phased_fsim_angles_from_gate(UnitaryGate())
    assert result is not None
    assert np.isclose(result['theta_default'], 0.1)
    assert np.isclose(result['zeta_default'], 0.2)
    assert np.isclose(result['chi_default'], 0.3)
    assert np.isclose(result['gamma_default'], 0.4)
    assert np.isclose(result['phi_default'], 0.5)

def test_phased_fsim_angles_from_gate_unknown_raises_s1_6():
    """Covers line 264: ValueError for unknown gate."""

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(NoUnitaryGate())

def test_phased_fsim_angles_from_gate_unitary_not_phased_fsim_raises_s1_7():
    """Covers line 264: ValueError when unitary exists but isn't a PhasedFSimGate."""

    class RandomUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.CNOT)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(RandomUnitaryGate())

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting

def _make_sampled_df_s2(pair):
    """Build a minimal sampled_df with a single 'pair' value and a cycle_depth index."""
    index = pd.MultiIndex.from_tuples([(0, 5), (0, 10), (1, 5), (1, 10)], names=['circuit_i', 'cycle_depth'])
    df = pd.DataFrame({'pair': [pair] * 4, 'sampled_probs': [np.ones(4) / 4] * 4}, index=index)
    return df

def _make_options():
    return xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.0, phi_default=0.0)

def test_characterize_phased_fsim_parameters_with_xeb_verbose_s2_1(monkeypatch, capsys):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    options = _make_options()
    sampled_df = _make_sampled_df_s2(pair)
    parameterized_circuits = [cirq.Circuit(cirq.CZ(q0, q1) ** 0.5), cirq.Circuit(cirq.CZ(q0, q1) ** 0.5)]
    cycle_depths = [5, 10]
    calls = []

    def fake_benchmark(sampled_df, circuits, cycle_depths, param_resolver=None, pool=None):
        calls.append(param_resolver)
        return pd.DataFrame({'cycle_depth': list(cycle_depths), 'fidelity': [0.9, 0.8]})
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    result = xeb_fitting.characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=cycle_depths, options=options, initial_simplex_step_size=0.1, xatol=0.001, fatol=0.001, verbose=True)
    assert isinstance(result, xeb_fitting.XEBCharacterizationResult)
    assert set(result.optimization_results.keys()) == {pair}
    assert set(result.final_params.keys()) == {pair}
    assert isinstance(result.fidelities_df, pd.DataFrame)
    assert 'fidelity' in result.fidelities_df.columns
    _, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert set(result.final_params[pair].keys()) == set(names)
    assert len(calls) >= 2
    captured = capsys.readouterr()
    assert 'Simulating with' in captured.out
    assert 'Loss:' in captured.out

def test_characterize_phased_fsim_parameters_with_xeb_not_verbose_s2_2(monkeypatch, capsys):
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    options = _make_options()
    sampled_df = _make_sampled_df_s2(pair)
    parameterized_circuits = [cirq.Circuit(cirq.CZ(q0, q1) ** 0.5), cirq.Circuit(cirq.CZ(q0, q1) ** 0.5)]
    cycle_depths = [5, 10]

    def fake_benchmark(sampled_df, circuits, cycle_depths, param_resolver=None, pool=None):
        return pd.DataFrame({'cycle_depth': list(cycle_depths), 'fidelity': [0.95, 0.85]})
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    result = xeb_fitting.characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=cycle_depths, options=options, verbose=False)
    assert isinstance(result, xeb_fitting.XEBCharacterizationResult)
    assert set(result.final_params.keys()) == {pair}
    captured = capsys.readouterr()
    assert 'Simulating with' not in captured.out
    assert 'Loss:' not in captured.out

# === Segment 3 ===
import numpy as np
import pytest
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting

def test_get_initial_simplex_and_names_raises_when_default_not_set_s3_1():
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    assert options.theta_default is None
    assert options.characterize_theta is True
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_raises_for_each_unset_default_s3_2():
    all_defaults = {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}
    for field in all_defaults:
        kwargs = {f'{name}_default': value for name, value in all_defaults.items()}
        kwargs[f'{field}_default'] = None
        options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(**kwargs)
        with pytest.raises(ValueError, match=f'{field}_default was not set'):
            options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_succeeds_when_defaults_set_s3_3():
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_get_initial_simplex_and_names_skips_unset_but_uncharacterized_s3_4():
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, theta_default=None, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names()
    assert names == ['zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (5, 4)
    np.testing.assert_allclose(simplex[0], [0.2, 0.3, 0.4, 0.5])

# === Segment 4 ===
import multiprocessing
from concurrent import futures
import numpy as np
import pandas as pd
import pytest
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting
from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb_by_pair, XEBCharacterizationOptions, XEBCharacterizationResult

class _SimpleOptions(XEBCharacterizationOptions):
    """A minimal concrete XEBCharacterizationOptions for testing."""

    @staticmethod
    def should_parameterize(op: cirq.Operation) -> bool:
        return isinstance(op.gate, cirq.PhasedFSimGate)

    def get_parameterized_gate(self) -> cirq.Gate:
        return cirq.PhasedFSimGate(0, 0, 0, 0, 0)

    def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1):
        names = ['theta', 'zeta', 'chi', 'gamma', 'phi']
        x0 = np.zeros(5)
        simplex = np.array([x0] + [x0 + initial_simplex_step_size * np.eye(5)[i] for i in range(5)])
        return (simplex, names)

def _make_sampled_df_s4(pairs):
    """Build a minimal sampled_df with a 'pair' column and required index/columns."""
    records = []
    for pair in pairs:
        for circuit_i in range(2):
            for cycle_depth in (1, 2):
                records.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'pair': pair, 'sampled_probs': np.array([0.25, 0.25, 0.25, 0.25])})
    df = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth'])
    return df

def _make_circuits_s4():
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(0, 0, 0, 0, 0)
    circuits = []
    for _ in range(2):
        circuits.append(cirq.Circuit([gate.on(q0, q1), cirq.X(q0), gate.on(q0, q1)]))
    return circuits

def test_characterize_by_pair_serial_s4_1(monkeypatch):
    """Exercise the serial (pool is None) branch: lines 577-600."""
    pairs = [((0, 1),), ((1, 2),)]
    sampled_df = _make_sampled_df_s4(pairs)
    circuits = _make_circuits_s4()
    options = _SimpleOptions()
    call_count = {'n': 0}

    def fake_closure_call(self, df):
        call_count['n'] += 1
        pair = df['pair'].iloc[0]
        opt_result = {'x': np.zeros(5)}
        final_params = {name: 0.0 for name in ['theta', 'zeta', 'chi', 'gamma', 'phi']}
        fid_df = pd.DataFrame({'cycle_depth': [1, 2], 'fidelity': [0.9, 0.8], 'pair': [pair, pair]})
        return XEBCharacterizationResult(optimization_results={pair: opt_result}, final_params={pair: final_params}, fidelities_df=fid_df)
    monkeypatch.setattr(xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure, '__call__', fake_closure_call)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=circuits, cycle_depths=[1, 2], options=options, pool=None)
    assert isinstance(result, XEBCharacterizationResult)
    assert call_count['n'] == len(pairs)
    assert set(result.optimization_results.keys()) == set(pairs)
    assert set(result.final_params.keys()) == set(pairs)
    assert len(result.fidelities_df) == 4
    assert set(result.fidelities_df['pair'].unique()) == set(pairs)

def test_characterize_by_pair_with_pool_s4_2(monkeypatch):
    """Exercise the pool branch: line 588 (pool.map)."""
    pairs = [((0, 1),), ((1, 2),)]
    sampled_df = _make_sampled_df_s4(pairs)
    circuits = _make_circuits_s4()
    options = _SimpleOptions()

    def fake_closure_call(self, df):
        pair = df['pair'].iloc[0]
        opt_result = {'x': np.zeros(5)}
        final_params = {name: 0.0 for name in ['theta', 'zeta', 'chi', 'gamma', 'phi']}
        fid_df = pd.DataFrame({'cycle_depth': [1, 2], 'fidelity': [0.9, 0.8], 'pair': [pair, pair]})
        return XEBCharacterizationResult(optimization_results={pair: opt_result}, final_params={pair: final_params}, fidelities_df=fid_df)
    monkeypatch.setattr(xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure, '__call__', fake_closure_call)

    class _FakePool:

        def __init__(self):
            self.map_calls = 0

        def map(self, fn, iterable):
            self.map_calls += 1
            return [fn(item) for item in iterable]
    fake_pool = _FakePool()
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=circuits, cycle_depths=[1, 2], options=options, pool=fake_pool)
    assert fake_pool.map_calls == 1
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.optimization_results.keys()) == set(pairs)
    assert set(result.final_params.keys()) == set(pairs)
    assert len(result.fidelities_df) == 4
    assert set(result.fidelities_df['pair'].unique()) == set(pairs)

def test_characterize_by_pair_single_pair_s4_3(monkeypatch):
    """Exercise the loop with a single pair to cover the aggregation loop."""
    pairs = [((0, 1),)]
    sampled_df = _make_sampled_df_s4(pairs)
    circuits = _make_circuits_s4()
    options = _SimpleOptions()

    def fake_closure_call(self, df):
        pair = df['pair'].iloc[0]
        opt_result = {'x': np.zeros(5)}
        final_params = {name: 0.0 for name in ['theta', 'zeta', 'chi', 'gamma', 'phi']}
        fid_df = pd.DataFrame({'cycle_depth': [1, 2], 'fidelity': [0.9, 0.8], 'pair': [pair, pair]})
        return XEBCharacterizationResult(optimization_results={pair: opt_result}, final_params={pair: final_params}, fidelities_df=fid_df)
    monkeypatch.setattr(xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure, '__call__', fake_closure_call)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=circuits, cycle_depths=[1, 2], options=options)
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.optimization_results.keys()) == set(pairs)
    assert set(result.final_params.keys()) == set(pairs)
    assert len(result.fidelities_df) == 2

# === Segment 5 ===
import pytest
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting

def test_defaults_set_all_none_returns_false_s5_1():
    """No defaults set -> returns False (line 375)."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False

def test_defaults_set_all_set_returns_true_s5_2():
    """All defaults set -> returns True (line 369)."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_defaults_set_partial_raises_value_error_s5_3():
    """Some defaults set, some not -> raises ValueError (lines 371-374)."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_defaults_set_partial_raises_with_correct_problems_s5_4():
    """Verify the error message lists the missing angle symbols."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError) as exc_info:
        options.defaults_set()
    msg = str(exc_info.value)
    assert 'theta' not in msg
    for name in ('zeta', 'chi', 'gamma', 'phi'):
        assert name in msg

def test_defaults_set_uncharacterized_angles_still_count_s5_5():
    """_iter_angles yields all angles regardless of characterize flags.

    So an uncharacterized angle with a None default still counts as a problem.
    """
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    with pytest.raises(ValueError) as exc_info:
        options.defaults_set()
    msg = str(exc_info.value)
    assert 'theta' not in msg
    for name in ('zeta', 'chi', 'gamma', 'phi'):
        assert name in msg

def test_defaults_set_all_uncharacterized_returns_false_s5_6():
    """If no angles are characterized and no defaults set, returns False."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    assert options.defaults_set() is False

def test_defaults_set_partial_with_uncharacterized_raises_s5_7():
    """Partial defaults among all angles raises, listing all None-default angles."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    with pytest.raises(ValueError) as exc_info:
        options.defaults_set()
    msg = str(exc_info.value)
    assert 'theta' not in msg
    for name in ('zeta', 'chi', 'gamma', 'phi'):
        assert name in msg

def test_defaults_set_via_with_defaults_from_gate_s5_8():
    """A fully-defaulted options object built from a gate returns True."""
    options = xeb_fitting.SqrtISwapXEBOptions()
    assert options.defaults_set() is True

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, before_and_after_characterization

def _make_fidelities_df(pair, layer_i, pair_i, a, layer_fid, cycle_depths):
    """Build a fidelities dataframe for a single (pair, layer_i, pair_i) group."""
    fidelities = a * layer_fid ** np.asarray(cycle_depths)
    return pd.DataFrame({'cycle_depth': list(cycle_depths), 'fidelity': list(fidelities), 'layer_i': [layer_i] * len(cycle_depths), 'pair_i': [pair_i] * len(cycle_depths), 'pair': [pair] * len(cycle_depths)})

def test_before_and_after_characterization_basic_s6_1():
    cycle_depths = [1, 2, 3, 4, 5]
    pair = ('q0', 'q1')
    fidelities_df_0 = _make_fidelities_df(pair=pair, layer_i=0, pair_i=0, a=0.95, layer_fid=0.99, cycle_depths=cycle_depths)
    fidelities_df_c = _make_fidelities_df(pair=pair, layer_i=0, pair_i=0, a=0.97, layer_fid=0.995, cycle_depths=cycle_depths)
    final_params = {pair: {'theta': 0.1, 'phi': 0.2, 'zeta': 0.3}}
    characterization_result = XEBCharacterizationResult(optimization_results={pair: None}, final_params=final_params, fidelities_df=fidelities_df_c)
    joined_df = before_and_after_characterization(fidelities_df_0, characterization_result)
    assert joined_df.index.name == 'pair'
    assert list(joined_df.index) == [pair]
    for col in ['a_0', 'layer_fid_0', 'a_c', 'layer_fid_c']:
        assert col in joined_df.columns
    assert joined_df.at[pair, 'characterized_angles'] == final_params[pair]
    for angle_name, angle_value in final_params[pair].items():
        assert angle_name in joined_df.columns
        assert joined_df.at[pair, angle_name] == angle_value
    assert joined_df.at[pair, 'a_0'] == pytest.approx(0.95, abs=0.01)
    assert joined_df.at[pair, 'layer_fid_0'] == pytest.approx(0.99, abs=0.01)
    assert joined_df.at[pair, 'a_c'] == pytest.approx(0.97, abs=0.01)
    assert joined_df.at[pair, 'layer_fid_c'] == pytest.approx(0.995, abs=0.01)

def test_before_and_after_characterization_multiple_pairs_s6_2():
    cycle_depths = [1, 2, 3, 4, 5]
    pair_a = ('q0', 'q1')
    pair_b = ('q2', 'q3')
    fidelities_df_0 = pd.concat([_make_fidelities_df(pair_a, 0, 0, 0.95, 0.99, cycle_depths), _make_fidelities_df(pair_b, 0, 0, 0.9, 0.98, cycle_depths)], ignore_index=True)
    fidelities_df_c = pd.concat([_make_fidelities_df(pair_a, 0, 0, 0.96, 0.992, cycle_depths), _make_fidelities_df(pair_b, 0, 0, 0.92, 0.985, cycle_depths)], ignore_index=True)
    final_params = {pair_a: {'theta': 0.1, 'phi': 0.2}, pair_b: {'theta': 0.4, 'phi': 0.5}}
    characterization_result = XEBCharacterizationResult(optimization_results={pair_a: None, pair_b: None}, final_params=final_params, fidelities_df=fidelities_df_c)
    joined_df = before_and_after_characterization(fidelities_df_0, characterization_result)
    assert joined_df.index.name == 'pair'
    assert set(joined_df.index) == {pair_a, pair_b}
    for angle_name in ['theta', 'phi']:
        assert angle_name in joined_df.columns
    for pair in (pair_a, pair_b):
        assert joined_df.at[pair, 'characterized_angles'] == final_params[pair]
        for angle_name, angle_value in final_params[pair].items():
            assert joined_df.at[pair, angle_name] == angle_value

# === Segment 7 ===
import cirq
import sympy
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def test_get_parameterized_gate_all_characterized_s7_1():
    """All characterize_* True -> all angles are symbols (True branch of each line)."""
    options = XEBPhasedFSimCharacterizationOptions()
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_get_parameterized_gate_none_characterized_s7_2():
    """All characterize_* False -> all angles are the defaults (False branch of each line)."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == 0.1
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.gamma == 0.4
    assert gate.phi == 0.5

def test_get_parameterized_gate_mixed_s7_3():
    """Mix of True/False branches across the five lines."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, zeta_default=0.25, gamma_default=0.75)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.25
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.75
    assert gate.phi == PHI_SYMBOL

# === Segment 8 ===
import cirq
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_should_parameterize_phased_fsim_gate_s8_1():
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    op = gate.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_should_parameterize_iswap_pow_gate_s8_2():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.ISwapPowGate(exponent=0.5).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_should_parameterize_fsim_gate_s8_3():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_should_parameterize_other_gate_returns_false_s8_4():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CZ.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is False

def test_should_parameterize_gate_with_no_gate_returns_false_s8_5():
    q0 = cirq.LineQubit(0)
    op = cirq.GateOperation(cirq.X, [q0])
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is False

# === Segment 9 ===
import numpy as np
import scipy.optimize
import cirq.experiments.xeb_fitting as xeb_fitting

def test_fit_exponential_decay_insufficient_positive_fidelities_s9_1():
    """Covers line 651: <= 1 positive fidelity returns sentinel values."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = np.array([0.0, 0.0, 0.0, 0.0])
    result = xeb_fitting._fit_exponential_decay(cycle_depths, fidelities)
    assert result == (0, 0, np.inf, np.inf)
    fidelities = np.array([0.0, 0.5, 0.0, 0.0])
    result = xeb_fitting._fit_exponential_decay(cycle_depths, fidelities)
    assert result == (0, 0, np.inf, np.inf)

def test_fit_exponential_decay_curve_fit_value_error_s9_2(monkeypatch):
    """Covers lines 668-669 and branch 659->668: curve_fit raising ValueError."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = np.array([0.9, 0.8, 0.7, 0.6])

    def _raise_value_error(*args, **kwargs):
        raise ValueError('forced failure')
    monkeypatch.setattr(scipy.optimize, 'curve_fit', _raise_value_error)
    result = xeb_fitting._fit_exponential_decay(cycle_depths, fidelities)
    assert result == (0, 0, np.inf, np.inf)

# === Segment 10 ===
import numpy as np
import pandas as pd
import pytest
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, XEBCharacterizationResult

class _TestOptions(xeb_fitting.XEBCharacterizationOptions):
    """A minimal concrete XEBCharacterizationOptions for testing."""

    @staticmethod
    def should_parameterize(op: cirq.Operation) -> bool:
        return isinstance(op.gate, cirq.PhasedFSimGate)

    def get_parameterized_gate(self) -> cirq.Gate:
        return cirq.PhasedFSimGate(0, 0, 0, 0, 0)

    def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1):
        names = ['theta', 'zeta', 'chi', 'gamma', 'phi']
        x0 = np.zeros(len(names))
        simplex = np.array([x0] + [x0 + initial_simplex_step_size * np.eye(len(names))[i] for i in range(len(names))])
        return (simplex, names)

def _make_sampled_df_and_circuits():
    """Build a small sampled_df and matching parameterized circuits for a single pair."""
    qubits = cirq.LineQubit.range(2)
    pair = tuple(qubits)
    options = _TestOptions()
    circuits = []
    for _ in range(2):
        circuit = cirq.testing.random_circuit(qubits, n_moments=4, op_density=1.0, random_state=1234)
        new_moments = []
        for moment in circuit.moments:
            ops = []
            for op in moment.operations:
                if len(op.qubits) == 2:
                    ops.append(cirq.PhasedFSimGate(0.1, 0.2, 0.3, 0.4, 0.5).on(*op.qubits))
                else:
                    ops.append(op)
            new_moments.append(cirq.Moment(ops))
        circuit = cirq.Circuit(new_moments)
        circuits.append(xeb_fitting.parameterize_circuit(circuit, options))
    cycle_depths = [2, 4]
    records = []
    rng = np.random.RandomState(0)
    for circuit_i in range(len(circuits)):
        for cycle_depth in cycle_depths:
            probs = rng.dirichlet(np.ones(4))
            records.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'pair': pair, 'sampled_probs': probs})
    sampled_df = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth'])
    return (sampled_df, circuits, cycle_depths, options)

def test_characterize_phased_fsim_parameters_with_xeb_closure_call_s10_1(monkeypatch):
    """Execute line 529: the __call__ of the closure object."""
    sampled_df, circuits, cycle_depths, options = _make_sampled_df_and_circuits()
    captured = {}

    def fake_characterize(sampled_df, parameterized_circuits, cycle_depths, options, initial_simplex_step_size=0.1, xatol=0.001, fatol=0.001, verbose=True, pool=None):
        captured['sampled_df'] = sampled_df
        captured['parameterized_circuits'] = parameterized_circuits
        captured['cycle_depths'] = cycle_depths
        captured['options'] = options
        captured['initial_simplex_step_size'] = initial_simplex_step_size
        captured['xatol'] = xatol
        captured['fatol'] = fatol
        captured['verbose'] = verbose
        captured['pool'] = pool
        return XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=circuits, cycle_depths=cycle_depths, options=options, initial_simplex_step_size=0.25, xatol=0.0001, fatol=1e-05)
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert captured['sampled_df'] is sampled_df
    assert captured['parameterized_circuits'] is circuits
    assert captured['cycle_depths'] is cycle_depths
    assert captured['options'] is options
    assert captured['initial_simplex_step_size'] == 0.25
    assert captured['xatol'] == 0.0001
    assert captured['fatol'] == 1e-05
    assert captured['verbose'] is False
    assert captured['pool'] is None

def test_characterize_phased_fsim_parameters_with_xeb_closure_call_defaults_s10_2(monkeypatch):
    """Execute line 529 using default closure attribute values."""
    sampled_df, circuits, cycle_depths, options = _make_sampled_df_and_circuits()
    captured = {}

    def fake_characterize(sampled_df, parameterized_circuits, cycle_depths, options, initial_simplex_step_size=0.1, xatol=0.001, fatol=0.001, verbose=True, pool=None):
        captured['initial_simplex_step_size'] = initial_simplex_step_size
        captured['xatol'] = xatol
        captured['fatol'] = fatol
        captured['verbose'] = verbose
        captured['pool'] = pool
        return XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=circuits, cycle_depths=cycle_depths, options=options)
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert captured['initial_simplex_step_size'] == 0.1
    assert captured['xatol'] == 0.001
    assert captured['fatol'] == 0.001
    assert captured['verbose'] is False
    assert captured['pool'] is None
