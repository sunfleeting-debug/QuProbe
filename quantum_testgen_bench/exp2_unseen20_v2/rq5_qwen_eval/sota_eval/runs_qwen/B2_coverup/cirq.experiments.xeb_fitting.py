# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
from unittest import mock
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def _make_sampled_df(cycle_depths, circuit_indices, include_pair=False):
    """Helper to create a sampled_df with the right structure."""
    records = []
    for cd in cycle_depths:
        for ci in circuit_indices:
            n_shots = 100
            sampled_probs = np.random.dirichlet(np.ones(4))
            rec = {'circuit_i': ci, 'cycle_depth': cd, 'sampled_probs': sampled_probs}
            if include_pair:
                rec['pair'] = 0
                rec['pair_i'] = 0
                rec['layer_i'] = 0
            records.append(rec)
    df = pd.DataFrame(records)
    if include_pair:
        df = df.set_index(['circuit_i', 'cycle_depth', 'pair_i', 'layer_i'])
    else:
        df = df.set_index(['circuit_i', 'cycle_depth'])
    return df

def _make_simulated_df(cycle_depths, circuit_indices):
    """Helper to create a simulated_df with pure_probs."""
    records = []
    for cd in cycle_depths:
        for ci in circuit_indices:
            pure_probs = np.random.dirichlet(np.ones(4))
            records.append({'circuit_i': ci, 'cycle_depth': cd, 'pure_probs': pure_probs})
    return pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth'])

def test_benchmark_2q_xeb_fidelities_basic_s0_1(monkeypatch):
    """Test the main happy path with cycle_depths=None (line 93 branch)."""
    cycle_depths = [1, 2]
    circuit_indices = [0, 1]
    sampled_df = _make_sampled_df(cycle_depths, circuit_indices)
    simulated_df = _make_simulated_df(cycle_depths, circuit_indices)
    monkeypatch.setattr('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', lambda **kwargs: simulated_df)
    circuits = [cirq.Circuit(), cirq.Circuit()]
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=None)
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    assert 'cycle_depth' in result.columns
    assert len(result) == len(cycle_depths)

def test_benchmark_2q_xeb_fidelities_with_cycle_depths_s0_2(monkeypatch):
    """Test with explicit cycle_depths (line 91 branch)."""
    cycle_depths = [1, 2, 3]
    circuit_indices = [0, 1]
    sampled_df = _make_sampled_df(cycle_depths, circuit_indices)
    simulated_df = _make_simulated_df([1, 2], circuit_indices)
    monkeypatch.setattr('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', lambda **kwargs: simulated_df)
    circuits = [cirq.Circuit(), cirq.Circuit()]
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[1, 2])
    assert 'fidelity' in result.columns
    assert len(result) == 2

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_3():
    """Test that empty cycle_depths raises ValueError (line 84)."""
    cycle_depths = [1, 2]
    circuit_indices = [0]
    sampled_df = _make_sampled_df(cycle_depths, circuit_indices)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[cirq.Circuit()], cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_cycle_depths_not_in_sampled_raises_s0_4():
    """Test that cycle_depths not in sampled_df raises ValueError (lines 86-88)."""
    cycle_depths = [1, 2]
    circuit_indices = [0]
    sampled_df = _make_sampled_df(cycle_depths, circuit_indices)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[cirq.Circuit()], cycle_depths=[1, 5])

def test_benchmark_2q_xeb_fidelities_with_pair_i_s0_5(monkeypatch):
    """Test the branch where 'pair_i' is in df.columns (lines 142-143)."""
    cycle_depths = [1, 2]
    circuit_indices = [0, 1]
    sampled_df = _make_sampled_df(cycle_depths, circuit_indices, include_pair=True)
    records = []
    for cd in cycle_depths:
        for ci in circuit_indices:
            pure_probs = np.random.dirichlet(np.ones(4))
            records.append({'circuit_i': ci, 'cycle_depth': cd, 'pair_i': 0, 'layer_i': 0, 'pure_probs': pure_probs})
    simulated_df = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth', 'pair_i', 'layer_i'])
    monkeypatch.setattr('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', lambda **kwargs: simulated_df)
    circuits = [cirq.Circuit(), cirq.Circuit()]
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=None)
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    assert len(result) > 0

def test_benchmark_2q_xeb_fidelities_passes_param_resolver_and_pool_s0_6(monkeypatch):
    """Test that param_resolver and pool are passed through to simulate_2q_xeb_circuits."""
    cycle_depths = [1]
    circuit_indices = [0]
    sampled_df = _make_sampled_df(cycle_depths, circuit_indices)
    simulated_df = _make_simulated_df(cycle_depths, circuit_indices)
    call_args = {}

    def mock_simulate(**kwargs):
        call_args.update(kwargs)
        return simulated_df
    monkeypatch.setattr('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', mock_simulate)
    resolver = cirq.ParamResolver({})
    circuits = [cirq.Circuit()]
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[1], param_resolver=resolver, pool=None)
    assert call_args['param_resolver'] is resolver
    assert call_args['pool'] is None
    assert 'fidelity' in result.columns

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate

def test_sqrt_iswap_s1_1():
    gate = ops.SQRT_ISWAP
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == -np.pi / 4
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    assert defaults['phi_default'] == 0.0

def test_sqrt_iswap_inv_s1_2():
    gate = ops.SQRT_ISWAP_INV
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == np.pi / 4
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    assert defaults['phi_default'] == 0.0

def test_fsim_gate_s1_3():
    theta = 0.1
    phi = 0.2
    gate = ops.FSimGate(theta=theta, phi=phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == theta
    assert defaults['phi_default'] == phi
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0

def test_phased_fsim_gate_s1_4():
    theta = 0.3
    phi = 0.4
    chi = 0.5
    zeta = 0.6
    gamma = 0.7
    gate = ops.PhasedFSimGate(theta=theta, phi=phi, chi=chi, zeta=zeta, gamma=gamma)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == theta
    assert defaults['phi_default'] == phi
    assert defaults['chi_default'] == chi
    assert defaults['zeta_default'] == zeta
    assert defaults['gamma_default'] == gamma

def test_from_unitary_success_s1_5():

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _qid_shape_(self):
            return (2, 2)

        def _unitary_(self):
            theta = 0.3
            phi = 0.4
            chi = 0.5
            zeta = 0.6
            gamma = 0.7
            return cirq.unitary(ops.PhasedFSimGate(theta=theta, phi=phi, chi=chi, zeta=zeta, gamma=gamma))
    gate = CustomGate()
    defaults = phased_fsim_angles_from_gate(gate)
    assert 'theta_default' in defaults
    assert 'phi_default' in defaults
    assert 'chi_default' in defaults
    assert 'zeta_default' in defaults
    assert 'gamma_default' in defaults
    assert np.isclose(defaults['theta_default'], 0.3)
    assert np.isclose(defaults['phi_default'], 0.4)
    assert np.isclose(defaults['chi_default'], 0.5)
    assert np.isclose(defaults['zeta_default'], 0.6)
    assert np.isclose(defaults['gamma_default'], 0.7)

def test_from_unitary_failure_s1_6():

    class NonPhasedFSimGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _qid_shape_(self):
            return (2, 2)

        def _unitary_(self):
            return cirq.unitary(ops.CNOT)
    gate = NonPhasedFSimGate()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_no_unitary_s1_7():

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _qid_shape_(self):
            return (2, 2)
    gate = NoUnitaryGate()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sys
import io
from unittest import mock
import cirq
from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult

def _make_sampled_df_s2(q0, q1, cycle_depths):
    """Build a sampled_df with 'pair' as a column (not index) and
    'cycle_depth' as a MultiIndex level, matching what the function expects."""
    pair = (q0, q1)
    rows = []
    for cd in cycle_depths:
        rows.append({'cycle_depth': cd, 'pair': pair, 'sampled_probs': np.array([0.25, 0.25, 0.25, 0.25])})
    df = pd.DataFrame(rows)
    df = df.set_index('cycle_depth')
    return df

def test_characterize_phased_fsim_parameters_with_xeb_verbose_s2_1(monkeypatch):
    """Test with verbose=True to cover lines 484-488, 494-495."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = [1, 2]
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.5, zeta_default=0.1, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    circuit = cirq.Circuit(cirq.Moment(cirq.ISWAP.on(q0, q1)), cirq.Moment(cirq.ISWAP.on(q0, q1)))
    parameterized_circuits = [circuit]
    sampled_df = _make_sampled_df_s2(q0, q1, cycle_depths)
    mock_fids = pd.DataFrame({'fidelity': [0.9, 0.85]})

    def mock_benchmark(*args, **kwargs):
        return mock_fids.copy()
    monkeypatch.setattr('cirq.experiments.xeb_fitting.benchmark_2q_xeb_fidelities', mock_benchmark)
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=cycle_depths, options=options, verbose=True)
    assert isinstance(result, XEBCharacterizationResult)
    assert (q0, q1) in result.final_params
    assert isinstance(result.fidelities_df, pd.DataFrame)
    assert 'fidelity' in result.fidelities_df.columns
    output = captured.getvalue()
    assert 'Simulating with' in output
    assert 'Loss:' in output

def test_characterize_phased_fsim_parameters_with_xeb_not_verbose_s2_2(monkeypatch):
    """Test with verbose=False to cover the non-verbose branches."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = [1, 2]
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.5, zeta_default=0.1, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    circuit = cirq.Circuit(cirq.Moment(cirq.ISWAP.on(q0, q1)), cirq.Moment(cirq.ISWAP.on(q0, q1)))
    parameterized_circuits = [circuit]
    sampled_df = _make_sampled_df_s2(q0, q1, cycle_depths)
    mock_fids = pd.DataFrame({'fidelity': [0.95, 0.9]})

    def mock_benchmark(*args, **kwargs):
        return mock_fids.copy()
    monkeypatch.setattr('cirq.experiments.xeb_fitting.benchmark_2q_xeb_fidelities', mock_benchmark)
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=cycle_depths, options=options, verbose=False)
    assert isinstance(result, XEBCharacterizationResult)
    assert (q0, q1) in result.final_params
    assert (q0, q1) in result.optimization_results
    assert isinstance(result.fidelities_df, pd.DataFrame)
    final_params = result.final_params[q0, q1]
    assert isinstance(final_params, dict)
    assert len(final_params) > 0

def test_characterize_phased_fsim_parameters_with_xeb_result_fields_s2_3(monkeypatch):
    """Test that the result has correct structure and optimization_results field."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = [1]
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.5, zeta_default=0.1, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    circuit = cirq.Circuit(cirq.Moment(cirq.ISWAP.on(q0, q1)))
    parameterized_circuits = [circuit]
    sampled_df = _make_sampled_df_s2(q0, q1, cycle_depths)
    mock_fids = pd.DataFrame({'fidelity': [0.99]})

    def mock_benchmark(*args, **kwargs):
        return mock_fids.copy()
    monkeypatch.setattr('cirq.experiments.xeb_fitting.benchmark_2q_xeb_fidelities', mock_benchmark)
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=cycle_depths, options=options, verbose=False, xatol=0.1, fatol=0.1)
    assert (q0, q1) in result.optimization_results
    opt_result = result.optimization_results[q0, q1]
    assert hasattr(opt_result, 'x')
    assert hasattr(opt_result, 'success')
    assert (q0, q1) in result.final_params
    params = result.final_params[q0, q1]
    assert isinstance(params, dict)
    for v in params.values():
        assert isinstance(v, (int, float, np.floating))
    assert isinstance(result.fidelities_df, pd.DataFrame)
    assert 'fidelity' in result.fidelities_df.columns

# === Segment 3 ===
import pytest
import numpy as np
import cirq.experiments.xeb_fitting as xeb_fitting

def test_get_initial_simplex_and_names_raises_when_default_is_none_s3_1():
    """Test that get_initial_simplex_and_names raises ValueError when a default is None."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=None, zeta_default=0.1, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    with pytest.raises(ValueError, match='theta_default was not set\\.'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_raises_when_multiple_defaults_are_none_s3_2():
    """Test that get_initial_simplex_and_names raises ValueError when multiple defaults are None."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=None, zeta_default=None, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    with pytest.raises(ValueError, match='theta_default was not set\\.'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_raises_when_zeta_default_is_none_s3_3():
    """Test that get_initial_simplex_and_names raises ValueError when zeta_default is None."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    with pytest.raises(ValueError, match='zeta_default was not set\\.'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_raises_when_chi_default_is_none_s3_4():
    """Test that get_initial_simplex_and_names raises ValueError when chi_default is None."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=None, gamma_default=0.3, phi_default=0.4)
    with pytest.raises(ValueError, match='chi_default was not set\\.'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_raises_when_gamma_default_is_none_s3_5():
    """Test that get_initial_simplex_and_names raises ValueError when gamma_default is None."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=None, phi_default=0.4)
    with pytest.raises(ValueError, match='gamma_default was not set\\.'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_raises_when_phi_default_is_none_s3_6():
    """Test that get_initial_simplex_and_names raises ValueError when phi_default is None."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=None)
    with pytest.raises(ValueError, match='phi_default was not set\\.'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_works_when_all_defaults_are_set_s3_7():
    """Test that get_initial_simplex_and_names works correctly when all defaults are set."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names()
    assert isinstance(simplex, np.ndarray)
    assert isinstance(names, list)
    assert len(names) == 5
    assert simplex.shape == (6, 5)
    assert 'theta' in names
    assert 'zeta' in names
    assert 'chi' in names
    assert 'gamma' in names
    assert 'phi' in names

def test_get_initial_simplex_and_names_works_with_subset_of_angles_s3_8():
    """Test that get_initial_simplex_and_names works when only some angles are characterized."""
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=None, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names()
    assert isinstance(simplex, np.ndarray)
    assert isinstance(names, list)
    assert len(names) == 3
    assert simplex.shape == (4, 3)
    assert 'theta' in names
    assert 'chi' in names
    assert 'phi' in names
    assert 'zeta' not in names
    assert 'gamma' not in names

# === Segment 4 ===
import pandas as pd
import numpy as np
import pytest
from unittest import mock
from concurrent import futures
import cirq
from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb_by_pair, XEBCharacterizationResult, XEBCharacterizationOptions

def _make_mock_result(pair):
    """Create a mock XEBCharacterizationResult for a given pair."""
    return XEBCharacterizationResult(optimization_results={pair: mock.MagicMock()}, final_params={pair: {'zeta': 0.5, 'theta': 0.3, 'chi': 0.1, 'gamma': 0.05}}, fidelities_df=pd.DataFrame({'pair': [pair], 'cycle_depth': [1], 'fidelity': [0.99]}))

def test_characterize_by_pair_no_pool_s4_1(monkeypatch):
    """Test the function with pool=None, exercising lines 577-600 (else branch)."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    sampled_df = pd.DataFrame({'pair': [pair], 'circuit_index': [0], 'circuit_depth': [1], 'prob': [[0.25, 0.25, 0.25, 0.25]]})
    mock_closure_instance = mock.MagicMock()
    mock_closure_instance.return_value = _make_mock_result(pair)
    monkeypatch.setattr('cirq.experiments.xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure', mock.MagicMock(return_value=mock_closure_instance))
    options = mock.MagicMock(spec=XEBCharacterizationOptions)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1], options=options, pool=None)
    assert isinstance(result, XEBCharacterizationResult)
    assert pair in result.final_params
    assert pair in result.optimization_results
    assert not result.fidelities_df.empty
    mock_closure_instance.assert_called_once()

def test_characterize_by_pair_with_pool_s4_2(monkeypatch):
    """Test the function with a non-None pool, exercising lines 577-600 (if branch)."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    sampled_df = pd.DataFrame({'pair': [pair], 'circuit_index': [0], 'circuit_depth': [1], 'prob': [[0.25, 0.25, 0.25, 0.25]]})
    mock_closure_instance = mock.MagicMock()
    mock_closure_instance.return_value = _make_mock_result(pair)
    monkeypatch.setattr('cirq.experiments.xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure', mock.MagicMock(return_value=mock_closure_instance))
    mock_pool = mock.MagicMock()
    mock_pool.map.return_value = [_make_mock_result(pair)]
    options = mock.MagicMock(spec=XEBCharacterizationOptions)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1], options=options, pool=mock_pool)
    assert isinstance(result, XEBCharacterizationResult)
    assert pair in result.final_params
    assert pair in result.optimization_results
    assert not result.fidelities_df.empty
    mock_pool.map.assert_called_once()

def test_characterize_by_pair_multiple_pairs_s4_3(monkeypatch):
    """Test with multiple pairs to verify aggregation logic."""
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    pair_a = (q0, q1)
    pair_b = (q2, q3)
    sampled_df = pd.DataFrame({'pair': [pair_a, pair_b], 'circuit_index': [0, 0], 'circuit_depth': [1, 1], 'prob': [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]})
    result_a = _make_mock_result(pair_a)
    result_b = _make_mock_result(pair_b)
    mock_closure_instance = mock.MagicMock()
    mock_closure_instance.side_effect = [result_a, result_b]
    monkeypatch.setattr('cirq.experiments.xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure', mock.MagicMock(return_value=mock_closure_instance))
    options = mock.MagicMock(spec=XEBCharacterizationOptions)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1], options=options, pool=None)
    assert isinstance(result, XEBCharacterizationResult)
    assert pair_a in result.final_params
    assert pair_b in result.final_params
    assert pair_a in result.optimization_results
    assert pair_b in result.optimization_results
    assert len(result.fidelities_df) == 2
    assert mock_closure_instance.call_count == 2

# === Segment 5 ===
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch
import cirq.experiments.xeb_fitting as xeb_fitting

def test_fit_exponential_decays_with_layer_i_s5_1():
    """Test fit_exponential_decays when 'layer_i' column is present."""
    data = {'cycle_depth': [1, 2, 3, 4, 1, 2, 3, 4], 'fidelity': [0.9, 0.8, 0.7, 0.6, 0.95, 0.85, 0.75, 0.65], 'pair': ['q0-q1', 'q0-q1', 'q0-q1', 'q0-q1', 'q2-q3', 'q2-q3', 'q2-q3', 'q2-q3'], 'layer_i': [0, 0, 0, 0, 1, 1, 1, 1], 'pair_i': [0, 0, 0, 0, 1, 1, 1, 1]}
    df = pd.DataFrame(data)
    with patch.object(xeb_fitting, '_fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.5, 0.8, 0.1, 0.05)
        result = xeb_fitting.fit_exponential_decays(df)
        assert isinstance(result, pd.DataFrame)
        expected_columns = ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
        for col in expected_columns:
            assert col in result.columns
        assert len(result) == 2
        assert 'layer_i' in result.index.names
        assert 'pair_i' in result.index.names
        assert 'pair' in result.index.names

def test_fit_exponential_decays_without_layer_i_s5_2():
    """Test fit_exponential_decays when 'layer_i' column is NOT present."""
    data = {'cycle_depth': [1, 2, 3, 4, 1, 2, 3, 4], 'fidelity': [0.9, 0.8, 0.7, 0.6, 0.95, 0.85, 0.75, 0.65], 'pair': ['q0-q1', 'q0-q1', 'q0-q1', 'q0-q1', 'q2-q3', 'q2-q3', 'q2-q3', 'q2-q3']}
    df = pd.DataFrame(data)
    with patch.object(xeb_fitting, '_fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.5, 0.8, 0.1, 0.05)
        result = xeb_fitting.fit_exponential_decays(df)
        assert isinstance(result, pd.DataFrame)
        expected_columns = ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
        for col in expected_columns:
            assert col in result.columns
        assert len(result) == 2
        assert 'pair' in result.index.names
        assert 'layer_i' not in result.index.names
        assert 'pair_i' not in result.index.names

def test_fit_exponential_decays_with_fidelity_variance_s5_3():
    """Test fit_exponential_decays when 'fidelity_variance' column is present."""
    data = {'cycle_depth': [1, 2, 3, 4], 'fidelity': [0.9, 0.8, 0.7, 0.6], 'pair': ['q0-q1', 'q0-q1', 'q0-q1', 'q0-q1'], 'fidelity_variance': [0.01, 0.02, 0.03, 0.04]}
    df = pd.DataFrame(data)
    with patch.object(xeb_fitting, '_fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.5, 0.8, 0.1, 0.05)
        result = xeb_fitting.fit_exponential_decays(df)
        assert isinstance(result, pd.DataFrame)
        expected_columns = ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
        for col in expected_columns:
            assert col in result.columns
        assert len(result) == 1
        assert 'pair' in result.index.names

def test_fit_exponential_decays_without_fidelity_variance_s5_4():
    """Test fit_exponential_decays when 'fidelity_variance' column is NOT present."""
    data = {'cycle_depth': [1, 2, 3, 4], 'fidelity': [0.9, 0.8, 0.7, 0.6], 'pair': ['q0-q1', 'q0-q1', 'q0-q1', 'q0-q1']}
    df = pd.DataFrame(data)
    with patch.object(xeb_fitting, '_fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.5, 0.8, 0.1, 0.05)
        result = xeb_fitting.fit_exponential_decays(df)
        assert isinstance(result, pd.DataFrame)
        expected_columns = ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
        for col in expected_columns:
            assert col in result.columns
        assert len(result) == 1
        assert 'pair' in result.index.names

# === Segment 6 ===
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_defaults_set_all_set_returns_true_s6_1():
    """When all defaults are set, defaults_set() should return True."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_defaults_set_none_set_returns_false_s6_2():
    """When no defaults are set, defaults_set() should return False."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_defaults_set_partial_raises_value_error_s6_3():
    """When some but not all defaults are set, defaults_set() should raise ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2)
    with pytest.raises(ValueError, match='Some angles are set, but values for'):
        opts.defaults_set()

def test_defaults_set_partial_error_lists_missing_symbols_s6_4():
    """The ValueError message should list the symbols that are missing defaults."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4)
    with pytest.raises(ValueError) as exc_info:
        opts.defaults_set()
    error_msg = str(exc_info.value)
    assert 'phi' in error_msg.lower() or 'Phi' in error_msg or 'φ' in error_msg or ('phi' in error_msg)

# === Segment 7 ===
import pandas as pd
import numpy as np
import cirq
from cirq.experiments.xeb_fitting import before_and_after_characterization, XEBCharacterizationResult

def test_before_and_after_characterization_s7_1():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    pair_01 = (q0, q1)
    pair_23 = (q2, q3)
    cycle_depths = [1, 2, 3, 4, 5]
    fidelities_0 = [0.95, 0.9, 0.85, 0.8, 0.75]
    fidelities_c = [0.97, 0.93, 0.89, 0.85, 0.81]
    rows_0 = []
    for d, f in zip(cycle_depths, fidelities_0):
        rows_0.append({'cycle_depth': d, 'fidelity': f, 'pair': pair_01})
    for d, f in zip(cycle_depths, fidelities_c):
        rows_0.append({'cycle_depth': d, 'fidelity': f, 'pair': pair_23})
    fidelities_df_0 = pd.DataFrame(rows_0)
    rows_c = []
    for d, f in zip(cycle_depths, fidelities_c):
        rows_c.append({'cycle_depth': d, 'fidelity': f, 'pair': pair_01})
    for d, f in zip(cycle_depths, fidelities_c):
        rows_c.append({'cycle_depth': d, 'fidelity': f, 'pair': pair_23})
    fidelities_df_c = pd.DataFrame(rows_c)
    final_params = {pair_01: {'phased_fsim_angle': 0.35, 'para_fsim_angle': 0.25}, pair_23: {'phased_fsim_angle': 0.4, 'para_fsim_angle': 0.3}}
    char_result = XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_c)
    result = before_and_after_characterization(fidelities_df_0, char_result)
    assert isinstance(result, pd.DataFrame)
    assert result.index.name == 'pair'
    assert set(result.index) == {pair_01, pair_23}
    assert 'characterized_angles' in result.columns
    for pair in result.index:
        assert result.at[pair, 'characterized_angles'] == final_params[pair]
    assert 'phased_fsim_angle' in result.columns
    assert 'para_fsim_angle' in result.columns
    for pair in result.index:
        assert result.at[pair, 'phased_fsim_angle'] == final_params[pair]['phased_fsim_angle']
        assert result.at[pair, 'para_fsim_angle'] == final_params[pair]['para_fsim_angle']
    suffixed_cols = [c for c in result.columns if c.endswith('_0') or c.endswith('_c')]
    assert len(suffixed_cols) > 0

# === Segment 8 ===
import cirq
from cirq.experiments.xeb_fitting import parameterize_circuit, XEBPhasedFSimCharacterizationOptions

def test_parameterize_circuit_with_target_gatefamily_s8_1():
    """Test lines 413-414: target_gatefamily is an ops.GateFamily instance."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1), cirq.X.on(q0))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    target_gatefamily = cirq.GateFamily(cirq.FSimGate)
    result = parameterize_circuit(circuit, options, target_gatefamily=target_gatefamily)
    ops_in_result = list(result.all_operations())
    assert any((isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_in_result))
    assert any((op.gate == cirq.X for op in ops_in_result))

def test_parameterize_circuit_without_target_gatefamily_s8_2():
    """Test lines 415-418: target_gatefamily is None (else branch)."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1), cirq.X.on(q0))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    result = parameterize_circuit(circuit, options, target_gatefamily=None)
    ops_in_result = list(result.all_operations())
    assert any((isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_in_result))
    assert any((op.gate == cirq.X for op in ops_in_result))

def test_parameterize_circuit_gatefamily_matches_extra_gate_s8_3():
    """Test that a gate matched only by target_gatefamily (not by should_parameterize) is also parameterized."""
    q0, q1 = cirq.LineQubit.range(2)

    class MyGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _circuit_diagram_info_(self, args):
            return cirq.diagram.MyGateDiagramInfo(('MyGate', 'MyGate'))
    my_gate = MyGate()
    circuit = cirq.Circuit(my_gate.on(q0, q1), cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    target_gatefamily = cirq.GateFamily(MyGate)
    result = parameterize_circuit(circuit, options, target_gatefamily=target_gatefamily)
    ops_in_result = list(result.all_operations())
    parameterized_count = sum((1 for op in ops_in_result if isinstance(op.gate, cirq.PhasedFSimGate)))
    assert parameterized_count == 2

# === Segment 9 ===
import numpy as np
import cirq
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, phased_fsim_angles_from_gate

def test_with_defaults_from_gate_sqrt_iswap_s9_1():
    """Test with_defaults_from_gate using SQRT_ISWAP gate."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.5, zeta_default=0.3, chi_default=0.2, gamma_default=0.1, phi_default=0.4)
    result = options.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.characterize_theta is True
    assert result.characterize_zeta is False
    assert result.characterize_chi is True
    assert result.characterize_gamma is False
    assert result.characterize_phi is True
    assert result.theta_default == -np.pi / 4
    assert result.zeta_default == 0.0
    assert result.chi_default == 0.0
    assert result.gamma_default == 0.0
    assert result.phi_default == 0.0

def test_with_defaults_from_gate_fsim_s9_2():
    """Test with_defaults_from_gate using an FSimGate."""
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False)
    result = options.with_defaults_from_gate(gate)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.characterize_theta is False
    assert result.characterize_zeta is True
    assert result.characterize_chi is False
    assert result.characterize_gamma is True
    assert result.characterize_phi is False
    assert result.theta_default == 0.3
    assert result.phi_default == 0.7
    assert result.zeta_default == 0.0
    assert result.chi_default == 0.0
    assert result.gamma_default == 0.0

def test_with_defaults_from_gate_custom_func_s9_3():
    """Test with_defaults_from_gate with a custom gate_to_angles_func."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)

    def custom_func(gate):
        return {'theta_default': 1.0, 'zeta_default': 2.0, 'chi_default': 3.0, 'gamma_default': 4.0, 'phi_default': 5.0}
    result = options.with_defaults_from_gate(cirq.SQRT_ISWAP, gate_to_angles_func=custom_func)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.theta_default == 1.0
    assert result.zeta_default == 2.0
    assert result.chi_default == 3.0
    assert result.gamma_default == 4.0
    assert result.phi_default == 5.0
    assert result.characterize_theta is True
    assert result.characterize_zeta is True
    assert result.characterize_chi is True
    assert result.characterize_gamma is True
    assert result.characterize_phi is True

def test_with_defaults_from_gate_phased_fsim_s9_4():
    """Test with_defaults_from_gate using a PhasedFSimGate."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    result = options.with_defaults_from_gate(gate)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.theta_default == 0.1
    assert result.zeta_default == 0.2
    assert result.chi_default == 0.3
    assert result.gamma_default == 0.4
    assert result.phi_default == 0.5

# === Segment 10 ===
import pytest
from cirq.experiments.xeb_fitting import SqrtISwapXEBOptions
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions
from cirq import ops

def test_sqrt_iswap_xeb_options_returns_correct_type_s10_1():
    """Test that SqrtISwapXEBOptions returns XEBPhasedFSimCharacterizationOptions with SQRT_ISWAP defaults."""
    result = SqrtISwapXEBOptions()
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    expected = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(ops.SQRT_ISWAP)
    assert result.theta_default == expected.theta_default
    assert result.zeta_default == expected.zeta_default
    assert result.chi_default == expected.chi_default
    assert result.gamma_default == expected.gamma_default
    assert result.phi_default == expected.phi_default

def test_sqrt_iswap_xeb_options_with_characterize_flags_s10_2():
    """Test that SqrtISwapXEBOptions works with characterization flags."""
    result = SqrtISwapXEBOptions(characterize_zeta=False)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.characterize_zeta is False
    assert result.characterize_theta is True

def test_sqrt_iswap_xeb_options_with_multiple_kwargs_s10_3():
    """Test that SqrtISwapXEBOptions works with multiple keyword arguments."""
    result = SqrtISwapXEBOptions(characterize_theta=False, characterize_chi=False)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.characterize_theta is False
    assert result.characterize_chi is False
    assert result.characterize_zeta is True

def test_sqrt_iswap_xeb_options_uses_sqrt_iswap_gate_s10_4():
    """Test that the function actually uses SQRT_ISWAP gate for defaults."""
    result = SqrtISwapXEBOptions()
    expected = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(ops.SQRT_ISWAP)
    assert result == expected

def test_sqrt_iswap_xeb_options_has_non_none_defaults_s10_5():
    """Test that the SQRT_ISWAP gate provides non-None default values."""
    result = SqrtISwapXEBOptions()
    defaults_set = [result.theta_default is not None, result.zeta_default is not None, result.chi_default is not None, result.gamma_default is not None, result.phi_default is not None]
    assert any(defaults_set), 'No defaults were set from SQRT_ISWAP gate'

# === Segment 11 ===
import pytest
from unittest.mock import MagicMock
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting

class MockXEBCharacterizationOptions(xeb_fitting.XEBCharacterizationOptions):

    def get_initial_simplex_and_names(self, *args, **kwargs):
        pass

    def get_parameterized_gate(self, *args, **kwargs):
        pass

    def should_parameterize(self, *args, **kwargs):
        pass

def test_characterize_phased_fsim_closure_call_s11_1(monkeypatch):
    mock_func = MagicMock()
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', mock_func)
    closure = xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[cirq.Circuit()], cycle_depths=[1], options=MockXEBCharacterizationOptions(), initial_simplex_step_size=0.2, xatol=0.0001, fatol=0.0001)
    sampled_df = MagicMock()
    closure(sampled_df)
    mock_func.assert_called_once_with(sampled_df=sampled_df, parameterized_circuits=closure.parameterized_circuits, cycle_depths=closure.cycle_depths, options=closure.options, initial_simplex_step_size=closure.initial_simplex_step_size, xatol=closure.xatol, fatol=closure.fatol, verbose=False, pool=None)

# === Segment 12 ===
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_xeb_phased_fsim_characterization_options_json_dict_s12_1():
    """Test that _json_dict_ method executes and returns correct structure."""
    options = XEBPhasedFSimCharacterizationOptions()
    result = options._json_dict_()
    assert isinstance(result, dict)
    expected_keys = ['characterize_theta', 'characterize_zeta', 'characterize_chi', 'characterize_gamma', 'characterize_phi', 'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']
    for key in expected_keys:
        assert key in result, f"Expected key '{key}' not found in result"
    options_with_values = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    result_with_values = options_with_values._json_dict_()
    assert isinstance(result_with_values, dict)
    assert result_with_values['characterize_theta'] == False
    assert result_with_values['characterize_zeta'] == True
    assert result_with_values['characterize_chi'] == False
    assert result_with_values['characterize_gamma'] == True
    assert result_with_values['characterize_phi'] == False
    assert result_with_values['theta_default'] == 0.1
    assert result_with_values['zeta_default'] == 0.2
    assert result_with_values['chi_default'] == 0.3
    assert result_with_values['gamma_default'] == 0.4
    assert result_with_values['phi_default'] == 0.5

# === Segment 13 ===
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def test_benchmark_2q_xeb_fidelities_assertion_error_multiple_pair_values_s13_1(monkeypatch):
    """Test that line 134 is executed when multiple pair values exist in a group."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(q0, q1)])])
    circuits = [circuit]
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1)], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]], 'pair': ['pair_0', 'pair_1']}, index=index)

    def mock_simulate_2q_xeb_circuits(circuits, cycle_depths, param_resolver=None, pool=None):
        sim_index = pd.MultiIndex.from_tuples([(0, 1), (1, 1)], names=['circuit_i', 'cycle_depth'])
        return pd.DataFrame({'pure_probs': [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]}, index=sim_index)
    monkeypatch.setattr('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', mock_simulate_2q_xeb_circuits)
    with pytest.raises(AssertionError) as exc_info:
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[1])
    error_message = str(exc_info.value)
    assert 'When computing per-cycle-depth fidelity, multiple' in error_message
    assert 'values for pair were grouped together' in error_message
    assert 'pair_0' in error_message
    assert 'pair_1' in error_message
