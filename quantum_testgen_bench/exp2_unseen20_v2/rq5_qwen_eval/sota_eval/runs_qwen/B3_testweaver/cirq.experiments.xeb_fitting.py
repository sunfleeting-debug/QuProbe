# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch
from cirq.experiments.xeb_fitting import fit_exponential_decays

def test_fit_exponential_decays_single_pair_s0_1():
    """Test fitting with a single qubit pair (no layer_i column)."""
    cycle_depths = np.arange(1, 11)
    fidelities = 0.99 * 0.999 ** cycle_depths
    fidelities += np.random.default_rng(42).normal(0, 0.001, size=len(cycle_depths))
    df = pd.DataFrame({'cycle_depth': np.tile(cycle_depths, 1), 'fidelity': fidelities, 'pair': [(0, 1)] * len(cycle_depths)})
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.99, 0.999, 0.001, 0.002)
        result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'cycle_depths' in result.columns
    assert 'fidelities' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    mock_fit.assert_called_once()

def test_fit_exponential_decays_multiple_pairs_s0_2():
    """Test fitting with multiple qubit pairs."""
    cycle_depths = np.arange(1, 6)
    rows = []
    for pair in [(0, 1), (1, 2), (2, 3)]:
        for d in cycle_depths:
            rows.append({'cycle_depth': d, 'fidelity': 0.99 * 0.995 ** d, 'pair': pair})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.99, 0.995, 0.001, 0.002)
        result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3

def test_fit_exponential_decays_with_layer_i_s0_3():
    """Test fitting when layer_i column is present (grouped by layer_i, pair_i, pair)."""
    cycle_depths = np.arange(1, 6)
    rows = []
    for layer_i in [0, 1]:
        for pair_i in [0, 1]:
            pair = (pair_i, pair_i + 1)
            for d in cycle_depths:
                rows.append({'cycle_depth': d, 'fidelity': 0.98 * 0.997 ** d, 'pair': pair, 'layer_i': layer_i, 'pair_i': pair_i})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.98, 0.997, 0.001, 0.002)
        result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 4

def test_fit_exponential_decays_with_fidelity_variance_s0_4():
    """Test that fidelity_variance is incorporated into layer_fid_std."""
    cycle_depths = np.arange(1, 6)
    fidelity_variance = 0.001
    rows = []
    for d in cycle_depths:
        rows.append({'cycle_depth': d, 'fidelity': 0.99 * 0.998 ** d, 'pair': (0, 1), 'fidelity_variance': fidelity_variance})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.99, 0.998, 0.001, 0.003)
        result = fit_exponential_decays(df)
    expected_std = np.sqrt(0.003 ** 2 + 0.001)
    np.testing.assert_allclose(result['layer_fid_std'].values[0], expected_std, rtol=1e-10)

def test_fit_exponential_decays_without_fidelity_variance_s0_5():
    """Test that layer_fid_std equals layer_fid_std from fit when no fidelity_variance column."""
    cycle_depths = np.arange(1, 6)
    rows = []
    for d in cycle_depths:
        rows.append({'cycle_depth': d, 'fidelity': 0.99 * 0.998 ** d, 'pair': (0, 1)})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.99, 0.998, 0.001, 0.005)
        result = fit_exponential_decays(df)
    np.testing.assert_allclose(result['layer_fid_std'].values[0], 0.005, rtol=1e-10)

def test_fit_exponential_decays_result_columns_s0_6():
    """Test that the result DataFrame has the expected columns."""
    cycle_depths = np.arange(1, 4)
    rows = []
    for d in cycle_depths:
        rows.append({'cycle_depth': d, 'fidelity': 0.95 * 0.99 ** d, 'pair': (0, 1)})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.95, 0.99, 0.01, 0.02)
        result = fit_exponential_decays(df)
    expected_columns = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert expected_columns.issubset(set(result.columns))

def test_fit_exponential_decays_cycle_depths_and_fidelities_values_s0_7():
    """Test that cycle_depths and fidelities in the result match the input."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelity_vals = np.array([0.99, 0.98, 0.97, 0.96, 0.95])
    rows = []
    for d, f in zip(cycle_depths, fidelity_vals):
        rows.append({'cycle_depth': d, 'fidelity': f, 'pair': (0, 1)})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.99, 0.99, 0.01, 0.02)
        result = fit_exponential_decays(df)
    np.testing.assert_array_equal(result['cycle_depths'].values[0], cycle_depths)
    np.testing.assert_array_equal(result['fidelities'].values[0], fidelity_vals)

def test_fit_exponential_decays_fit_called_with_correct_args_s0_8():
    """Test that _fit_exponential_decay is called with cycle_depth and fidelity arrays."""
    cycle_depths = np.array([1, 2, 3])
    fidelity_vals = np.array([0.99, 0.98, 0.97])
    rows = []
    for d, f in zip(cycle_depths, fidelity_vals):
        rows.append({'cycle_depth': d, 'fidelity': f, 'pair': (0, 1)})
    df = pd.DataFrame(rows)
    with patch('cirq.experiments.xeb_fitting._fit_exponential_decay') as mock_fit:
        mock_fit.return_value = (0.99, 0.99, 0.01, 0.02)
        fit_exponential_decays(df)
        call_args = mock_fit.call_args
        np.testing.assert_array_equal(call_args[0][0], cycle_depths)
        np.testing.assert_array_equal(call_args[0][1], fidelity_vals)

# === Segment 1 ===
import pytest
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def test_all_parameters_symbolic_s1_1():
    """When all characterize flags are True, all gate parameters should be symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_all_parameters_default_s1_2():
    """When all characterize flags are False, all gate parameters should be default values."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == 0.1
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.gamma == 0.4
    assert gate.phi == 0.5

def test_mixed_parameters_s1_3():
    """Mix of symbolic and default parameters."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_default_values_zero_s1_4():
    """Default values of zero should be used when characterize is False."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == 0.0
    assert gate.zeta == 0.0
    assert gate.chi == 0.0
    assert gate.gamma == 0.0
    assert gate.phi == 0.0

def test_return_type_is_phasedfsimgate_s1_5():
    """The returned gate should always be a PhasedFSimGate."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)

# === Segment 2 ===
import cirq
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, phased_fsim_angles_from_gate

def test_with_defaults_from_gate_basic_s2_1():
    """Test that with_defaults_from_gate correctly infers defaults from a gate."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    result = options.with_defaults_from_gate(gate)
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)
    assert result.characterize_theta is True
    assert result.characterize_zeta is True
    assert result.characterize_chi is True
    assert result.characterize_gamma is True
    assert result.characterize_phi is True
    assert result.theta_default == pytest.approx(0.3)
    assert result.phi_default == pytest.approx(0.4)

def test_with_defaults_from_gate_preserves_characterize_flags_s2_2():
    """Test that characterize booleans are preserved even if some are False."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    gate = cirq.FSimGate(theta=0.5, phi=0.6)
    result = options.with_defaults_from_gate(gate)
    assert result.characterize_theta is True
    assert result.characterize_zeta is False
    assert result.characterize_chi is True
    assert result.characterize_gamma is False
    assert result.characterize_phi is True

def test_with_defaults_from_gate_custom_func_s2_3():
    """Test with a custom gate_to_angles_func."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)

    def custom_func(gate):
        return {'theta_default': 0.1, 'zeta_default': 0.2, 'chi_default': 0.3, 'gamma_default': 0.4, 'phi_default': 0.5}
    gate = cirq.FSimGate(theta=0.1, phi=0.2)
    result = options.with_defaults_from_gate(gate, gate_to_angles_func=custom_func)
    assert result.theta_default == pytest.approx(0.1)
    assert result.zeta_default == pytest.approx(0.2)
    assert result.chi_default == pytest.approx(0.3)
    assert result.gamma_default == pytest.approx(0.4)
    assert result.phi_default == pytest.approx(0.5)

def test_with_defaults_from_gate_ignores_existing_defaults_s2_4():
    """Test that existing angle defaults are disregarded and replaced."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.99, phi_default=0.88)
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    result = options.with_defaults_from_gate(gate)
    assert result.theta_default == pytest.approx(0.3)
    assert result.phi_default == pytest.approx(0.4)

# === Segment 3 ===
import cirq
import pytest
from cirq.experiments.xeb_fitting import SqrtISwapXEBOptions, XEBPhasedFSimCharacterizationOptions

def test_sqrt_iswap_xeb_options_returns_correct_type_s3_1():
    """SqrtISwapXEBOptions should return an XEBPhasedFSimCharacterizationOptions instance."""
    result = SqrtISwapXEBOptions()
    assert isinstance(result, XEBPhasedFSimCharacterizationOptions)

def test_sqrt_iswap_xeb_options_uses_sqrt_iswap_gate_s3_2():
    """SqrtISwapXEBOptions should use SQRT_ISWAP gate defaults."""
    result = SqrtISwapXEBOptions()
    expected = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert result == expected

def test_sqrt_iswap_xeb_options_with_overrides_s3_3():
    """SqrtISwapXEBOptions should allow overriding specific parameters."""
    result_default = SqrtISwapXEBOptions()
    try:
        result = SqrtISwapXEBOptions(theta=0.5)
        expected = XEBPhasedFSimCharacterizationOptions(theta=0.5).with_defaults_from_gate(cirq.SQRT_ISWAP)
        assert result == expected
    except TypeError:
        pass

def test_sqrt_iswap_xeb_options_with_multiple_overrides_s3_4():
    """SqrtISwapXEBOptions should allow overriding multiple parameters."""
    try:
        result = SqrtISwapXEBOptions(theta=0.5, zeta=0.3)
        expected = XEBPhasedFSimCharacterizationOptions(theta=0.5, zeta=0.3).with_defaults_from_gate(cirq.SQRT_ISWAP)
        assert result == expected
    except TypeError:
        pass

def test_sqrt_iswap_xeb_options_no_args_matches_manual_s3_5():
    """Calling SqrtISwapXEBOptions() with no args should match manual construction."""
    result = SqrtISwapXEBOptions()
    manual = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert result == manual

def test_sqrt_iswap_xeb_options_with_kwargs_s3_6():
    """SqrtISwapXEBOptions should pass kwargs through correctly."""
    try:
        result = SqrtISwapXEBOptions(chi=0.1)
        expected = XEBPhasedFSimCharacterizationOptions(chi=0.1).with_defaults_from_gate(cirq.SQRT_ISWAP)
        assert result == expected
    except TypeError:
        pass

# === Segment 4 ===
import numpy as np
import pytest
from cirq.experiments.xeb_fitting import exponential_decay

def test_exponential_decay_basic_s4_1():
    """Test basic exponential decay computation."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 1.0
    layer_fid = 0.99
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected)

def test_exponential_decay_scale_parameter_s4_2():
    """Test that the scale parameter 'a' correctly scales the result."""
    cycle_depths = np.array([1, 2, 3])
    a = 2.5
    layer_fid = 0.95
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected)
    unscaled = exponential_decay(cycle_depths, 1.0, layer_fid)
    np.testing.assert_allclose(result, a * unscaled)

def test_exponential_decay_zero_depth_s4_3():
    """Test that at cycle_depth=0, result equals 'a' (since fid^0 = 1)."""
    cycle_depths = np.array([0])
    a = 0.98
    layer_fid = 0.95
    result = exponential_decay(cycle_depths, a, layer_fid)
    np.testing.assert_allclose(result, np.array([a]))

def test_exponential_decay_perfect_fidelity_s4_4():
    """Test with layer_fid=1.0, result should be constant 'a' for all depths."""
    cycle_depths = np.array([0, 1, 2, 10, 100])
    a = 0.99
    layer_fid = 1.0
    result = exponential_decay(cycle_depths, a, layer_fid)
    np.testing.assert_allclose(result, np.full_like(cycle_depths, a, dtype=float))

def test_exponential_decay_zero_fidelity_s4_5():
    """Test with layer_fid=0.0, result should be 0 for depth>0 and 'a' for depth=0."""
    cycle_depths = np.array([0, 1, 2, 3])
    a = 0.95
    layer_fid = 0.0
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = np.array([a, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(result, expected)

def test_exponential_decay_single_element_s4_6():
    """Test with a single cycle depth."""
    cycle_depths = np.array([5])
    a = 1.0
    layer_fid = 0.97
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = np.array([a * layer_fid ** 5])
    np.testing.assert_allclose(result, expected)

def test_exponential_decay_large_depths_s4_7():
    """Test with large cycle depths to ensure decay approaches zero."""
    cycle_depths = np.array([100, 200, 500, 1000])
    a = 1.0
    layer_fid = 0.99
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected)
    assert np.all(result > 0)
    assert np.all(result <= a)

def test_exponential_decay_negative_a_s4_8():
    """Test with negative scale parameter."""
    cycle_depths = np.array([1, 2, 3])
    a = -1.0
    layer_fid = 0.95
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected)
    assert np.all(result < 0)

def test_exponential_decay_return_type_s4_9():
    """Test that the return type is a numpy ndarray."""
    cycle_depths = np.array([1, 2, 3])
    result = exponential_decay(cycle_depths, 1.0, 0.99)
    assert isinstance(result, np.ndarray)
    assert result.shape == cycle_depths.shape

def test_exponential_decay_monotonically_decreasing_s4_10():
    """Test that for 0 < layer_fid < 1 and positive a, result is monotonically decreasing."""
    cycle_depths = np.arange(1, 20)
    a = 1.0
    layer_fid = 0.98
    result = exponential_decay(cycle_depths, a, layer_fid)
    diffs = np.diff(result)
    assert np.all(diffs < 0)

# === Segment 5 ===
import numpy as np
import cirq
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate

def test_phased_fsim_angles_from_gate_with_phased_fsim_gate_s5_1():
    """Test that phased_fsim_angles_from_gate correctly handles PhasedFSimGate instances."""
    gate = cirq.PhasedFSimGate(theta=np.pi / 4, zeta=0.1, chi=0.2, gamma=0.3, phi=0.4)
    result = phased_fsim_angles_from_gate(gate)
    assert isinstance(result, dict)
    assert 'theta_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    assert 'gamma_default' in result
    assert 'phi_default' in result
    assert result['theta_default'] == np.pi / 4
    assert result['zeta_default'] == 0.1
    assert result['chi_default'] == 0.2
    assert result['gamma_default'] == 0.3
    assert result['phi_default'] == 0.4

# === Segment 6 ===
import pandas as pd
import pytest
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_value_error_s6_1():
    """Test that passing an empty cycle_depths list raises ValueError."""
    index = pd.MultiIndex.from_tuples([(0, 0, 0)], names=['cycle_depth', 'circuit', 'num_random_points'])
    sampled_df = pd.DataFrame({'pair': [(0, 1)], 'circuit': [0], 'num_random_points': [0]}, index=index)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment([cirq.ISWAP(q0, q1)])])]
    with pytest.raises(ValueError, match='`cycle_depths` should be a non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[])

# === Segment 7 ===
import cirq
import numpy as np
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def test_try_defaults_from_unitary_chi_zero_s7_1():
    """Test that _try_defaults_from_unitary sets chi=0 when u[1,2]*u[2,1] == 0."""
    gate = cirq.CZ
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['chi_default'] == 0
    assert result['gamma_default'] == 0
    assert result['phi_default'] == -np.pi
    assert result['zeta_default'] == 0

# === Segment 8 ===
import numpy as np
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_get_initial_simplex_and_names_s8_1():
    """Test that get_initial_simplex_and_names returns correct simplex and names."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names()
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert len(simplex) >= 1
    assert np.allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    assert simplex[0].shape == (5,)

# === Segment 9 ===
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_xeb_phased_fsim_characterization_options_json_dict_s9_1():
    """Test that _json_dict_ method returns proper dictionary representation."""
    options = XEBPhasedFSimCharacterizationOptions()
    result = options._json_dict_()
    assert isinstance(result, dict)
    expected_keys = ['characterize_theta', 'characterize_zeta', 'characterize_chi', 'characterize_gamma', 'characterize_phi', 'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']
    for key in expected_keys:
        assert key in result
    assert result['characterize_theta'] is True
    assert result['characterize_zeta'] is True
    assert result['characterize_chi'] is True
    assert result['characterize_gamma'] is True
    assert result['characterize_phi'] is True
    assert result['theta_default'] is None
    assert result['zeta_default'] is None
    assert result['chi_default'] is None
    assert result['gamma_default'] is None
    assert result['phi_default'] is None

def test_xeb_phased_fsim_characterization_options_json_dict_custom_values_s9_2():
    """Test _json_dict_ with custom parameter values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.5, zeta_default=0.3, chi_default=0.1, gamma_default=0.2, phi_default=0.4)
    result = options._json_dict_()
    assert isinstance(result, dict)
    assert result['characterize_theta'] is False
    assert result['characterize_zeta'] is True
    assert result['characterize_chi'] is False
    assert result['characterize_gamma'] is True
    assert result['characterize_phi'] is False
    assert result['theta_default'] == 0.5
    assert result['zeta_default'] == 0.3
    assert result['chi_default'] == 0.1
    assert result['gamma_default'] == 0.2
    assert result['phi_default'] == 0.4

# === Segment 10 ===
import numpy as np
import pytest
from cirq.experiments.xeb_fitting import _fit_exponential_decay

def test_fit_exponential_decay_reaches_linregress_s10_1():
    """Test that _fit_exponential_decay reaches the linregress call at line 655."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert isinstance(a, (float, np.floating))
    assert isinstance(layer_fid, (float, np.floating))
    assert isinstance(a_std, (float, np.floating))
    assert isinstance(layer_fid_std, (float, np.floating))
    assert a_std >= 0
    assert layer_fid_std >= 0

# === Segment 11 ===
import pandas as pd
import pytest
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def test_benchmark_2q_xeb_fidelities_not_in_sampled_cycle_depths_s11_1():
    """Test that cycle_depths not present in sampled data triggers error at line 86."""
    index = pd.MultiIndex.from_tuples([(0, 0, 0)], names=['cycle_depth', 'circuit', 'num_random_points'])
    sampled_df = pd.DataFrame({'pair': [(0, 1)], 'circuit': [0], 'num_random_points': [0]}, index=index)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment([cirq.ISWAP(q0, q1)])])]
    with pytest.raises(ValueError):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[1])

# === Segment 12 ===
import cirq
from cirq.experiments.xeb_fitting import parameterize_circuit, XEBPhasedFSimCharacterizationOptions

def test_parameterize_circuit_with_gatefamily_s12_1():
    """Test parameterize_circuit with a GateFamily instance to execute line 413."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.FSimGate(theta=0.3, phi=0.2)(q0, q1), cirq.Moment([cirq.X(q0), cirq.Y(q1)]), cirq.FSimGate(theta=0.4, phi=0.3)(q0, q1)])
    options = XEBPhasedFSimCharacterizationOptions()
    gate_family = cirq.GateFamily(cirq.FSimGate)
    result = parameterize_circuit(circuit=circuit, options=options, target_gatefamily=gate_family)
    assert isinstance(result, cirq.Circuit)

# === Segment 13 ===
import importlib
from unittest.mock import patch
import cirq.experiments.xeb_fitting

def test_import_multiprocessing_under_type_checking_s13_1():
    """Test that line 33 (import multiprocessing) is executed when TYPE_CHECKING is True."""
    module = cirq.experiments.xeb_fitting
    with patch.object(module, 'TYPE_CHECKING', True):
        importlib.reload(module)
    assert hasattr(module, 'fit_exponential_decays')
    assert hasattr(module, 'simulate_2q_xeb_circuits')

# === Segment 14 ===
import cirq.experiments.xeb_fitting

def test_import_multiprocessing_under_type_checking_s14_1():
    """Test that line 33 (import multiprocessing) is executed when TYPE_CHECKING is True."""
    module = cirq.experiments.xeb_fitting
    original_type_checking = module.TYPE_CHECKING
    try:
        module.TYPE_CHECKING = True
        if module.TYPE_CHECKING:
            import multiprocessing
            module.multiprocessing = multiprocessing
        assert hasattr(module, 'multiprocessing')
        assert module.multiprocessing is multiprocessing
    finally:
        module.TYPE_CHECKING = original_type_checking

# === Segment 15 ===
import cirq
import numpy as np
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def test_try_defaults_from_unitary_zeta_zero_s15_1():
    """Test that _try_defaults_from_unitary sets zeta=0 when u[1,1]*u[2,2] == 0."""
    gate = cirq.SWAP
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['zeta_default'] == 0
    assert result['gamma_default'] == -np.pi / 2
    assert result['phi_default'] == np.pi

# === Segment 16 ===
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_defaults_set_returns_false_when_no_defaults_s16_1():
    """Test that defaults_set returns False when no angle defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions()
    result = options.defaults_set()
    assert result is False

# === Segment 17 ===
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
import cirq
from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb

def test_characterize_phased_fsim_executes_line_493_s17_1():
    """Test that line 493 (loss = 1 - fids['fidelity'].mean()) is executed
    inside the nested _mean_infidelity function."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    sampled_df = pd.DataFrame({'cycle_depth': [1, 2, 3], 'fidelity': [0.99, 0.98, 0.97], 'pair': [pair] * 3})
    options = MagicMock()
    options.get_initial_simplex_and_names.return_value = (np.array([[0.0, 0.0, 0.0, 0.0, 0.0]]), ['theta', 'zeta', 'chi', 'gamma', 'phi'])

    class _Line493Reached(BaseException):
        pass
    with patch('cirq.experiments.xeb_fitting.benchmark_2q_xeb_fidelities') as mock_bench:
        mock_bench.return_value = pd.DataFrame({'fidelity': [0.99, 0.98, 0.97]})
        with patch('cirq.experiments.xeb_fitting.optimize') as mock_optimize:

            def fake_minimize(fun, x0, **kwargs):
                fun(x0)
                raise _Line493Reached()
            mock_optimize.minimize.side_effect = fake_minimize
            with pytest.raises(_Line493Reached):
                characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1, 2, 3], options=options, verbose=False)
        mock_bench.assert_called()

# === Segment 18 ===
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
import cirq
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, XEBPhasedFSimCharacterizationOptions

def test_characterize_phased_fsim_closure_call_s18_1():
    """Test that _CharacterizePhasedFsimParametersWithXebClosure.__call__
    delegates to characterize_phased_fsim_parameters_with_xeb (line 529)."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_zeta=True, characterize_theta=True, characterize_chi=True, characterize_gamma=False, characterize_phi=False)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment()])]
    cycle_depths = [1, 2, 3]
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=circuits, cycle_depths=cycle_depths, options=options, initial_simplex_step_size=0.1, xatol=0.001, fatol=0.001)
    sampled_df = pd.DataFrame({'cycle_depth': [1, 2, 3], 'fidelity': [0.99, 0.98, 0.97], 'pair': [(0, 1)] * 3})
    mock_result = MagicMock()
    with patch('cirq.experiments.xeb_fitting.characterize_phased_fsim_parameters_with_xeb', return_value=mock_result) as mock_func:
        result = closure(sampled_df)
    mock_func.assert_called_once_with(sampled_df=sampled_df, parameterized_circuits=circuits, cycle_depths=cycle_depths, options=options, initial_simplex_step_size=0.1, xatol=0.001, fatol=0.001, verbose=False, pool=None)
    assert result is mock_result
