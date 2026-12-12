# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_1():
    result = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert result == {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_2():
    result = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert result == {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}

def test_phased_fsim_angles_from_gate_fsim_gate_s0_3():
    gate = ops.FSimGate(theta=0.3, phi=0.7)
    result = phased_fsim_angles_from_gate(gate)
    assert result == {'theta_default': 0.3, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.7}

def test_phased_fsim_angles_from_gate_phased_fsim_gate_s0_4():
    gate = ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert result == {'theta_default': 0.1, 'zeta_default': 0.2, 'chi_default': 0.3, 'gamma_default': 0.4, 'phi_default': 0.5}

def test_phased_fsim_angles_from_gate_unknown_gate_raises_s0_5():

    class UnknownGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(UnknownGate())

# === Segment 1 ===
import dataclasses
import numpy as np
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, XEBCharacterizationOptions

def _make_options(**overrides):
    """Build a concrete XEBPhasedFSimCharacterizationOptions with sensible defaults."""
    defaults = dict(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    defaults.update(overrides)
    return XEBPhasedFSimCharacterizationOptions(**defaults)

def test_get_initial_simplex_and_names_all_parameters_s1_1():
    options = _make_options()
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    x0 = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5])
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], x0)
    for i in range(5):
        expected = x0.copy()
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_get_initial_simplex_and_names_custom_step_size_s1_2():
    options = _make_options()
    step = 0.25
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=step)
    x0 = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5])
    assert simplex.shape == (6, 5)
    for i in range(5):
        expected = x0.copy()
        expected[i] += step
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_get_initial_simplex_and_names_subset_of_parameters_s1_3():
    options = _make_options(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'chi', 'phi']
    x0 = np.asarray([0.1, 0.3, 0.5])
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], x0)
    for i in range(3):
        expected = x0.copy()
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_get_initial_simplex_and_names_single_parameter_s1_4():
    options = _make_options(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta']
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[0], [0.1])
    np.testing.assert_allclose(simplex[1], [0.2])

def test_get_initial_simplex_and_names_no_parameters_s1_5():
    options = _make_options(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == []
    assert simplex.shape == (1, 0)

def test_get_initial_simplex_and_names_missing_default_raises_s1_6():
    options = _make_options(theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)

def test_get_initial_simplex_and_names_missing_default_raises_for_other_symbol_s1_7():
    options = _make_options(phi_default=None)
    with pytest.raises(ValueError, match='phi_default was not set'):
        options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)

def test_get_initial_simplex_and_names_returns_ndarray_and_list_s1_8():
    options = _make_options()
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert isinstance(simplex, np.ndarray)
    assert isinstance(names, list)
    assert all((isinstance(n, str) for n in names))

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
from cirq.experiments.xeb_fitting import fit_exponential_decays

def _make_fidelities_df(pairs, cycle_depths, layer_i=None, pair_i=None, with_variance=False):
    rows = []
    for pair in pairs:
        for cd in cycle_depths:
            fid = 0.9 * 0.99 ** cd
            row = {'pair': pair, 'cycle_depth': cd, 'fidelity': fid}
            if layer_i is not None:
                row['layer_i'] = layer_i
            if pair_i is not None:
                row['pair_i'] = pair_i
            if with_variance:
                row['fidelity_variance'] = 1e-06
            rows.append(row)
    return pd.DataFrame(rows)

def test_fit_exponential_decays_basic_s2_1():
    df = _make_fidelities_df(pairs=[(0, 1)], cycle_depths=[1, 2, 3, 4, 5])
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    assert 'cycle_depths' in result.columns
    assert 'fidelities' in result.columns
    assert len(result) == 1
    row = result.iloc[0]
    assert np.isclose(row['a'], 0.9, atol=0.001)
    assert np.isclose(row['layer_fid'], 0.99, atol=0.001)
    assert np.array_equal(row['cycle_depths'], np.array([1, 2, 3, 4, 5]))
    assert np.allclose(row['fidelities'], 0.9 * 0.99 ** np.array([1, 2, 3, 4, 5]))

def test_fit_exponential_decays_multiple_pairs_s2_2():
    df = _make_fidelities_df(pairs=[(0, 1), (2, 3)], cycle_depths=[1, 2, 3, 4, 5])
    result = fit_exponential_decays(df)
    assert len(result) == 2
    assert set(result.index.get_level_values('pair')) == {(0, 1), (2, 3)}

def test_fit_exponential_decays_with_layer_and_pair_i_s2_3():
    df = _make_fidelities_df(pairs=[(0, 1)], cycle_depths=[1, 2, 3, 4, 5], layer_i=0, pair_i=0)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    assert 'layer_i' in result.index.names
    assert 'pair_i' in result.index.names
    assert 'pair' in result.index.names

def test_fit_exponential_decays_with_fidelity_variance_s2_4():
    df = _make_fidelities_df(pairs=[(0, 1)], cycle_depths=[1, 2, 3, 4, 5], with_variance=True)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    layer_fid_std = np.asarray(result.iloc[0]['layer_fid_std'])
    assert np.all(layer_fid_std >= 0.001 - 1e-09)

def test_fit_exponential_decays_no_variance_column_s2_5():
    df = _make_fidelities_df(pairs=[(0, 1)], cycle_depths=[1, 2, 3, 4, 5])
    assert 'fidelity_variance' not in df.columns
    result = fit_exponential_decays(df)
    assert len(result) == 1
    assert np.all(np.isfinite(np.asarray(result.iloc[0]['layer_fid_std'])))

# === Segment 3 ===
import dataclasses
import pytest
import cirq
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def test_get_parameterized_gate_all_characterized_s3_1():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta is THETA_SYMBOL
    assert gate.zeta is ZETA_SYMBOL
    assert gate.chi is CHI_SYMBOL
    assert gate.gamma is GAMMA_SYMBOL
    assert gate.phi is PHI_SYMBOL

def test_get_parameterized_gate_none_characterized_s3_2():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == 0.1
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.gamma == 0.4
    assert gate.phi == 0.5

def test_get_parameterized_gate_mixed_s3_3():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, zeta_default=0.25, gamma_default=0.75)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta is THETA_SYMBOL
    assert gate.zeta == 0.25
    assert gate.chi is CHI_SYMBOL
    assert gate.gamma == 0.75
    assert gate.phi is PHI_SYMBOL

def test_get_parameterized_gate_defaults_are_used_s3_4():
    options = XEBPhasedFSimCharacterizationOptions()
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta is THETA_SYMBOL
    assert gate.zeta is ZETA_SYMBOL
    assert gate.chi is CHI_SYMBOL
    assert gate.gamma is GAMMA_SYMBOL
    assert gate.phi is PHI_SYMBOL

# === Segment 4 ===
import cirq
from cirq import ops
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_should_parameterize_phased_fsim_gate_s4_1():
    q0, q1 = cirq.LineQubit.range(2)
    gate = ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    op = gate.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_should_parameterize_iswap_pow_gate_s4_2():
    q0, q1 = cirq.LineQubit.range(2)
    gate = ops.ISwapPowGate(exponent=0.5)
    op = gate.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_should_parameterize_fsim_gate_s4_3():
    q0, q1 = cirq.LineQubit.range(2)
    gate = ops.FSimGate(theta=0.1, phi=0.2)
    op = gate.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is True

def test_should_not_parameterize_other_gates_s4_4():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CZ(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is False
    op_x = cirq.X(q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_x) is False
    op_meas = cirq.measure(q0, key='m')
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_meas) is False

def test_should_parameterize_returns_bool_s4_5():
    q0, q1 = cirq.LineQubit.range(2)
    op = ops.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0).on(q0, q1)
    result = XEBPhasedFSimCharacterizationOptions.should_parameterize(op)
    assert isinstance(result, bool)

# === Segment 5 ===
import dataclasses
import pytest
import cirq
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, XEBCharacterizationOptions, phased_fsim_angles_from_gate

def test_with_defaults_from_gate_basic_s5_1():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.characterize_theta is True
    assert new_opts.characterize_zeta is False
    assert new_opts.characterize_chi is True
    assert new_opts.characterize_gamma is False
    assert new_opts.characterize_phi is True
    assert new_opts.theta_default == pytest.approx(0.11)
    assert new_opts.zeta_default == pytest.approx(0.22)
    assert new_opts.chi_default == pytest.approx(0.33)
    assert new_opts.gamma_default == pytest.approx(0.44)
    assert new_opts.phi_default == pytest.approx(0.55)
    assert opts.theta_default == pytest.approx(0.1)
    assert opts.zeta_default == pytest.approx(0.2)

def test_with_defaults_from_gate_returns_new_instance_s5_2():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts is not opts
    assert isinstance(new_opts, XEBPhasedFSimCharacterizationOptions)

def test_with_defaults_from_gate_custom_func_s5_3():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)

    def custom_func(gate):
        return dict(theta_default=1.0, zeta_default=2.0, chi_default=3.0, gamma_default=4.0, phi_default=5.0)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    new_opts = opts.with_defaults_from_gate(gate, gate_to_angles_func=custom_func)
    assert new_opts.theta_default == pytest.approx(1.0)
    assert new_opts.zeta_default == pytest.approx(2.0)
    assert new_opts.chi_default == pytest.approx(3.0)
    assert new_opts.gamma_default == pytest.approx(4.0)
    assert new_opts.phi_default == pytest.approx(5.0)

def test_with_defaults_from_gate_default_func_matches_helper_s5_4():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.7, zeta=0.8, chi=0.9, gamma=1.0, phi=1.1)
    new_opts = opts.with_defaults_from_gate(gate)
    expected = phased_fsim_angles_from_gate(gate)
    assert new_opts.theta_default == pytest.approx(expected['theta_default'])
    assert new_opts.zeta_default == pytest.approx(expected['zeta_default'])
    assert new_opts.chi_default == pytest.approx(expected['chi_default'])
    assert new_opts.gamma_default == pytest.approx(expected['gamma_default'])
    assert new_opts.phi_default == pytest.approx(expected['phi_default'])

def test_with_defaults_from_gate_zero_angles_s5_5():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == pytest.approx(0.0)
    assert new_opts.zeta_default == pytest.approx(0.0)
    assert new_opts.chi_default == pytest.approx(0.0)
    assert new_opts.gamma_default == pytest.approx(0.0)
    assert new_opts.phi_default == pytest.approx(0.0)

# === Segment 6 ===
import numpy as np
import pytest
from scipy import optimize, stats
from cirq.experiments.xeb_fitting import _fit_exponential_decay

def exponential_decay(x, a, layer_fid):
    return a * layer_fid ** x

def test_fit_exponential_decay_normal_s6_1():
    a_true = 0.95
    layer_fid_true = 0.98
    cycle_depths = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true)
    rng = np.random.default_rng(42)
    fidelities = fidelities + rng.normal(0, 0.001, size=fidelities.shape)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert np.isclose(a, a_true, atol=0.05)
    assert np.isclose(layer_fid, layer_fid_true, atol=0.01)
    assert a_std >= 0
    assert layer_fid_std >= 0
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)

def test_fit_exponential_decay_perfect_data_s6_2():
    a_true = 0.9
    layer_fid_true = 0.95
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert np.isclose(a, a_true, atol=1e-06)
    assert np.isclose(layer_fid, layer_fid_true, atol=1e-06)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_fit_exponential_decay_all_nonpositive_s6_3():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.0, -0.1, -0.2, 0.0, -0.3])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_fit_exponential_decay_single_positive_s6_4():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.0, 0.5, -0.1, 0.0, -0.2])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_fit_exponential_decay_two_positive_s6_5():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.0, 0.5, 0.3, 0.0, -0.2])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert np.isfinite(a)
    assert np.isfinite(layer_fid)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)
    assert 0 <= a <= 1
    assert 0 <= layer_fid <= 1

def test_fit_exponential_decay_clipping_initial_guess_s6_6():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert 0 <= a <= 1
    assert 0 <= layer_fid <= 1
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)

def test_fit_exponential_decay_returns_tuple_of_floats_s6_7():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    result = _fit_exponential_decay(cycle_depths, fidelities)
    assert isinstance(result, tuple)
    assert len(result) == 4
    for val in result:
        assert isinstance(val, (float, np.floating))

# === Segment 7 ===
import dataclasses
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions
from cirq import protocols

def test_json_dict_returns_dict_with_expected_keys_s7_1():
    opts = XEBPhasedFSimCharacterizationOptions()
    result = opts._json_dict_()
    assert isinstance(result, dict)
    field_names = {f.name for f in dataclasses.fields(opts)}
    assert set(result.keys()) == field_names

def test_json_dict_matches_dataclass_json_dict_s7_2():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts._json_dict_() == protocols.dataclass_json_dict(opts)

def test_json_dict_roundtrip_via_cirq_json_s7_3():
    opts = XEBPhasedFSimCharacterizationOptions()
    json_dict = opts._json_dict_()
    import json
    serialized = json.dumps(json_dict)
    assert isinstance(serialized, str)
    deserialized = json.loads(serialized)
    assert deserialized == json_dict

def test_json_dict_with_custom_values_s7_4():
    opts = XEBPhasedFSimCharacterizationOptions()
    d1 = opts._json_dict_()
    d2 = opts._json_dict_()
    assert d1 == d2
    d1['__extra__'] = 123
    assert opts._json_dict_() == d2

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def test_try_defaults_from_unitary_reaches_line_205_zero_sin_s8_1():
    """Test _try_defaults_from_unitary reaches line 205 with phased_sin_theta_2 == 0.

    Uses the identity matrix as the unitary, which gives:
      u[1, 2] = 0 and u[2, 1] = 0
    so phased_sin_theta_2 = u[1, 2] * u[2, 1] = 0, exercising the
    `if phased_sin_theta_2 == 0:` branch at line 205.
    """
    identity_unitary = np.eye(4, dtype=complex)
    gate = cirq.MatrixGate(identity_unitary)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert isinstance(result, dict)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in result, f'Missing key {key!r} in result: {result}'
    assert np.isclose(result['gamma_default'], 0.0)
    assert np.isclose(result['phi_default'], 0.0)
    assert np.isclose(result['zeta_default'], 0.0)
    assert np.isclose(result['chi_default'], 0.0)
    assert np.isclose(result['theta_default'], 0.0)

def test_try_defaults_from_unitary_reaches_line_205_nonzero_sin_s8_2():
    """Test _try_defaults_from_unitary reaches line 205 with phased_sin_theta_2 != 0.

    Uses a SWAP-like unitary where:
      u[1, 2] = 1 and u[2, 1] = 1
    so phased_sin_theta_2 = u[1, 2] * u[2, 1] = 1 != 0, exercising the
    `else` branch following line 205.
    """
    swap_unitary = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    gate = cirq.MatrixGate(swap_unitary)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert isinstance(result, dict)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in result, f'Missing key {key!r} in result: {result}'
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert np.isfinite(result[key])

def test_try_defaults_from_unitary_returns_none_for_non_unitary_gate_s8_3():
    """Sanity check: a gate without a unitary returns None (early exit at line 192)."""

    class NoUnitaryGate(cirq.Gate):

        def num_qubits(self) -> int:
            return 2

        def _num_qubits_(self) -> int:
            return 2
    gate = NoUnitaryGate()
    assert _try_defaults_from_unitary(gate) is None

# === Segment 9 ===
import numpy as np
import pandas as pd
import pytest
from unittest import mock
import cirq
from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb, SqrtISwapXEBOptions

def test_characterize_phased_fsim_parameters_with_xeb_reaches_verbose_line_s9_1():
    """Exercise the `if verbose:` branch at line 494 inside `_mean_infidelity`.

    To reach line 494 we must:
      1. Provide a `sampled_df` whose 'pair' column has exactly one unique value
         (line 476 unpacks `(pair,) = sampled_df['pair'].unique()`).
      2. Provide a valid `options` object so that
         `options.get_initial_simplex_and_names(...)` returns a simplex and names.
      3. Ensure `_mean_infidelity` is actually invoked.  The function is passed
         as the objective to `scipy.optimize.minimize`, so we patch
         `optimize.minimize` to call the objective once.
      4. Ensure `benchmark_2q_xeb_fidelities` returns a DataFrame containing a
         'fidelity' column so that line 493 (`loss = 1 - fids['fidelity'].mean()`)
         succeeds and control flows into line 494.
    """
    q0, q1 = cirq.LineQubit.range(2)
    sampled_df = pd.DataFrame({'pair': [(q0, q1)], 'cycle_depth': [1], 'circuit_depth': [1], 'fidelity': [0.9]})
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)(q0, q1))
    parameterized_circuits = [circuit]
    cycle_depths = [1]
    options = SqrtISwapXEBOptions()
    benchmark_calls = []

    def mock_benchmark(*args, **kwargs):
        benchmark_calls.append((args, kwargs))
        return pd.DataFrame({'fidelity': [0.9, 0.8, 0.7]})

    def mock_minimize(fun, x0, **kwargs):
        fun(x0)
        return mock.MagicMock(x=x0, fun=0.1, success=True)
    with mock.patch('cirq.experiments.xeb_fitting.benchmark_2q_xeb_fidelities', mock_benchmark), mock.patch('cirq.experiments.xeb_fitting.optimize.minimize', mock_minimize):
        characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=parameterized_circuits, cycle_depths=cycle_depths, options=options, verbose=True)
    assert len(benchmark_calls) >= 1

# === Segment 10 ===
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_defaults_set_returns_false_when_no_defaults_are_set_s10_1():
    """Test that defaults_set() returns False when no defaults are provided.

    This exercises the branch where `any(defaults_set)` is False, i.e., all
    angle defaults are None, leading to the final `return False` statement.
    """
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False

def test_defaults_set_returns_false_with_explicit_none_defaults_s10_2():
    """Test that defaults_set() returns False when all defaults are explicitly None."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    assert options.defaults_set() is False

# === Segment 11 ===
import numpy as np
import pandas as pd
import cirq
from cirq.experiments.xeb_fitting import before_and_after_characterization, XEBCharacterizationResult

def test_before_and_after_characterization_executes_loop_s11_1():
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([0, 5, 10, 15, 20])
    layer_fid = 0.99
    fidelities = layer_fid ** cycle_depths
    fidelities_df_0 = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': [pair] * len(cycle_depths)}).set_index('pair')
    fidelities_df_c = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': [pair] * len(cycle_depths)}).set_index('pair')
    final_params = {pair: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}
    result = XEBCharacterizationResult(final_params=final_params, fidelities_df=fidelities_df_c, optimization_results={})
    out = before_and_after_characterization(fidelities_df_0, result)
    assert 'theta' in out.columns
    assert 'zeta' in out.columns
    assert 'chi' in out.columns
    assert 'gamma' in out.columns
    assert 'phi' in out.columns
    assert out['theta'].iloc[0] == 0.1

# === Segment 12 ===
import numpy as np
import pandas as pd
import pytest
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_s12_1():
    index = pd.MultiIndex.from_tuples([(0, 1, 0), (0, 1, 1)], names=['pair', 'cycle_depth', 'circuit_i'])
    sampled_df = pd.DataFrame({'sampled_probs': [0.1, 0.2]}, index=index)
    with pytest.raises(ValueError, match='`cycle_depths` should be a non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits=[], cycle_depths=[])
    with pytest.raises(ValueError, match='`cycle_depths` should be a non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits=[], cycle_depths=np.array([]))

# === Segment 13 ===
import numpy as np
import pandas as pd
import pytest
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def test_benchmark_2q_xeb_fidelities_executes_simulation_s13_1():
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuit = cirq.Circuit([gate.on(q0, q1) for _ in range(3)])
    index = pd.MultiIndex.from_tuples([(0, 1, 0), (0, 1, 1), (0, 1, 2)], names=['pair', 'cycle_depth', 'circuit_i'])
    sampled_df = pd.DataFrame({'sampled_probs': [0.1, 0.2, 0.3]}, index=index)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits=[circuit], cycle_depths=None)
    assert isinstance(result, pd.DataFrame)

# === Segment 14 ===
import pytest
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

def test_defaults_set_with_partial_defaults_executes_problems_line_s14_1():
    """Test that defaults_set() executes line 371 (the `problems = [` line).

    This exercises the branch where `any(defaults_set)` is True (at least one
    default is provided) but `all(defaults_set)` is False (at least one default
    is still None). In that case, the method builds a list of the missing
    default symbols and raises an error, which is exactly the code path that
    contains line 371.
    """
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError):
        options.defaults_set()
