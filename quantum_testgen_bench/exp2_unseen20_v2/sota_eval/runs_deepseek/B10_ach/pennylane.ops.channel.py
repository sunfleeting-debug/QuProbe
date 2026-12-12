# === Segment 0 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops import channel
from pennylane.ops.channel import AmplitudeDamping, BitFlip, DepolarizingChannel, GeneralizedAmplitudeDamping, PauliError, PhaseDamping, PhaseFlip, QubitChannel, ResetError, ThermalRelaxationError

def test_qubit_channels_set_contents_s0_1_s0_1():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert channel.__qubit_channels__ == expected

def test_all_matches_qubit_channels_s0_2_s0_2():
    assert set(channel.__all__) == channel.__qubit_channels__

def test_amplitude_damping_attributes_s0_3_s0_3():
    op = AmplitudeDamping(0.1, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.wires == qml.wires.Wires(0)
    assert op.parameters == [0.1]

def test_amplitude_damping_kraus_matrices_s0_4_s0_4():
    Ks = AmplitudeDamping.compute_kraus_matrices(0.3)
    assert len(Ks) == 2
    K0, K1 = Ks
    assert np.allclose(K0, np.diag([1, np.sqrt(0.7)]))
    assert np.allclose(K1, np.sqrt(0.3) * np.array([[0, 1], [0, 0]]))

def test_amplitude_damping_kraus_trace_preserving_s0_5_s0_5():
    Ks = AmplitudeDamping.compute_kraus_matrices(0.4)
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(2))

@pytest.mark.parametrize('gamma', [-0.1, 1.1])
def test_amplitude_damping_invalid_gamma_s0_6_s0_6(gamma):
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(gamma)

def test_generalized_amplitude_damping_attributes_s0_7_s0_7():
    op = GeneralizedAmplitudeDamping(0.1, 0.2, wires=0)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.parameters == [0.1, 0.2]

def test_generalized_amplitude_damping_kraus_matrices_s0_8_s0_8():
    Ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.4)
    assert len(Ks) == 4
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(2))

@pytest.mark.parametrize('gamma,p', [(-0.1, 0.5), (0.5, -0.1), (0.5, 1.1)])
def test_generalized_amplitude_damping_invalid_s0_9_s0_9(gamma, p):
    with pytest.raises(ValueError):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)

def test_phase_damping_attributes_s0_10_s0_10():
    op = PhaseDamping(0.2, wires=1)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'

def test_phase_damping_kraus_matrices_s0_11_s0_11():
    Ks = PhaseDamping.compute_kraus_matrices(0.25)
    assert len(Ks) == 2
    assert np.allclose(Ks[0], np.diag([1, np.sqrt(0.75)]))
    assert np.allclose(Ks[1], np.diag([0, np.sqrt(0.25)]))

def test_phase_damping_invalid_gamma_s0_12_s0_12():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.5)

def test_depolarizing_channel_attributes_s0_13_s0_13():
    op = DepolarizingChannel(0.1, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'
    assert op.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

def test_depolarizing_channel_kraus_matrices_s0_14_s0_14():
    Ks = DepolarizingChannel.compute_kraus_matrices(0.3)
    assert len(Ks) == 4
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(2))

def test_depolarizing_channel_invalid_p_s0_15_s0_15():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.2)

def test_bit_flip_attributes_s0_16_s0_16():
    op = BitFlip(0.1, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'

def test_bit_flip_kraus_matrices_s0_17_s0_17():
    Ks = BitFlip.compute_kraus_matrices(0.2)
    assert len(Ks) == 2
    assert np.allclose(Ks[0], np.sqrt(0.8) * np.eye(2))
    assert np.allclose(Ks[1], np.sqrt(0.2) * np.array([[0, 1], [1, 0]]))

def test_bit_flip_invalid_p_s0_18_s0_18():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)

def test_phase_flip_attributes_s0_19_s0_19():
    op = PhaseFlip(0.1, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'

def test_phase_flip_kraus_matrices_s0_20_s0_20():
    Ks = PhaseFlip.compute_kraus_matrices(0.2)
    assert len(Ks) == 2
    assert np.allclose(Ks[0], np.sqrt(0.8) * np.eye(2))
    assert np.allclose(Ks[1], np.sqrt(0.2) * np.diag([1, -1]))

def test_phase_flip_invalid_p_s0_21_s0_21():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)

def test_reset_error_attributes_s0_22_s0_22():
    op = ResetError(0.1, 0.2, wires=0)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.parameters == [0.1, 0.2]

def test_reset_error_kraus_matrices_s0_23_s0_23():
    Ks = ResetError.compute_kraus_matrices(0.1, 0.2)
    assert len(Ks) == 5
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(2))

@pytest.mark.parametrize('p0,p1', [(-0.1, 0.2), (0.1, -0.2), (0.6, 0.6)])
def test_reset_error_invalid_s0_24_s0_24(p0, p1):
    with pytest.raises(ValueError):
        ResetError.compute_kraus_matrices(p0, p1)

def test_pauli_error_attributes_s0_25_s0_25():
    op = PauliError(['X', 'Z'], 0.1, wires=[0, 1])
    assert op.num_params == 1
    assert op.hyperparameters['operators'] == ['X', 'Z']
    assert op.resource_params == {'operators': ['X', 'Z']}

def test_pauli_error_kraus_matrices_s0_26_s0_26():
    Ks = PauliError.compute_kraus_matrices(0.2, ['X', 'Z'])
    assert len(Ks) == 2
    assert Ks[0].shape == (4, 4)
    assert Ks[1].shape == (4, 4)
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(4))

def test_pauli_error_invalid_operators_s0_27_s0_27():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError(['A'], 0.1, wires=[0])

def test_pauli_error_invalid_p_s0_28_s0_28():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=[0])

def test_pauli_error_wire_mismatch_s0_29_s0_29():
    with pytest.raises(ValueError, match='The number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=[0])

def test_pauli_error_large_wire_warning_s0_30_s0_30():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        PauliError(['I'] * 21, 0.1, wires=list(range(21)))
    assert any(('Kronecker matrices' in str(w.message) for w in record))

def test_qubit_channel_attributes_s0_31_s0_31():
    K_list = AmplitudeDamping.compute_kraus_matrices(0.5)
    op = QubitChannel(K_list, wires=0)
    assert op.grad_method is None
    assert op.wires == qml.wires.Wires(0)

def test_qubit_channel_compute_kraus_matrices_s0_32_s0_32():
    K_list = [np.eye(2)]
    result = QubitChannel.compute_kraus_matrices(*K_list)
    assert len(result) == 1
    assert np.allclose(result[0], np.eye(2))

def test_qubit_channel_non_square_error_s0_33_s0_33():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)

def test_qubit_channel_mismatched_shapes_error_s0_34_s0_34():
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)

def test_qubit_channel_non_trace_preserving_error_s0_35_s0_35():
    with pytest.raises(ValueError, match='Only trace preserving channels'):
        QubitChannel([2 * np.eye(2)], wires=0)

def test_thermal_relaxation_error_attributes_s0_36_s0_36():
    op = ThermalRelaxationError(0.1, 1.0, 0.5, 0.1, wires=0)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.parameters == [0.1, 1.0, 0.5, 0.1]

def test_thermal_relaxation_error_kraus_small_t2_s0_37_s0_37():
    Ks = ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, 0.1)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(2))

def test_thermal_relaxation_error_kraus_large_t2_s0_38_s0_38():
    Ks = ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.0, 0.1)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    assert np.allclose(total, np.eye(2))

@pytest.mark.parametrize('pe,t1,t2,tg', [(1.5, 1.0, 0.5, 0.1), (0.1, -1.0, 0.5, 0.1), (0.1, 1.0, -0.5, 0.1), (0.1, 1.0, 0.5, -0.1), (0.1, 1.0, 3.0, 0.1)])
def test_thermal_relaxation_error_invalid_s0_39_s0_39(pe, t1, t2, tg):
    with pytest.raises(ValueError):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
import warnings
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops import channel as ch

def test_amplitude_damping_gamma_zero_is_identity_s1_1_s0_40():
    K = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
    assert len(K) == 2
    assert np.allclose(K[0], np.eye(2))
    assert np.allclose(K[1], np.zeros((2, 2)), atol=1e-06)

def test_amplitude_damping_gamma_one_full_decay_s1_2_s0_41():
    K = ch.AmplitudeDamping.compute_kraus_matrices(1.0)
    assert np.allclose(K[0], np.diag([1.0, 0.0]), atol=1e-06)
    assert np.allclose(K[1], np.array([[0.0, 1.0], [0.0, 0.0]]), atol=1e-06)

@pytest.mark.parametrize('gamma', [-0.1, 1.1, 2.0, -1.0])
def test_amplitude_damping_invalid_gamma_raises_s1_3_s0_42(gamma):
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(gamma)

def test_amplitude_damping_wires_wrapped_s1_4_s0_43():
    op = ch.AmplitudeDamping(0.3, wires=2)
    assert op.wires == qml.wires.Wires([2])
    assert op.num_wires == 1

def test_generalized_amplitude_damping_returns_four_kraus_s1_5_s0_44():
    K = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.2, 0.4)
    assert len(K) == 4
    total = sum((k.conj().T @ k for k in K))
    assert np.allclose(total, np.eye(2), atol=1e-06)

@pytest.mark.parametrize('gamma,p', [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)])
def test_generalized_amplitude_damping_invalid_params_s1_6_s0_45(gamma, p):
    with pytest.raises(ValueError):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)

def test_generalized_amplitude_damping_p_zero_matches_amplitude_damping_s1_7_s0_46():
    K_gad = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.0)
    K_ad = ch.AmplitudeDamping.compute_kraus_matrices(0.3)
    assert np.allclose(K_gad[0], K_ad[0], atol=1e-06)
    assert np.allclose(K_gad[1], K_ad[1], atol=1e-06)

def test_phase_damping_gamma_zero_identity_s1_8_s0_47():
    K = ch.PhaseDamping.compute_kraus_matrices(0.0)
    assert np.allclose(K[0], np.eye(2), atol=1e-06)
    assert np.allclose(K[1], np.zeros((2, 2)), atol=1e-06)

def test_phase_damping_gamma_one_s1_9_s0_48():
    K = ch.PhaseDamping.compute_kraus_matrices(1.0)
    assert np.allclose(K[0], np.diag([1.0, 0.0]), atol=1e-06)
    assert np.allclose(K[1], np.diag([0.0, 1.0]), atol=1e-06)

@pytest.mark.parametrize('gamma', [-0.5, 1.5])
def test_phase_damping_invalid_gamma_s1_10_s0_49(gamma):
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.PhaseDamping.compute_kraus_matrices(gamma)

def test_depolarizing_p_zero_identity_s1_11_s0_50():
    K = ch.DepolarizingChannel.compute_kraus_matrices(0.0)
    assert np.allclose(K[0], np.eye(2), atol=1e-06)
    for k in K[1:]:
        assert np.allclose(k, np.zeros((2, 2)), atol=1e-06)

def test_depolarizing_p_one_uniform_s1_12_s0_51():
    K = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
    expected = 1.0 / np.sqrt(3)
    assert np.allclose(K[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K[1], expected * np.array([[0, 1], [1, 0]]), atol=1e-06)
    assert np.allclose(K[2], expected * np.array([[0, -1j], [1j, 0]]), atol=1e-06)
    assert np.allclose(K[3], expected * np.array([[1, 0], [0, -1]]), atol=1e-06)

@pytest.mark.parametrize('p', [-0.01, 1.01])
def test_depolarizing_invalid_p_s1_13_s0_52(p):
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.DepolarizingChannel.compute_kraus_matrices(p)

def test_depolarizing_grad_recipe_present_s1_14_s0_53():
    assert ch.DepolarizingChannel.grad_method == 'A'
    assert ch.DepolarizingChannel.grad_recipe is not None

def test_bit_flip_p_zero_identity_s1_15_s0_54():
    K = ch.BitFlip.compute_kraus_matrices(0.0)
    assert np.allclose(K[0], np.eye(2), atol=1e-06)
    assert np.allclose(K[1], np.zeros((2, 2)), atol=1e-06)

def test_bit_flip_p_one_s1_16_s0_55():
    K = ch.BitFlip.compute_kraus_matrices(1.0)
    assert np.allclose(K[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K[1], np.array([[0, 1], [1, 0]]), atol=1e-06)

@pytest.mark.parametrize('p', [-0.1, 1.1])
def test_bit_flip_invalid_p_s1_17_s0_56(p):
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.BitFlip.compute_kraus_matrices(p)

def test_phase_flip_p_one_s1_18_s0_57():
    K = ch.PhaseFlip.compute_kraus_matrices(1.0)
    assert np.allclose(K[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K[1], np.diag([1.0, -1.0]), atol=1e-06)

@pytest.mark.parametrize('p', [-0.1, 1.1])
def test_phase_flip_invalid_p_s1_19_s0_58(p):
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PhaseFlip.compute_kraus_matrices(p)

def test_reset_error_returns_five_kraus_s1_20_s0_59():
    K = ch.ResetError.compute_kraus_matrices(0.1, 0.2)
    assert len(K) == 5
    total = sum((k.conj().T @ k for k in K))
    assert np.allclose(total, np.eye(2), atol=1e-06)

@pytest.mark.parametrize('p0,p1', [(-0.1, 0.1), (0.1, -0.1), (0.6, 0.6)])
def test_reset_error_invalid_params_s1_21_s0_60(p0, p1):
    with pytest.raises(ValueError):
        ch.ResetError.compute_kraus_matrices(p0, p1)

def test_reset_error_p0_invalid_message_s1_22_s0_61():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(-0.1, 0.1)

def test_reset_error_p1_invalid_message_s1_23_s0_62():
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.1, -0.1)

def test_reset_error_sum_invalid_message_s1_24_s0_63():
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.6, 0.6)

def test_pauli_error_invalid_operator_raises_s1_25_s0_64():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        ch.PauliError('A', 0.1, wires=[0])

def test_pauli_error_invalid_p_raises_s1_26_s0_65():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PauliError('X', 1.5, wires=[0])

def test_pauli_error_wire_mismatch_raises_s1_27_s0_66():
    with pytest.raises(ValueError, match='The number of operators must match'):
        ch.PauliError('XY', 0.1, wires=[0])

def test_pauli_error_resource_params_s1_28_s0_67():
    op = ch.PauliError('XY', 0.1, wires=[0, 1])
    assert op.resource_params == {'operators': 'XY'}

def test_pauli_error_kraus_identity_operator_s1_29_s0_68():
    K = ch.PauliError.compute_kraus_matrices(0.0, 'I')
    assert np.allclose(K[0], np.eye(2), atol=1e-06)
    assert np.allclose(K[1], np.zeros((2, 2)), atol=1e-06)

def test_pauli_error_kraus_y_operator_complex_s1_30_s0_69():
    K = ch.PauliError.compute_kraus_matrices(1.0, 'Y')
    assert np.allclose(K[1], np.array([[0, -1j], [1j, 0]]), atol=1e-06)

def test_pauli_error_multi_qubit_kron_shape_s1_31_s0_70():
    K = ch.PauliError.compute_kraus_matrices(0.5, 'XZ')
    assert K[0].shape == (4, 4)
    assert K[1].shape == (4, 4)

def test_pauli_error_large_nq_warns_s1_32_s0_71():
    with pytest.warns(UserWarning, match='Kronecker matrices will have dimensions'):
        ch.PauliError('X' * 21, 0.1, wires=list(range(21)))

def test_pauli_error_unflatten_roundtrip_s1_33_s0_72():
    op = ch.PauliError('XZ', 0.3, wires=[0, 1])
    data, metadata = op._flatten()
    new_op = ch.PauliError._unflatten(data, metadata)
    assert new_op.hyperparameters['operators'] == 'XZ'
    assert new_op.wires == op.wires

def test_qubit_channel_valid_identity_s1_34_s0_73():
    op = ch.QubitChannel([np.eye(2)], wires=0)
    assert op.num_params == 1

def test_qubit_channel_non_square_raises_s1_35_s0_74():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        ch.QubitChannel([np.zeros((2, 3))], wires=0)

def test_qubit_channel_mismatched_shapes_raises_s1_36_s0_75():
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        ch.QubitChannel([np.eye(2), np.eye(4)], wires=0)

def test_qubit_channel_non_trace_preserving_raises_s1_37_s0_76():
    with pytest.raises(ValueError, match='Only trace preserving channels'):
        ch.QubitChannel([2 * np.eye(2)], wires=0)

def test_qubit_channel_compute_kraus_returns_list_s1_38_s0_77():
    mats = [np.eye(2), np.zeros((2, 2))]
    out = ch.QubitChannel.compute_kraus_matrices(*mats)
    assert isinstance(out, list)
    assert len(out) == 2

def test_qubit_channel_flatten_s1_39_s0_78():
    op = ch.QubitChannel([np.eye(2)], wires=0)
    data, metadata = op._flatten()
    assert metadata[0] == op.wires

def test_thermal_relaxation_returns_six_kraus_s1_40_s0_79():
    K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, 0.1)
    assert len(K) == 6

@pytest.mark.parametrize('pe,t1,t2,tg,match', [(1.5, 1.0, 0.5, 0.1, 'pe must be between 0 and 1'), (0.1, 1.0, 0.5, -0.1, 'Invalid gate_time'), (0.1, -1.0, 0.5, 0.1, 'Invalid T_1'), (0.1, 1.0, -0.5, 0.1, 'Invalid T_2'), (0.1, 1.0, 3.0, 0.1, 'T_2 greater than 2 \\* T_1')])
def test_thermal_relaxation_invalid_params_s1_41_s0_80(pe, t1, t2, tg, match):
    with pytest.raises(ValueError, match=match):
        ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)

def test_thermal_relaxation_small_t2_branch_s1_42_s0_81():
    K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, 0.1)
    assert len(K) == 6
    total = sum((k.conj().T @ k for k in K))
    assert np.allclose(total, np.eye(2), atol=1e-06)

def test_thermal_relaxation_large_t2_branch_s1_43_s0_82():
    K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.5, 1.0, 0.1)
    assert len(K) == 6

def test_qubit_channels_set_contents_s1_44_s0_83():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert ch.__qubit_channels__ == expected
    assert set(ch.__all__) == expected

# === Segment 1 ===
import numpy as np
import pytest
import pennylane.ops.channel as ch

def test_pauli_error_p_zero_allowed_s1_1():
    """p=0.0 is a legal probability and must be accepted."""
    op = ch.PauliError('X', 0.0, wires=0)
    assert op is not None
    assert op.parameters[0] == 0.0
