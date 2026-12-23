# === Segment 0 ===
import pytest
import numpy as np
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, ResetError, PauliError, PhaseFlip, QubitChannel, ThermalRelaxationError

def test_amplitude_damping_init_basic_s0_1_s0_1():
    ch = AmplitudeDamping(0.1, wires=0)
    assert ch.num_params == 1
    assert ch.num_wires == 1
    assert ch.data == (0.1,)
    assert list(ch.wires) == [0]

def test_amplitude_damping_init_with_id_s0_2_s0_2():
    ch = AmplitudeDamping(0.2, wires=0, id='amp')
    assert ch.data == (0.2,)

def test_amplitude_damping_compute_kraus_valid_s0_3_s0_3():
    kraus = AmplitudeDamping.compute_kraus_matrices(0.3)
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_amplitude_damping_compute_kraus_gamma_zero_s0_4_s0_4():
    kraus = AmplitudeDamping.compute_kraus_matrices(0.0)
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_amplitude_damping_compute_kraus_gamma_one_s0_5_s0_5():
    kraus = AmplitudeDamping.compute_kraus_matrices(1.0)
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_amplitude_damping_invalid_gamma_negative_s0_6_s0_6():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_amplitude_damping_invalid_gamma_above_one_s0_7_s0_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_amplitude_damping_grad_method_s0_8_s0_8():
    assert AmplitudeDamping.grad_method == 'F'

def test_generalized_amplitude_damping_init_basic_s0_9_s0_9():
    ch = GeneralizedAmplitudeDamping(0.1, 0.2, wires=0)
    assert ch.num_params == 2
    assert ch.num_wires == 1
    assert ch.data == (0.1, 0.2)

def test_generalized_amplitude_damping_compute_kraus_valid_s0_10_s0_10():
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.4)
    assert len(kraus) == 4
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_generalized_amplitude_damping_compute_kraus_boundary_s0_11_s0_11():
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 1.0)
    assert len(kraus) == 4
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_generalized_amplitude_damping_invalid_gamma_s0_12_s0_12():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.5, 0.5)

def test_generalized_amplitude_damping_invalid_p_s0_13_s0_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_generalized_amplitude_damping_grad_method_s0_14_s0_14():
    assert GeneralizedAmplitudeDamping.grad_method == 'F'

def test_phase_damping_init_basic_s0_15_s0_15():
    ch = PhaseDamping(0.1, wires=0)
    assert ch.num_params == 1
    assert ch.num_wires == 1
    assert ch.data == (0.1,)

def test_phase_damping_compute_kraus_valid_s0_16_s0_16():
    kraus = PhaseDamping.compute_kraus_matrices(0.5)
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_damping_compute_kraus_gamma_zero_s0_17_s0_17():
    kraus = PhaseDamping.compute_kraus_matrices(0.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_damping_compute_kraus_gamma_one_s0_18_s0_18():
    kraus = PhaseDamping.compute_kraus_matrices(1.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_damping_invalid_gamma_s0_19_s0_19():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_phase_damping_grad_method_s0_20_s0_20():
    assert PhaseDamping.grad_method == 'F'

def test_depolarizing_channel_init_basic_s0_21_s0_21():
    ch = DepolarizingChannel(0.1, wires=0)
    assert ch.num_params == 1
    assert ch.num_wires == 1
    assert ch.data == (0.1,)

def test_depolarizing_channel_compute_kraus_valid_s0_22_s0_22():
    kraus = DepolarizingChannel.compute_kraus_matrices(0.25)
    assert len(kraus) == 4
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_depolarizing_channel_compute_kraus_p_zero_s0_23_s0_23():
    kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_depolarizing_channel_compute_kraus_p_one_s0_24_s0_24():
    kraus = DepolarizingChannel.compute_kraus_matrices(1.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_depolarizing_channel_invalid_p_negative_s0_25_s0_25():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)

def test_depolarizing_channel_invalid_p_above_one_s0_26_s0_26():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_depolarizing_channel_grad_method_s0_27_s0_27():
    assert DepolarizingChannel.grad_method == 'A'

def test_bit_flip_init_basic_s0_28_s0_28():
    ch = BitFlip(0.1, wires=0)
    assert ch.num_params == 1
    assert ch.num_wires == 1
    assert ch.data == (0.1,)

def test_bit_flip_compute_kraus_valid_s0_29_s0_29():
    kraus = BitFlip.compute_kraus_matrices(0.3)
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_bit_flip_compute_kraus_p_zero_s0_30_s0_30():
    kraus = BitFlip.compute_kraus_matrices(0.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_bit_flip_compute_kraus_p_one_s0_31_s0_31():
    kraus = BitFlip.compute_kraus_matrices(1.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_bit_flip_invalid_p_s0_32_s0_32():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(2.0)

def test_bit_flip_grad_method_s0_33_s0_33():
    assert BitFlip.grad_method == 'A'

def test_reset_error_init_basic_s0_34_s0_34():
    ch = ResetError(0.1, 0.2, wires=0)
    assert ch.num_params == 2
    assert ch.num_wires == 1
    assert ch.data == (0.1, 0.2)

def test_reset_error_compute_kraus_valid_s0_35_s0_35():
    kraus = ResetError.compute_kraus_matrices(0.2, 0.3)
    assert len(kraus) == 5
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_reset_error_compute_kraus_zero_params_s0_36_s0_36():
    kraus = ResetError.compute_kraus_matrices(0.0, 0.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_reset_error_compute_kraus_sum_one_s0_37_s0_37():
    kraus = ResetError.compute_kraus_matrices(0.5, 0.5)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_reset_error_invalid_p0_s0_38_s0_38():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)

def test_reset_error_invalid_p1_s0_39_s0_39():
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, 1.5)

def test_reset_error_invalid_sum_s0_40_s0_40():
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.5)

def test_reset_error_grad_method_s0_41_s0_41():
    assert ResetError.grad_method == 'F'

def test_pauli_error_init_basic_s0_42_s0_42():
    ch = PauliError('X', 0.1, wires=0)
    assert ch.num_params == 1
    assert ch.data == (0.1,)
    assert ch.hyperparameters['operators'] == 'X'

def test_pauli_error_init_multi_wire_s0_43_s0_43():
    ch = PauliError('XY', 0.2, wires=[0, 1])
    assert ch.data == (0.2,)
    assert ch.hyperparameters['operators'] == 'XY'
    assert len(ch.wires) == 2

def test_pauli_error_compute_kraus_single_qubit_s0_44_s0_44():
    kraus = PauliError.compute_kraus_matrices(0.3, 'X')
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_pauli_error_compute_kraus_two_qubit_s0_45_s0_45():
    kraus = PauliError.compute_kraus_matrices(0.3, 'XY')
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(4), atol=1e-07)

def test_pauli_error_compute_kraus_p_zero_s0_46_s0_46():
    kraus = PauliError.compute_kraus_matrices(0.0, 'Z')
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_pauli_error_compute_kraus_p_one_s0_47_s0_47():
    kraus = PauliError.compute_kraus_matrices(1.0, 'Y')
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_pauli_error_invalid_operators_s0_48_s0_48():
    with pytest.raises(ValueError, match='need to be either of'):
        PauliError('A', 0.1, wires=0)

def test_pauli_error_invalid_p_s0_49_s0_49():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError('X', 1.5, wires=0)

def test_pauli_error_mismatched_wires_operators_s0_50_s0_50():
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError('XY', 0.1, wires=0)

def test_pauli_error_resource_params_s0_51_s0_51():
    ch = PauliError('XZ', 0.1, wires=[0, 1])
    assert ch.resource_params == {'operators': 'XZ'}

def test_pauli_error_unflatten_s0_52_s0_52():
    ch = PauliError._unflatten([0.5], ([0, 1], {'operators': 'XY'}))
    assert ch.data == (0.5,)
    assert ch.hyperparameters['operators'] == 'XY'
    assert len(ch.wires) == 2

def test_pauli_error_large_nq_warning_s0_53_s0_53():
    ops = 'X' * 21
    wires = list(range(21))
    with pytest.warns(UserWarning, match='Kronecker matrices'):
        PauliError(ops, 0.1, wires=wires)

def test_phase_flip_init_basic_s0_54_s0_54():
    ch = PhaseFlip(0.1, wires=0)
    assert ch.num_params == 1
    assert ch.num_wires == 1
    assert ch.data == (0.1,)

def test_phase_flip_compute_kraus_valid_s0_55_s0_55():
    kraus = PhaseFlip.compute_kraus_matrices(0.4)
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_flip_compute_kraus_p_zero_s0_56_s0_56():
    kraus = PhaseFlip.compute_kraus_matrices(0.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_flip_compute_kraus_p_one_s0_57_s0_57():
    kraus = PhaseFlip.compute_kraus_matrices(1.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_flip_invalid_p_s0_58_s0_58():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.5)

def test_phase_flip_grad_method_s0_59_s0_59():
    assert PhaseFlip.grad_method == 'A'

def test_qubit_channel_init_basic_s0_60_s0_60():
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    ch = QubitChannel([K0, K1], wires=0)
    assert len(ch.wires) == 1
    assert len(ch.data) == 2

def test_qubit_channel_init_identity_s0_61_s0_61():
    K = np.eye(2, dtype=complex)
    ch = QubitChannel([K], wires=0)
    assert len(ch.data) == 1

def test_qubit_channel_compute_kraus_matrices_s0_62_s0_62():
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    kraus = QubitChannel.compute_kraus_matrices(K0, K1)
    assert len(kraus) == 2
    np.testing.assert_array_equal(kraus[0], K0)
    np.testing.assert_array_equal(kraus[1], K1)

def test_qubit_channel_non_square_matrix_raises_s0_63_s0_63():
    K = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([K], wires=0)

def test_qubit_channel_mismatched_shapes_raises_s0_64_s0_64():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([K0, K1], wires=[0, 1])

def test_qubit_channel_non_trace_preserving_raises_s0_65_s0_65():
    K0 = np.array([[0.5, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 0], [0, 0.5]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0, K1], wires=0)

def test_qubit_channel_grad_method_s0_66_s0_66():
    assert QubitChannel.grad_method is None

def test_thermal_relaxation_error_init_basic_s0_67_s0_67():
    ch = ThermalRelaxationError(0.01, 30000.0, 40000.0, 100000.0, wires=0)
    assert ch.num_params == 4
    assert ch.num_wires == 1
    assert ch.data == (0.01, 30000.0, 40000.0, 100000.0)

def test_thermal_relaxation_error_compute_kraus_small_t2_s0_68_s0_68():
    kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 20000.0, 100000.0)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-05)

def test_thermal_relaxation_error_invalid_pe_s0_69_s0_69():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 30000.0, 20000.0, 100000.0)

def test_thermal_relaxation_error_invalid_tg_negative_s0_70_s0_70():
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 20000.0, -100)

def test_thermal_relaxation_error_invalid_t1_zero_s0_71_s0_71():
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 0, 20000.0, 100000.0)

def test_thermal_relaxation_error_invalid_t2_zero_s0_72_s0_72():
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 0, 100000.0)

def test_thermal_relaxation_error_invalid_t2_greater_than_2t1_s0_73_s0_73():
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 70000.0, 100000.0)

def test_thermal_relaxation_error_grad_method_s0_74_s0_74():
    assert ThermalRelaxationError.grad_method == 'F'

def test_all_exports_s0_75_s0_75():
    from pennylane.ops import channel as ch_module
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert set(ch_module.__all__) == expected

def test_all_channels_are_subclasses_s0_76_s0_76():
    from pennylane.operation import Channel
    from pennylane.ops import channel as ch_module
    for name in ch_module.__all__:
        cls = getattr(ch_module, name)
        assert issubclass(cls, Channel), f'{name} is not a subclass of Channel'
import pytest
import numpy as np
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, ResetError, PauliError, PhaseFlip, QubitChannel, ThermalRelaxationError
from pennylane.wires import Wires

def test_amplitude_damping_gamma_zero_s1_1_s0_77():
    kraus = AmplitudeDamping.compute_kraus_matrices(0.0)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)

def test_amplitude_damping_gamma_one_s1_2_s0_78():
    kraus = AmplitudeDamping.compute_kraus_matrices(1.0)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[1], np.array([[0, 1], [0, 0]]), atol=1e-07)

def test_amplitude_damping_invalid_gamma_negative_s1_3_s0_79():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_amplitude_damping_invalid_gamma_above_one_s1_4_s0_80():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_amplitude_damping_init_and_wires_s1_5_s0_81():
    op = AmplitudeDamping(0.3, wires=2)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.wires == Wires([2])

def test_amplitude_damping_kraus_completeness_s1_6_s0_82():
    kraus = AmplitudeDamping.compute_kraus_matrices(0.4)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_generalized_amplitude_damping_boundary_values_s1_7_s0_83():
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 1.0)
    assert len(kraus) == 4

def test_generalized_amplitude_damping_invalid_gamma_s1_8_s0_84():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.5, 0.5)

def test_generalized_amplitude_damping_invalid_p_s1_9_s0_85():
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 2.0)

def test_generalized_amplitude_damping_kraus_completeness_s1_10_s0_86():
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.7)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_phase_damping_gamma_zero_s1_11_s0_87():
    kraus = PhaseDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.zeros((2, 2)), atol=1e-07)

def test_phase_damping_gamma_one_s1_12_s0_88():
    kraus = PhaseDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(kraus[0], np.diag([1, 0]), atol=1e-07)

def test_phase_damping_invalid_gamma_s1_13_s0_89():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.01)

def test_phase_damping_kraus_completeness_s1_14_s0_90():
    kraus = PhaseDamping.compute_kraus_matrices(0.6)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_depolarizing_p_zero_s1_15_s0_91():
    kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
    assert len(kraus) == 4
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)

def test_depolarizing_p_one_s1_16_s0_92():
    kraus = DepolarizingChannel.compute_kraus_matrices(1.0)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_depolarizing_invalid_p_negative_s1_17_s0_93():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.01)

def test_depolarizing_invalid_p_above_one_s1_18_s0_94():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_depolarizing_grad_method_s1_19_s0_95():
    assert DepolarizingChannel.grad_method == 'A'
    assert DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

def test_bit_flip_p_zero_s1_20_s0_96():
    kraus = BitFlip.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.zeros((2, 2)), atol=1e-07)

def test_bit_flip_p_one_s1_21_s0_97():
    kraus = BitFlip.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(kraus[0], np.zeros((2, 2)), atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.array([[0, 1], [1, 0]]), atol=1e-07)

def test_bit_flip_invalid_p_s1_22_s0_98():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(2.0)

def test_bit_flip_kraus_completeness_s1_23_s0_99():
    kraus = BitFlip.compute_kraus_matrices(0.25)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_reset_error_p0_p1_zero_s1_24_s0_100():
    kraus = ResetError.compute_kraus_matrices(0.0, 0.0)
    assert len(kraus) == 5
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)

def test_reset_error_invalid_p0_s1_25_s0_101():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)

def test_reset_error_invalid_p1_s1_26_s0_102():
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, 1.5)

def test_reset_error_sum_exceeds_one_s1_27_s0_103():
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_reset_error_boundary_sum_equals_one_s1_28_s0_104():
    kraus = ResetError.compute_kraus_matrices(0.5, 0.5)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_reset_error_kraus_completeness_s1_29_s0_105():
    kraus = ResetError.compute_kraus_matrices(0.3, 0.4)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_pauli_error_invalid_operator_s1_30_s0_106():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError({'A'}, 0.1, wires=0)

def test_pauli_error_invalid_p_s1_31_s0_107():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError({'X'}, 1.5, wires=0)

def test_pauli_error_mismatched_wires_s1_32_s0_108():
    with pytest.raises(ValueError, match='The number of operators must match'):
        PauliError({'X', 'Y'}, 0.1, wires=[0, 1, 2])

def test_pauli_error_single_qubit_s1_33_s0_109():
    op = PauliError({'X'}, 0.1, wires=0)
    assert op.num_params == 1
    assert op.hyperparameters['operators'] == {'X'}

def test_pauli_error_kraus_completeness_s1_34_s0_110():
    kraus = PauliError.compute_kraus_matrices(0.2, 'X')
    assert len(kraus) == 2
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_pauli_error_two_qubit_kraus_s1_35_s0_111():
    kraus = PauliError.compute_kraus_matrices(0.1, 'XY')
    assert len(kraus) == 2
    assert kraus[0].shape == (4, 4)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(4), atol=1e-07)

def test_pauli_error_with_y_operator_s1_36_s0_112():
    kraus = PauliError.compute_kraus_matrices(0.3, 'Y')
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_pauli_error_resource_params_s1_37_s0_113():
    op = PauliError({'X', 'Z'}, 0.1, wires=[0, 1])
    assert op.resource_params == {'operators': {'X', 'Z'}}

def test_pauli_error_p_zero_s1_38_s0_114():
    kraus = PauliError.compute_kraus_matrices(0.0, 'Z')
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)

def test_phase_flip_p_zero_s1_39_s0_115():
    kraus = PhaseFlip.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.zeros((2, 2)), atol=1e-07)

def test_phase_flip_p_one_s1_40_s0_116():
    kraus = PhaseFlip.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(kraus[0], np.zeros((2, 2)), atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.diag([1, -1]), atol=1e-07)

def test_phase_flip_invalid_p_s1_41_s0_117():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.5)

def test_phase_flip_kraus_completeness_s1_42_s0_118():
    kraus = PhaseFlip.compute_kraus_matrices(0.7)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_qubit_channel_valid_s1_43_s0_119():
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 1], [0, 0]], dtype=complex)
    op = QubitChannel([K0, K1], wires=0)
    assert op.wires == Wires([0])

def test_qubit_channel_non_square_matrix_s1_44_s0_120():
    K0 = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([K0], wires=0)

def test_qubit_channel_mismatched_shapes_s1_45_s0_121():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([K0, K1], wires=[0, 1])

def test_qubit_channel_3d_matrix_s1_46_s0_122():
    K0 = np.ones((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel([K0], wires=0)

def test_qubit_channel_not_trace_preserving_s1_47_s0_123():
    K0 = np.array([[2, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 0], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='Only trace preserving channels'):
        QubitChannel([K0, K1], wires=0)

def test_qubit_channel_grad_method_none_s1_48_s0_124():
    assert QubitChannel.grad_method is None

def test_qubit_channel_compute_kraus_returns_input_s1_49_s0_125():
    K0 = np.eye(2, dtype=complex)
    result = QubitChannel.compute_kraus_matrices(K0)
    assert result == [K0]

def test_thermal_relaxation_invalid_pe_s1_50_s0_126():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 30000.0, 40000.0, 100)

def test_thermal_relaxation_invalid_tg_s1_51_s0_127():
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 40000.0, -10)

def test_thermal_relaxation_invalid_t1_s1_52_s0_128():
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 0, 40000.0, 100)

def test_thermal_relaxation_invalid_t2_s1_53_s0_129():
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 0, 100)

def test_thermal_relaxation_t2_exceeds_2t1_s1_54_s0_130():
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 80000.0, 100)

def test_thermal_relaxation_valid_small_t2_s1_55_s0_131():
    kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 50000.0, 40000.0, 100)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-05)

def test_thermal_relaxation_valid_large_t2_s1_56_s0_132():
    kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 55000.0, 100)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-05)

def test_thermal_relaxation_t2_equals_t1_s1_57_s0_133():
    kraus = ThermalRelaxationError.compute_kraus_matrices(0.05, 30000.0, 30000.0, 200)
    assert len(kraus) == 6

def test_thermal_relaxation_pe_zero_s1_58_s0_134():
    kraus = ThermalRelaxationError.compute_kraus_matrices(0.0, 30000.0, 40000.0, 100)
    assert len(kraus) == 6

def test_thermal_relaxation_pe_one_s1_59_s0_135():
    kraus = ThermalRelaxationError.compute_kraus_matrices(1.0, 30000.0, 40000.0, 100)
    assert len(kraus) == 6

def test_thermal_relaxation_init_s1_60_s0_136():
    op = ThermalRelaxationError(0.01, 30000.0, 40000.0, 100, wires=3)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.wires == Wires([3])

# === Segment 1 ===
import pytest
import pennylane as qml

def test_pauli_error_p_zero_s1_1():
    """p=0.0 should be valid (interval [0,1] is inclusive)."""
    op = qml.ops.channel.PauliError(['X'], 0.0, wires=0)
    assert op.hyperparameters['operators'] == ['X']

def test_pauli_error_p_one_s1_2():
    """p=1.0 should be valid (interval [0,1] is inclusive)."""
    op = qml.ops.channel.PauliError(['X'], 1.0, wires=0)
    assert op.hyperparameters['operators'] == ['X']
