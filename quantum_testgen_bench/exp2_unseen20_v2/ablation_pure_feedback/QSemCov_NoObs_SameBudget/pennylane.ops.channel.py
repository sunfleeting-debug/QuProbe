# === Segment 0 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _kraus_completeness(kraus):
    """Sum_i K_i^dagger K_i should equal identity for a trace-preserving channel."""
    dim = kraus[0].shape[0]
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus:
        total += np.conj(K.T) @ K
    return total

def test_amplitude_damping_kraus_values_s0_1():
    gamma = 0.3
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert np.allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), atol=1e-06)
    assert np.allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), atol=1e-06)

def test_amplitude_damping_trace_preserving_s0_2():
    for gamma in [0.0, 0.25, 0.5, 1.0]:
        kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
        assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_amplitude_damping_invalid_gamma_s0_3():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_amplitude_damping_instantiation_s0_4():
    op = AmplitudeDamping(0.2, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.parameters == [0.2]

def test_generalized_amplitude_damping_kraus_values_s0_5():
    gamma, p = (0.4, 0.6)
    K0, K1, K2, K3 = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert np.allclose(K0, np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)]), atol=1e-06)
    assert np.allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), atol=1e-06)
    assert np.allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0]), atol=1e-06)
    assert np.allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), atol=1e-06)

def test_generalized_amplitude_damping_trace_preserving_s0_6():
    for gamma in [0.0, 0.3, 0.7, 1.0]:
        for p in [0.0, 0.5, 1.0]:
            kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
            assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_generalized_amplitude_damping_invalid_params_s0_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_generalized_amplitude_damping_instantiation_s0_8():
    op = GeneralizedAmplitudeDamping(0.1, 0.2, wires=1)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.parameters == [0.1, 0.2]

def test_phase_damping_kraus_values_s0_9():
    gamma = 0.35
    K0, K1 = PhaseDamping.compute_kraus_matrices(gamma)
    assert np.allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), atol=1e-06)
    assert np.allclose(K1, np.diag([0.0, np.sqrt(gamma)]), atol=1e-06)

def test_phase_damping_trace_preserving_s0_10():
    for gamma in [0.0, 0.5, 1.0]:
        kraus = PhaseDamping.compute_kraus_matrices(gamma)
        assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_phase_damping_invalid_gamma_s0_11():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_phase_damping_instantiation_s0_12():
    op = PhaseDamping(0.3, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1

def test_depolarizing_kraus_values_s0_13():
    p = 0.3
    K0, K1, K2, K3 = DepolarizingChannel.compute_kraus_matrices(p)
    assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-06)
    assert np.allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), atol=1e-06)
    assert np.allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), atol=1e-06)
    assert np.allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]), atol=1e-06)

def test_depolarizing_trace_preserving_s0_14():
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_depolarizing_invalid_p_s0_15():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_depolarizing_instantiation_s0_16():
    op = DepolarizingChannel(0.1, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'

def test_bit_flip_kraus_values_s0_17():
    p = 0.2
    K0, K1 = BitFlip.compute_kraus_matrices(p)
    assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-06)
    assert np.allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), atol=1e-06)

def test_bit_flip_trace_preserving_s0_18():
    for p in [0.0, 0.4, 1.0]:
        kraus = BitFlip.compute_kraus_matrices(p)
        assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_bit_flip_invalid_p_s0_19():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.5)

def test_bit_flip_instantiation_s0_20():
    op = BitFlip(0.5, wires=2)
    assert op.num_params == 1
    assert op.num_wires == 1

def test_phase_flip_kraus_values_s0_21():
    p = 0.4
    K0, K1 = PhaseFlip.compute_kraus_matrices(p)
    assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-06)
    assert np.allclose(K1, np.sqrt(p) * np.diag([1, -1]), atol=1e-06)

def test_phase_flip_trace_preserving_s0_22():
    for p in [0.0, 0.6, 1.0]:
        kraus = PhaseFlip.compute_kraus_matrices(p)
        assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_phase_flip_invalid_p_s0_23():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)

def test_phase_flip_instantiation_s0_24():
    op = PhaseFlip(0.3, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1

def test_reset_error_kraus_values_s0_25():
    p0, p1 = (0.1, 0.2)
    K0, K1, K2, K3, K4 = ResetError.compute_kraus_matrices(p0, p1)
    assert np.allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), atol=1e-06)
    assert np.allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), atol=1e-06)
    assert np.allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), atol=1e-06)
    assert np.allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), atol=1e-06)
    assert np.allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), atol=1e-06)

def test_reset_error_trace_preserving_s0_26():
    for p0, p1 in [(0.0, 0.0), (0.3, 0.3), (0.5, 0.5), (0.0, 1.0)]:
        kraus = ResetError.compute_kraus_matrices(p0, p1)
        assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_reset_error_invalid_params_s0_27():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.0)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_reset_error_instantiation_s0_28():
    op = ResetError(0.1, 0.2, wires=0)
    assert op.num_params == 2
    assert op.num_wires == 1

def test_pauli_error_single_qubit_kraus_s0_29():
    p = 0.3
    K0, K1 = PauliError.compute_kraus_matrices(p, ['X'])
    assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-06)
    assert np.allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), atol=1e-06)

def test_pauli_error_two_qubit_kraus_s0_30():
    p = 0.25
    K0, K1 = PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    expected = np.kron(np.array([[0, 1], [1, 0]]), np.diag([1, -1]))
    assert np.allclose(K0, np.sqrt(1 - p) * np.eye(4), atol=1e-06)
    assert np.allclose(K1, np.sqrt(p) * expected, atol=1e-06)

def test_pauli_error_trace_preserving_s0_31():
    for ops in [['I'], ['X'], ['Y'], ['Z'], ['X', 'Y'], ['I', 'Z']]:
        kraus = PauliError.compute_kraus_matrices(0.4, ops)
        dim = 2 ** len(ops)
        assert np.allclose(_kraus_completeness(kraus), np.eye(dim), atol=1e-06)

def test_pauli_error_invalid_operators_s0_32():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError(['A'], 0.1, wires=0)

def test_pauli_error_invalid_p_s0_33():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=0)

def test_pauli_error_wire_mismatch_s0_34():
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        PauliError(['X', 'Y'], 0.1, wires=0)

def test_pauli_error_instantiation_and_resource_params_s0_35():
    op = PauliError(['X', 'Z'], 0.2, wires=[0, 1])
    assert op.num_params == 1
    assert op.resource_params == {'operators': ['X', 'Z']}
    assert op.hyperparameters['operators'] == ['X', 'Z']

def test_pauli_error_unflatten_s0_36():
    op = PauliError(['X', 'Y'], 0.3, wires=[0, 1])
    data, metadata = op._flatten()
    reconstructed = PauliError._unflatten(data, metadata)
    assert reconstructed.hyperparameters['operators'] == ['X', 'Y']
    assert reconstructed.wires == op.wires

def test_qubit_channel_kraus_identity_s0_37():
    K_list = [np.eye(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    K_list = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    op = QubitChannel(K_list, wires=0)
    kraus = op.compute_kraus_matrices(*K_list)
    assert len(kraus) == 2
    assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_qubit_channel_non_trace_preserving_raises_s0_38():
    K_list = [np.eye(2), np.eye(2)]
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_shape_mismatch_raises_s0_39():
    K_list = [np.eye(2), np.eye(4)]
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_non_square_raises_s0_40():
    K_list = [np.zeros((2, 3))]
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_flatten_s0_41():
    K_list = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    op = QubitChannel(K_list, wires=0)
    data, metadata = op._flatten()
    assert len(data) == 1
    assert metadata[0] == op.wires

def test_thermal_relaxation_small_t2_trace_preserving_s0_42():
    pe, t1, t2, tg = (0.2, 10.0, 5.0, 1.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_thermal_relaxation_large_t2_trace_preserving_s0_43():
    pe, t1, t2, tg = (0.3, 5.0, 8.0, 1.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    assert np.allclose(_kraus_completeness(kraus), np.eye(2), atol=1e-06)

def test_thermal_relaxation_invalid_params_s0_44():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time parameter'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter: T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 3.0, 1.0)

def test_thermal_relaxation_instantiation_s0_45():
    op = ThermalRelaxationError(0.1, 10.0, 5.0, 1.0, wires=0)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.parameters == [0.1, 10.0, 5.0, 1.0]

def test_qubit_channels_set_contents_s0_46():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

# === Segment 1 ===
import warnings
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _kraus_completeness_s1(kraus):
    dim = kraus[0].shape[0]
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus:
        total += np.conj(K.T) @ K
    return total

def test_depolarizing_kraus_exact_values_and_completeness_s1_1():
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    s = np.sqrt(p / 3)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(K1, s * np.array([[0, 1], [1, 0]]), atol=1e-08)
    np.testing.assert_allclose(K2, s * np.array([[0, -1j], [1j, 0]]), atol=1e-08)
    np.testing.assert_allclose(K3, s * np.array([[1, 0], [0, -1]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

@pytest.mark.parametrize('p', [0.0, 0.25, 1.0])
def test_depolarizing_kraus_completeness_various_p_s1_2(p):
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_depolarizing_invalid_p_raises_s1_3():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)

def test_depolarizing_channel_construction_and_kraus_s1_4():
    op = DepolarizingChannel(0.3, wires=0)
    kraus = op.kraus_matrices()
    assert len(kraus) == 4
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_pauli_error_warns_for_many_qubits_s1_5():
    operators = 'I' * 21
    wires = list(range(21))
    with pytest.warns(UserWarning, match='Kronecker matrices will have dimensions'):
        op = PauliError(operators, 0.1, wires=wires)
    assert op.hyperparameters['operators'] == operators
    assert len(op.wires) == 21

def test_pauli_error_no_warning_for_small_qubit_count_s1_6():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        op = PauliError('IX', 0.2, wires=[0, 1])
    assert op.hyperparameters['operators'] == 'IX'

def test_pauli_error_invalid_operator_raises_s1_7():
    with pytest.raises(ValueError, match='specified operators need to be either'):
        PauliError('A', 0.1, wires=0)

def test_pauli_error_invalid_probability_raises_s1_8():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError('X', 1.5, wires=0)

def test_pauli_error_wire_mismatch_raises_s1_9():
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError('XY', 0.1, wires=0)

def test_pauli_error_kraus_single_x_s1_10():
    p = 0.5
    kraus = PauliError.compute_kraus_matrices(p, 'X')
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.sqrt(p) * np.array([[0, 1], [1, 0]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_pauli_error_kraus_with_y_complex_s1_11():
    p = 0.3
    kraus = PauliError.compute_kraus_matrices(p, 'Y')
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.sqrt(p) * np.array([[0, -1j], [1j, 0]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_pauli_error_kraus_multi_qubit_identity_and_z_s1_12():
    p = 0.4
    kraus = PauliError.compute_kraus_matrices(p, 'IZ')
    assert len(kraus) == 2
    dim = 4
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(dim), atol=1e-08)
    expected = np.sqrt(p) * np.kron(np.eye(2), np.array([[1, 0], [0, -1]]))
    np.testing.assert_allclose(kraus[1], expected, atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(dim), atol=1e-08)

def test_pauli_error_kraus_identity_only_s1_13():
    p = 0.7
    kraus = PauliError.compute_kraus_matrices(p, 'I')
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.sqrt(p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_pauli_error_channel_kraus_matches_static_s1_14():
    op = PauliError('XZ', 0.25, wires=[0, 1])
    kraus = op.kraus_matrices()
    expected = PauliError.compute_kraus_matrices(0.25, 'XZ')
    assert len(kraus) == len(expected)
    for k, e in zip(kraus, expected):
        np.testing.assert_allclose(k, e, atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(4), atol=1e-08)

def test_amplitude_damping_kraus_values_and_completeness_s1_15():
    gamma = 0.3
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.array([[1, 0], [0, np.sqrt(1 - gamma)]]), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.array([[0, np.sqrt(gamma)], [0, 0]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_amplitude_damping_invalid_gamma_raises_s1_16():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.2)

def test_amplitude_damping_channel_construction_s1_17():
    op = AmplitudeDamping(0.2, wires=0)
    kraus = op.kraus_matrices()
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_generalized_amplitude_damping_kraus_completeness_s1_18():
    gamma, p = (0.4, 0.3)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_generalized_amplitude_damping_invalid_params_raise_s1_19():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_phase_damping_kraus_values_and_completeness_s1_20():
    gamma = 0.6
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.array([[1, 0], [0, np.sqrt(1 - gamma)]]), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.array([[0, 0], [0, np.sqrt(gamma)]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_phase_damping_invalid_gamma_raises_s1_21():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_bit_flip_kraus_values_and_completeness_s1_22():
    p = 0.25
    kraus = BitFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.sqrt(p) * np.array([[0, 1], [1, 0]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_bit_flip_invalid_p_raises_s1_23():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.2)

def test_phase_flip_kraus_values_and_completeness_s1_24():
    p = 0.4
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(2), atol=1e-08)
    np.testing.assert_allclose(kraus[1], np.sqrt(p) * np.array([[1, 0], [0, -1]]), atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_phase_flip_invalid_p_raises_s1_25():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.5)

def test_reset_error_invalid_params_raise_s1_26():
    with pytest.raises(ValueError, match='must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)
    with pytest.raises(ValueError, match='must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)

def test_qubit_channel_kraus_returns_input_s1_27():
    K_list = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus = QubitChannel.compute_kraus_matrices(*K_list)
    assert len(kraus) == 2
    for k, e in zip(kraus, K_list):
        np.testing.assert_allclose(k, e, atol=1e-08)
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

def test_qubit_channel_construction_and_kraus_s1_28():
    K_list = [np.sqrt(0.7) * np.eye(2, dtype=complex), np.sqrt(0.3) * np.array([[0, 1], [1, 0]], dtype=complex)]
    op = QubitChannel(K_list, wires=0)
    kraus = op.kraus_matrices()
    assert len(kraus) == 2
    np.testing.assert_allclose(_kraus_completeness_s1(kraus), np.eye(2), atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _kraus_completeness_s2(ks):
    """sum K^dag K == I"""
    d = ks[0].shape[0]
    acc = np.zeros((d, d), dtype=complex)
    for K in ks:
        acc += K.conj().T @ K
    return acc

def _apply_channel(ks, rho):
    out = np.zeros_like(rho, dtype=complex)
    for K in ks:
        out += K @ rho @ K.conj().T
    return out

def test_qsc_noobs_r1_amplitude_damping_exact_kraus_s2_1():
    gamma = 0.37
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    K0_ref = np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    np.testing.assert_allclose(ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    out = _apply_channel(ks, rho)
    ref = K0_ref @ rho @ K0_ref.conj().T + K1_ref @ rho @ K1_ref.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_amplitude_damping_exact_kraus_s2_2():
    gamma, p = (0.31, 0.27)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    K0 = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    np.testing.assert_allclose(ks[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[2], K2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[3], K3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_exact_kraus_and_action_s2_3():
    p = 0.29
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    s = np.sqrt(p / 3)
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = s * np.array([[0, 1], [1, 0]], dtype=complex)
    K2 = s * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3 = s * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(ks[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[2], K2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[3], K3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    out = _apply_channel(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bitflip_exact_kraus_s2_4():
    p = 0.61
    ks = BitFlip.compute_kraus_matrices(p)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseflip_exact_kraus_s2_5():
    p = 0.23
    ks = PhaseFlip.compute_kraus_matrices(p)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_exact_kraus_s2_6():
    p0, p1 = (0.21, 0.33)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[2], np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[3], np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[4], np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_single_qubit_all_keys_s2_7():
    p = 0.19
    expected = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for op, mat in expected.items():
        ks = PauliError.compute_kraus_matrices(p, op)
        assert len(ks) == 2
        np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ks[1], np.sqrt(p) * mat, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_two_qubit_odd_y_string_s2_8():
    p = 0.17
    ks = PauliError.compute_kraus_matrices(p, 'IY')
    assert len(ks) == 2
    I = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref = np.kron(I, Y)
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
    assert abs(ks[1][0, 1].imag) > 0.001
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_three_qubit_xyx_s2_9():
    p = 0.13
    ks = PauliError.compute_kraus_matrices(p, 'XYX')
    assert len(ks) == 2
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref = np.kron(np.kron(X, Y), X)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_invalid_operator_raises_s2_10():
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        PauliError('A', 0.1, wires=[0])

def test_qsc_noobs_r1_pauli_error_wire_mismatch_raises_s2_11():
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError('XY', 0.1, wires=[0])

def test_qsc_noobs_r1_pauli_error_p_out_of_range_raises_s2_12():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError('X', 1.5, wires=[0])

def test_qsc_noobs_r1_qubit_channel_complex_kraus_action_s2_13():
    gamma = 0.4
    K0 = np.diag([1.0, np.sqrt(1 - gamma)]).astype(complex)
    K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    ch = QubitChannel([K0, K1], wires=0)
    ks = ch.compute_kraus_matrices(K0, K1)
    np.testing.assert_allclose(ks[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_non_trace_preserving_raises_s2_14():
    K0 = np.array([[1.0, 0.0], [0.0, 0.5]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0], wires=0)

def test_qsc_noobs_r1_qubit_channel_shape_mismatch_raises_s2_15():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([K0, K1], wires=0)

def test_qsc_noobs_r1_qubit_channel_non_square_raises_s2_16():
    K0 = np.zeros((2, 3), dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([K0], wires=0)

def test_qsc_noobs_r1_qubit_channel_flatten_roundtrip_s2_17():
    gamma = 0.3
    K0 = np.diag([1.0, np.sqrt(1 - gamma)]).astype(complex)
    K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    ch = QubitChannel([K0, K1], wires=0)
    data, metadata = ch._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    np.testing.assert_allclose(data[0][0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(data[0][1], K1, rtol=1e-06, atol=1e-07)
    assert metadata[0] == ch.wires

def test_qsc_noobs_r1_thermal_relaxation_small_t2_branch_s2_18():
    pe, t1, t2, tg = (0.2, 5.0, 3.0, 1.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    np.testing.assert_allclose(_kraus_completeness_s2(ks), np.eye(2), rtol=1e-06, atol=1e-07)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    K0 = np.sqrt(pid) * np.eye(2)
    K1 = np.sqrt(pz) * np.array([[1, 0], [0, -1]], dtype=complex)
    K2 = np.sqrt(pr0) * np.array([[1, 0], [0, 0]], dtype=complex)
    K3 = np.sqrt(pr0) * np.array([[0, 1], [0, 0]], dtype=complex)
    K4 = np.sqrt(pr1) * np.array([[0, 0], [1, 0]], dtype=complex)
    K5 = np.sqrt(pr1) * np.array([[0, 0], [0, 1]], dtype=complex)
    for got, ref in zip(ks, [K0, K1, K2, K3, K4, K5]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_invalid_params_s2_19():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 5.0, 3.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.2, 5.0, 3.0, -1.0)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.2, 0.0, 3.0, 1.0)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.2, 5.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.2, 1.0, 3.0, 1.0)

def test_qsc_noobs_r1_amplitude_damping_invalid_gamma_s2_20():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_noobs_r1_generalized_amplitude_damping_invalid_s2_21():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_noobs_r1_phase_damping_invalid_gamma_s2_22():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_noobs_r1_depolarizing_invalid_p_s2_23():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.5)

def test_qsc_noobs_r1_bitflip_invalid_p_s2_24():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.2)

def test_qsc_noobs_r1_phaseflip_invalid_p_s2_25():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.2)

def test_qsc_noobs_r1_reset_error_invalid_params_s2_26():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_noobs_r1_boundary_gamma_zero_amplitude_damping_s2_27():
    ks = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(ks[0], np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_boundary_gamma_one_amplitude_damping_s2_28():
    ks = AmplitudeDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(ks[0], np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.array([[0, 1], [0, 0]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_boundary_p_zero_depolarizing_s2_29():
    ks = DepolarizingChannel.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(ks[0], np.eye(2), rtol=1e-06, atol=1e-07)
    for K in ks[1:]:
        np.testing.assert_allclose(K, np.zeros((2, 2)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_boundary_p_one_bitflip_s2_30():
    ks = BitFlip.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(ks[0], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_channel_action_complex_rho_consistency_s2_31():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-06, atol=1e-07)
    assert abs(rho[0, 1].imag) > 0.001
    for channel_cls, params in [(AmplitudeDamping, (0.37,)), (PhaseDamping, (0.43,)), (DepolarizingChannel, (0.29,)), (BitFlip, (0.61,)), (PhaseFlip, (0.23,))]:
        ks = channel_cls.compute_kraus_matrices(*params)
        out = _apply_channel(ks, rho)
        np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)
        evals = np.linalg.eigvalsh(out)
        assert np.all(evals > -1e-08)

def test_qsc_noobs_r1_qubit_channels_set_contents_s2_32():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

def test_qsc_noobs_r1_pauli_error_resource_params_s2_33():
    pe = PauliError('XY', 0.2, wires=[0, 1])
    assert pe.resource_params == {'operators': 'XY'}
    assert pe.hyperparameters['operators'] == 'XY'

def test_qsc_noobs_r1_pauli_error_unflatten_roundtrip_s2_34():
    pe = PauliError('XZ', 0.3, wires=[0, 1])
    data, metadata = pe._flatten()
    restored = PauliError._unflatten(data, metadata)
    assert restored.hyperparameters['operators'] == 'XZ'
    assert restored.wires == pe.wires
    np.testing.assert_allclose(restored.data[0], pe.data[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_unitary_kraus_s2_35():
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=0)
    ks = ch.compute_kraus_matrices(U)
    np.testing.assert_allclose(ks[0], U, rtol=1e-06, atol=1e-07)
    rho = np.array([[0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]], dtype=complex)
    out = _apply_channel(ks, rho)
    ref = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_amplitude_damping_action_s2_36():
    gamma, p = (0.31, 0.27)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    rho = np.array([[0.7, 0.1 + 0.2j], [0.1 - 0.2j, 0.3]], dtype=complex)
    out = _apply_channel(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)
    K0 = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    ref = sum((K @ rho @ K.conj().T for K in [K0, K1, K2, K3]))
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_action_s2_37():
    p0, p1 = (0.21, 0.33)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    out = _apply_channel(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)
    K0 = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1 = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=complex)
    K3 = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=complex)
    K4 = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=complex)
    ref = sum((K @ rho @ K.conj().T for K in [K0, K1, K2, K3, K4]))
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_action_two_qubit_s2_38():
    p = 0.17
    ks = PauliError.compute_kraus_matrices(p, 'IY')
    rng = np.random.default_rng(3)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    out = _apply_channel(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)
    I = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(I, Y)
    ref = (1 - p) * rho + p * (P @ rho @ P.conj().T)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_action_small_t2_s2_39():
    pe, t1, t2, tg = (0.2, 5.0, 3.0, 1.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    out = _apply_channel(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _kraus_completeness_s3(ks):
    """sum K^dag K == I"""
    d = ks[0].shape[0]
    acc = np.zeros((d, d), dtype=complex)
    for K in ks:
        acc += K.conj().T @ K
    return acc

def _apply_channel_s3(ks, rho):
    out = np.zeros_like(rho, dtype=complex)
    for K in ks:
        out += K @ rho @ K.conj().T
    return out

def test_qsc_noobs_r1_phase_damping_exact_kraus_s3_1():
    gamma = 0.43
    ks = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    K0 = np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.diag([0.0, np.sqrt(gamma)])
    np.testing.assert_allclose(ks[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s3(ks), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = np.array([[0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]], dtype=complex)
    out = _apply_channel_s3(ks, rho)
    decay = np.sqrt(1 - gamma)
    np.testing.assert_allclose(out[0, 1], decay * rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 0], decay * rho[1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.diag(out), np.diag(rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_large_t2_branch_s3_2():
    pe, t1, t2, tg = (0.3, 2.0, 3.0, 0.7)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    np.testing.assert_allclose(_kraus_completeness_s3(ks), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[4], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[5], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    e0 = p_reset * pe
    e1 = -p_reset * pe + p_reset
    np.testing.assert_allclose(ks[0], np.sqrt(e0) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(e1) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_action_large_t2_s3_3():
    pe, t1, t2, tg = (0.3, 2.0, 3.0, 0.7)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    out = _apply_channel_s3(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def test_qsc_noobs_r2_depolarizing_action_on_plus_state_s4_1():
    """Depolarizing channel action on |+> matches analytic formula."""
    p = 0.23
    Ks = DepolarizingChannel.compute_kraus_matrices(p)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    out = sum((K @ rho @ K.conj().T for K in Ks))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_error_y_branch_via_monkeypatch_s4_2():
    """Force the non-numpy interface branch (line 651) with 'Y' in operators."""
    import pennylane.ops.channel as ch
    p = 0.2
    operators = ['Y']
    orig_get_interface = ch.np.get_interface
    orig_cast_like = ch.np.cast_like

    def fake_get_interface(*args, **kwargs):
        return 'autograd'

    def fake_cast_like(x, y):
        return np.asarray(x, dtype=complex)
    try:
        ch.np.get_interface = fake_get_interface
        ch.np.cast_like = fake_cast_like
        Ks = PauliError.compute_kraus_matrices(p, operators)
    finally:
        ch.np.get_interface = orig_get_interface
        ch.np.cast_like = orig_cast_like
    assert len(Ks) == 2
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(Ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qubit_channel_valid_and_action_s4_3():
    """QubitChannel with valid Kraus ops: exact channel action on |+i>."""
    gamma = 0.3
    K0 = np.diag([1.0, np.sqrt(1 - gamma)]).astype(complex)
    K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    ch = QubitChannel([K0, K1], wires=0)
    assert len(ch.data) == 2
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    out = sum((K @ rho @ K.conj().T for K in [K0, K1]))
    ref = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qubit_channel_shape_mismatch_errors_s4_4():
    """QubitChannel raises on non-square and mismatched-shape Kraus lists."""
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)

def test_qsc_noobs_r2_qubit_channel_not_trace_preserving_s4_5():
    """QubitChannel raises when Kraus sum != I."""
    K0 = np.eye(2) * 0.5
    with pytest.raises(ValueError, match='Only trace preserving channels'):
        QubitChannel([K0], wires=0)

def test_qsc_noobs_r2_amplitude_damping_boundary_and_action_s4_6():
    """AmplitudeDamping at gamma=0 and gamma=1 exact Kraus + action."""
    Ks0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(Ks0[0], np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks0[1], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    Ks1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(Ks1[0], np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks1[1], np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    psi = np.array([0, 1], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = sum((K @ rho @ K.conj().T for K in Ks1))
    np.testing.assert_allclose(out, np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_qsc_noobs_r2_phase_damping_exact_and_involution_s4_7():
    """PhaseDamping exact Kraus and dephasing of |+>."""
    gamma = 0.42
    Ks = PhaseDamping.compute_kraus_matrices(gamma)
    np.testing.assert_allclose(Ks[0], np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    out = sum((K @ rho @ K.conj().T for K in Ks))
    expected = np.array([[0.5, 0.5 * np.sqrt(1 - gamma)], [0.5 * np.sqrt(1 - gamma), 0.5]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_bitflip_phaseflip_exact_s4_8():
    """BitFlip and PhaseFlip exact Kraus matrices and boundary p=1."""
    p = 0.6
    Kb = BitFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(Kb[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Kb[1], np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    Kp = PhaseFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(Kp[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Kp[1], np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    Kb1 = BitFlip.compute_kraus_matrices(1.0)
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    out = sum((K @ rho0 @ K.conj().T for K in Kb1))
    np.testing.assert_allclose(out, np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)

def test_qsc_noobs_r2_generalized_amplitude_damping_exact_s4_9():
    """GeneralizedAmplitudeDamping exact Kraus and trace preservation."""
    gamma, p = (0.3, 0.4)
    Ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(Ks) == 4
    K0_ref = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
    K2_ref = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3_ref = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]])
    np.testing.assert_allclose(Ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[2], K2_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[3], K3_ref, rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_noobs_r2_reset_error_exact_and_boundary_s4_10():
    """ResetError exact Kraus matrices and p0+p1 constraint."""
    p0, p1 = (0.2, 0.3)
    Ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(Ks) == 5
    np.testing.assert_allclose(Ks[0], np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[2], np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[3], np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[4], np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.0)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_noobs_r2_thermal_relaxation_small_t2_exact_s4_11():
    """ThermalRelaxationError small-t2 branch exact Kraus and trace preservation."""
    pe, t1, t2, tg = (0.1, 5.0, 3.0, 1.0)
    Ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    np.testing.assert_allclose(Ks[0], np.sqrt(pid) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], np.sqrt(pz) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[2], np.sqrt(pr0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[3], np.sqrt(pr0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[4], np.sqrt(pr1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[5], np.sqrt(pr1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_error_constructor_validation_s4_12():
    """PauliError constructor validation: operators, p, wire count."""
    with pytest.raises(ValueError, match='need to be either of'):
        PauliError(['A'], 0.1, wires=0)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=0)
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=0)

def test_qsc_noobs_r2_qubit_channels_registry_s4_13():
    """__qubit_channels__ contains all expected channel names."""
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected
