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

def _apply_kraus(kraus, rho):
    """Channel action sum_a K_a rho K_a^dagger."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi(kraus, d):
    """Choi matrix of a channel given Kraus operators (d x d)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        vec = K.reshape(-1)
        choi = choi + np.outer(vec, vec.conj())
    return choi

def _complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_r1_qubitchannel_conj_nontrivial_trace_preserving_s2_1():
    """Kraus matrices with genuinely complex, non-self-conjugate entries.

    The trace-preserving check `einsum("ajk,ajl->kl", K_arr.conj(), K_arr)`
    must use the *conjugate* of K.  If `.conj()` collapsed to identity, a
    channel whose Kraus operators are complex (not real) would be wrongly
    accepted/rejected.  We build a valid complex channel from a complex
    unitary U (K = [U]) and verify acceptance + exact channel action.
    """
    U = _complex_unitary(2, seed=7)
    assert np.max(np.abs(U.imag)) > 0.001
    assert not np.allclose(U, U.conj().T)
    ch = QubitChannel([U], wires=0)
    kraus = ch.compute_kraus_matrices(*ch.data)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0], U, rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=11)
    out = _apply_kraus(kraus, rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubitchannel_conj_rejects_non_trace_preserving_complex_s2_2():
    """A complex Kraus set that is NOT trace-preserving must be rejected.

    With K = [c * U] where |c| != 1, sum K^dag K = |c|^2 I != I.  If `.conj()`
    were identity, the einsum would compute sum K^T K instead, which for a
    complex unitary is generally NOT |c|^2 I, so the check would behave
    differently.  We assert the documented ValueError is raised.
    """
    U = _complex_unitary(2, seed=13)
    K_bad = 0.5 * U
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K_bad], wires=0)

def test_qsc_r1_qubitchannel_multiple_complex_kraus_action_s2_3():
    """Two complex Kraus operators forming a valid TP channel."""
    U1 = _complex_unitary(2, seed=21)
    U2 = _complex_unitary(2, seed=22)
    K0 = np.sqrt(0.3) * U1
    K1 = np.sqrt(0.7) * U2
    ch = QubitChannel([K0, K1], wires=0)
    kraus = ch.compute_kraus_matrices(*ch.data)
    assert len(kraus) == 2
    rho = _complex_density(2, seed=23)
    out = _apply_kraus(kraus, rho)
    expected = 0.3 * (U1 @ rho @ U1.conj().T) + 0.7 * (U2 @ rho @ U2.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_paulierror_y_operator_complex_phase_s2_4():
    """PauliError with a 'Y' operator must produce a genuinely complex Kraus
    matrix (nonzero imaginary entries) and correct channel action.

    L649 `p = (1 + 0j) * p` promotes p to complex so that the Y Pauli matrix
    (which has imaginary entries) is preserved.  We verify the imaginary part
    is quantitatively correct.
    """
    p = 0.37
    kraus = PauliError.compute_kraus_matrices(p, ['Y'])
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.001
    np.testing.assert_allclose(K1[0, 1], -1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1[1, 0], 1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=31)
    out = _apply_kraus(kraus, rho)
    expected = (1 - p) * rho + p * (Y @ rho @ Y.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_paulierror_multi_qubit_y_string_complex_s2_5():
    """Multi-qubit PauliError with odd number of Y factors (e.g. 'XYX').

    Verifies the Kronecker product ordering and complex phase of the Y factor.
    """
    p = 0.23
    ops = ['X', 'Y', 'X']
    kraus = PauliError.compute_kraus_matrices(p, ops)
    assert len(kraus) == 2
    K0, K1 = kraus
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_pauli = np.kron(np.kron(X, Y), X)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(8), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * expected_pauli, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.001
    rho = _complex_density(8, seed=33)
    out = _apply_kraus(kraus, rho)
    expected = (1 - p) * rho + p * (expected_pauli @ rho @ expected_pauli.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_paulierror_no_y_real_kraus_s2_6():
    """PauliError without Y should remain real (no imaginary promotion)."""
    p = 0.41
    kraus = PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    K0, K1 = kraus
    assert np.max(np.abs(K1.imag)) == 0.0
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected_pauli = np.kron(X, Z)
    np.testing.assert_allclose(K1, np.sqrt(p) * expected_pauli, rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_kraus_and_action_s2_7():
    gamma = 0.37
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=41)
    out = _apply_kraus(kraus, rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_invalid_gamma_s2_8():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_generalized_amplitude_damping_kraus_and_action_s2_9():
    gamma, p = (0.4, 0.3)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=43)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_invalid_s2_10():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r1_phase_damping_kraus_and_action_s2_11():
    gamma = 0.6
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=47)
    out = _apply_kraus(kraus, rho)
    expected = np.array([[rho[0, 0], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], rho[1, 1]]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_kraus_and_action_s2_12():
    p = 0.45
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=53)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bitflip_kraus_and_action_s2_13():
    p = 0.3
    kraus = BitFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=59)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseflip_kraus_and_action_s2_14():
    p = 0.25
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=61)
    out = _apply_kraus(kraus, rho)
    Z = np.diag([1, -1]).astype(complex)
    expected = (1 - p) * rho + p * (Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reseterror_kraus_and_action_s2_15():
    p0, p1 = (0.2, 0.15)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0, K1, K2, K3, K4 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=67)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reseterror_invalid_params_s2_16():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, 1.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_r1_paulierror_init_validation_s2_17():
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=[0])

def test_qsc_r1_paulierror_resource_params_and_unflatten_s2_18():
    pe = PauliError(['X', 'Y'], 0.2, wires=[0, 1])
    assert pe.resource_params == {'operators': ['X', 'Y']}
    data, metadata = pe._flatten()
    pe2 = PauliError._unflatten(data, metadata)
    assert pe2.hyperparameters['operators'] == ['X', 'Y']
    np.testing.assert_allclose(pe2.data[0], pe.data[0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubitchannel_init_validation_s2_19():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel([np.ones((2, 2, 2))], wires=0)

def test_qsc_r1_qubitchannel_flatten_roundtrip_s2_20():
    U = _complex_unitary(2, seed=71)
    ch = QubitChannel([U], wires=0)
    data, metadata = ch._flatten()
    assert len(data) == 1
    np.testing.assert_allclose(data[0][0], U, rtol=1e-06, atol=1e-07)
    assert metadata[0] == ch.wires

def test_qsc_r1_thermal_relaxation_small_t2_s2_21():
    """t2 <= t1 branch: 6 Kraus operators, trace preserving."""
    pe, t1, t2, tg = (0.1, 10.0, 5.0, 1.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=73)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s2_22():
    """t2 > t1 branch: 6 Kraus operators, trace preserving."""
    pe, t1, t2, tg = (0.2, 5.0, 8.0, 1.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_density(2, seed=79)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_invalid_params_s2_23():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 3.0, 1.0)

def test_qsc_r1_qubit_channels_registry_s2_24():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s3(ks, rho):
    return sum((K @ rho @ K.conj().T for K in ks))

def _choi_s3(ks, d):
    """Choi matrix of a channel given Kraus operators (d x d)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus_s3(ks, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = out
    return J

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s3(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_pauli_error_y_complex_phase_nonzero_s3_1():
    """L649: p = (1+0j)*p must yield complex Kraus matrices with nonzero Im."""
    p = 0.37
    operators = ['Y']
    ks = PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K1))) > 0.1
    assert np.iscomplexobj(K1)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_y_multi_qubit_complex_and_action_s3_2():
    """Multi-qubit PauliError with odd Y count: complex Kraus + channel action."""
    p = 0.23
    operators = ['X', 'Y', 'Z']
    ks = PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    K0, K1 = ks
    d = 8
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(d), rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = np.kron(np.kron(X, Y), Z)
    np.testing.assert_allclose(K1, np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K1))) > 0.1
    rho = _complex_rho(d=8, seed=11)
    out = _apply_kraus_s3(ks, rho)
    expected = (1 - p) * rho + p * (ref @ rho @ ref.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_no_y_real_and_identity_preserved_s3_3():
    """PauliError without Y stays real and matches reference."""
    p = 0.41
    operators = ['X', 'Z']
    ks = PauliError.compute_kraus_matrices(p, operators)
    K0, K1 = ks
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = np.kron(X, Z)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K1))) < 1e-12

def test_qsc_r2_depolarizing_kraus_and_channel_action_s3_4():
    """DepolarizingChannel: exact Kraus matrices and action on complex state."""
    p = 0.31
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    K0, K1, K2, K3 = ks
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * X, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * Y, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * Z, rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, I, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(d=2, seed=5)
    out = _apply_kraus_s3(ks, rho)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_apply_kraus_s3(ks, I / 2), I / 2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubitchannel_validation_and_flatten_s3_5():
    """QubitChannel validation errors and flatten round-trip."""
    gamma = 0.25
    K0 = np.diag([1.0, np.sqrt(1 - gamma)]).astype(complex)
    K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([np.eye(2), np.eye(3)], wires=0)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([np.eye(2) * 2.0], wires=0)
    ch = QubitChannel([K0, K1], wires=0)
    data, meta = ch._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    np.testing.assert_allclose(data[0][0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(data[0][1], K1, rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_kraus_and_action_s3_6():
    """AmplitudeDamping exact Kraus and action on complex state."""
    gamma = 0.42
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(d=2, seed=21)
    out = _apply_kraus_s3(ks, rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
    out1 = _apply_kraus_s3(ks, rho1)
    np.testing.assert_allclose(out1, np.diag([gamma, 1 - gamma]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.2)

def test_qsc_r2_phase_damping_s3_7():
    """PhaseDamping exact Kraus and dephasing action."""
    gamma = 0.55
    ks = PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    out = _apply_kraus_s3(ks, rho)
    expected = np.array([[0.5, 0.5j * np.sqrt(1 - gamma)], [-0.5j * np.sqrt(1 - gamma), 0.5]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r2_bitflip_phaseflip_s3_8():
    """BitFlip and PhaseFlip exact Kraus and action."""
    p = 0.27
    ks_bf = BitFlip.compute_kraus_matrices(p)
    K0, K1 = ks_bf
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    ks_pf = PhaseFlip.compute_kraus_matrices(p)
    P0, P1 = ks_pf
    np.testing.assert_allclose(P0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(P1, np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(d=2, seed=41)
    out_bf = _apply_kraus_s3(ks_bf, rho)
    out_pf = _apply_kraus_s3(ks_pf, rho)
    np.testing.assert_allclose(np.trace(out_bf), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out_pf), 1.0, rtol=1e-06, atol=1e-07)
    out0 = _apply_kraus_s3(ks_bf, np.array([[1, 0], [0, 0]], dtype=complex))
    np.testing.assert_allclose(out0, np.diag([1 - p, p]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.1)

def test_qsc_r2_reset_error_s3_9():
    """ResetError exact Kraus and action."""
    p0, p1 = (0.2, 0.3)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(d=2, seed=51)
    out = _apply_kraus_s3(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    ks_full = ResetError.compute_kraus_matrices(0.4, 0.6)
    out_full = _apply_kraus_s3(ks_full, rho)
    np.testing.assert_allclose(out_full, np.diag([0.4, 0.6]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, -0.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_r2_thermal_relaxation_small_and_large_t2_s3_10():
    """ThermalRelaxationError: both t2<=t1 and t2>t1 branches."""
    pe, t1, t2, tg = (0.1, 10.0, 5.0, 1.0)
    ks_small = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks_small) == 6
    tp_small = sum((K.conj().T @ K for K in ks_small))
    np.testing.assert_allclose(tp_small, np.eye(2), rtol=1e-06, atol=1e-07)
    t2_large = 15.0
    ks_large = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_large, tg)
    assert len(ks_large) == 6
    tp_large = sum((K.conj().T @ K for K in ks_large))
    np.testing.assert_allclose(tp_large, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(d=2, seed=61)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(ks_small, rho)), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(ks_large, rho)), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, t1, t2, tg)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, -1.0)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(pe, 0.0, t2, tg)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, 0.0, tg)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, 25.0, tg)

def test_qsc_r2_qubit_channel_matches_named_channel_s3_11():
    """QubitChannel wrapping AmplitudeDamping Kraus matches direct action."""
    gamma = 0.35
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    ch = QubitChannel(ks, wires=0)
    rho = _complex_rho(d=2, seed=71)
    direct = _apply_kraus_s3(ks, rho)
    ks_from_ch = QubitChannel.compute_kraus_matrices(*ch.data)
    wrapped = _apply_kraus_s3(ks_from_ch, rho)
    np.testing.assert_allclose(wrapped, direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channels_registry_s3_12():
    """__qubit_channels__ contains all expected channel names."""
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s4(ks, rho):
    return sum((K @ rho @ K.conj().T for K in ks))

def _choi_s4(ks, d):
    """Choi matrix of a channel given Kraus operators (d x d)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus_s4(ks, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = out
    return J

def _complex_rho_s4(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s4(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_generalized_amplitude_damping_s4_1():
    """GeneralizedAmplitudeDamping exact Kraus and action."""
    gamma, p = (0.3, 0.4)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho_s4(d=2, seed=31)
    out = _apply_kraus_s4(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    ks_full = GeneralizedAmplitudeDamping.compute_kraus_matrices(1.0, p)
    out_full = _apply_kraus_s4(ks_full, rho)
    np.testing.assert_allclose(out_full, np.diag([1 - p, p]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)
