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
    """Apply a list of Kraus matrices to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        out = out + K @ rho @ K.conj().T
    return out

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_complex_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_r1_qubit_channel_conj_non_degenerate_accepts_complex_kraus_s2_1():
    """Kraus matrices with genuinely complex, non-symmetric entries must be
    accepted when they satisfy sum_j K_j^dag K_j = I.  The `.conj()` in the
    trace-preserving check must not collapse to identity."""
    U = _random_complex_unitary(2, seed=7)
    assert np.max(np.abs(np.imag(U))) > 0.001
    assert not np.allclose(U, U.T)
    p = 0.37
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * U
    K_arr = np.array([K0, K1])
    kraus_sum = np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr)
    np.testing.assert_allclose(kraus_sum, np.eye(2), rtol=1e-06, atol=1e-07)
    ch = QubitChannel([K0, K1], wires=0)
    assert len(ch.data) == 2
    rho = _random_complex_density(2, seed=11)
    out = _apply_kraus([K0, K1], rho)
    expected = (1 - p) * rho + p * (U @ rho @ U.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_conj_phase_sensitive_action_s2_2():
    """Verify the conj-based Kraus sum is phase sensitive: flipping the sign
    of the imaginary part of a Kraus operator changes the channel output."""
    U = _random_complex_unitary(2, seed=13)
    p = 0.4
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * U
    K1_conj = np.sqrt(p) * U.conj()
    rho = _random_complex_density(2, seed=17)
    out1 = _apply_kraus([K0, K1], rho)
    out2 = _apply_kraus([K0, K1_conj], rho)
    assert np.max(np.abs(out1 - out2)) > 0.001
    expected = (1 - p) * rho + p * (U @ rho @ U.conj().T)
    np.testing.assert_allclose(out1, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_y_operator_complex_phase_s2_3():
    """PauliError with a 'Y' operator must produce a genuinely complex Kraus
    matrix (nonzero imaginary part) and match the exact Kronecker product."""
    p = 0.37
    kraus = PauliError.compute_kraus_matrices(p, ['Y'])
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K1))) > 0.001
    np.testing.assert_allclose(np.imag(K1), np.sqrt(p) * np.array([[0, -1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.real(K1), np.zeros((2, 2)), atol=1e-07)

def test_qsc_r1_pauli_error_multi_qubit_y_string_complex_s2_4():
    """PauliError with an odd number of Y factors (e.g. 'IY', 'XYX') must
    produce complex Kraus matrices matching the exact Kronecker product."""
    p = 0.23
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ops = {'I': I, 'X': X, 'Y': Y, 'Z': Z}
    for op_string in (['I', 'Y'], ['X', 'Y', 'X']):
        kraus = PauliError.compute_kraus_matrices(p, op_string)
        K0, K1 = kraus
        nq = len(op_string)
        np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2 ** nq), rtol=1e-06, atol=1e-07)
        ref = np.eye(1, dtype=complex)
        for op in op_string[::-1]:
            ref = np.kron(ops[op], ref)
        np.testing.assert_allclose(K1, np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
        assert np.max(np.abs(np.imag(K1))) > 0.001

def test_qsc_r1_pauli_error_y_channel_action_phase_sensitive_s2_5():
    """Channel action of PauliError(['Y']) on a complex state must match the
    exact Y-conjugation and be phase sensitive."""
    p = 0.31
    kraus = PauliError.compute_kraus_matrices(p, ['Y'])
    rho = _random_complex_density(2, seed=23)
    out = _apply_kraus(kraus, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = (1 - p) * rho + p * (Y @ rho @ Y.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    Y_real = np.array([[0, 1], [1, 0]], dtype=complex)
    wrong = (1 - p) * rho + p * (Y_real @ rho @ Y_real.conj().T)
    assert np.max(np.abs(out - wrong)) > 0.001

def test_qsc_r1_pauli_error_constructor_and_resource_params_s2_6():
    """PauliError constructor stores operators and exposes resource_params."""
    ch = PauliError(['X', 'Y'], 0.25, wires=[0, 1])
    assert ch.hyperparameters['operators'] == ['X', 'Y']
    assert ch.resource_params == {'operators': ['X', 'Y']}
    assert len(ch.wires) == 2

def test_qsc_r1_pauli_error_validation_errors_s2_7():
    """PauliError must reject invalid operators, probabilities, and wire counts."""
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        PauliError(['A'], 0.1, wires=0)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=0)
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=0)

def test_qsc_r1_amplitude_damping_kraus_and_action_s2_8():
    gamma = 0.37
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    K_arr = np.array(kraus)
    np.testing.assert_allclose(np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = np.array([[0, 0], [0, 1]], dtype=complex)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(out, np.diag([gamma, 1 - gamma]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_validation_s2_9():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.2)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_generalized_amplitude_damping_kraus_s2_10():
    gamma, p = (0.37, 0.23)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    K_arr = np.array(kraus)
    np.testing.assert_allclose(np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_validation_s2_11():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.1)

def test_qsc_r1_phase_damping_kraus_and_action_s2_12():
    gamma = 0.37
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    out = _apply_kraus(kraus, rho)
    expected = np.array([[0.5, 0.5 * np.sqrt(1 - gamma)], [0.5 * np.sqrt(1 - gamma), 0.5]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_validation_s2_13():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r1_depolarizing_channel_kraus_and_action_s2_14():
    p = 0.37
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]), rtol=1e-06, atol=1e-07)
    rho = _random_complex_density(2, seed=29)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X.conj().T + Y @ rho @ Y.conj().T + Z @ rho @ Z.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_validation_s2_15():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_r1_bit_flip_kraus_and_action_s2_16():
    p = 0.37
    kraus = BitFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    rho = _random_complex_density(2, seed=31)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = (1 - p) * rho + p * (X @ rho @ X.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bit_flip_validation_s2_17():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.5)

def test_qsc_r1_phase_flip_kraus_and_action_s2_18():
    p = 0.37
    kraus = PhaseFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    rho = _random_complex_density(2, seed=37)
    out = _apply_kraus(kraus, rho)
    Z = np.diag([1, -1]).astype(complex)
    expected = (1 - p) * rho + p * (Z @ rho @ Z.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_flip_validation_s2_19():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)

def test_qsc_r1_reset_error_kraus_and_action_s2_20():
    p0, p1 = (0.23, 0.31)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0, K1, K2, K3, K4 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    K_arr = np.array(kraus)
    np.testing.assert_allclose(np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_complex_density(2, seed=41)
    out = _apply_kraus(kraus, rho)
    expected = (1 - p0 - p1) * rho + p0 * np.array([[1, 0], [0, 0]], dtype=complex) + p1 * np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reset_error_validation_s2_21():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, -0.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r1_thermal_relaxation_small_t2_s2_22():
    """t2 <= t1 branch: verify Kraus matrices and trace preservation."""
    pe, t1, t2, tg = (0.23, 1.0, 0.5, 0.37)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    K_arr = np.array(kraus)
    np.testing.assert_allclose(np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_complex_density(2, seed=43)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s2_23():
    """t2 > t1 branch: verify Kraus matrices and trace preservation."""
    pe, t1, t2, tg = (0.23, 1.0, 1.5, 0.37)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    K_arr = np.array(kraus)
    np.testing.assert_allclose(np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_complex_density(2, seed=47)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_validation_s2_24():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 0.5, 0.1)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, -0.1)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 0.5, 0.1)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.0, 0.1)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

def test_qsc_r1_qubit_channel_compute_kraus_matrices_roundtrip_s2_25():
    U = _random_complex_unitary(2, seed=53)
    p = 0.37
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * U
    out = QubitChannel.compute_kraus_matrices(K0, K1)
    assert len(out) == 2
    np.testing.assert_allclose(out[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1], K1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_flatten_structure_s2_26():
    U = _random_complex_unitary(2, seed=59)
    p = 0.37
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * U
    ch = QubitChannel([K0, K1], wires=0)
    data, metadata = ch._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    np.testing.assert_allclose(data[0][0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(data[0][1], K1, rtol=1e-06, atol=1e-07)
    assert metadata[0] == ch.wires

def test_qsc_r1_qubit_channel_validation_errors_s2_27():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel([np.zeros((2, 2, 2))], wires=0)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([np.eye(2) * 0.5], wires=0)

def test_qsc_r1_qubit_channel_two_qubit_complex_kraus_s2_28():
    """Two-qubit QubitChannel with a complex unitary Kraus operator."""
    U = _random_complex_unitary(4, seed=61)
    p = 0.37
    K0 = np.sqrt(1 - p) * np.eye(4, dtype=complex)
    K1 = np.sqrt(p) * U
    ch = QubitChannel([K0, K1], wires=[0, 1])
    assert len(ch.wires) == 2
    rho = _random_complex_density(4, seed=67)
    out = _apply_kraus([K0, K1], rho)
    expected = (1 - p) * rho + p * (U @ rho @ U.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channels_registry_s2_29():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s3(kraus, rho):
    """Channel action sum_i K_i rho K_i^dagger."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _kraus_completeness_s3(kraus):
    """sum_i K_i^dagger K_i (should be identity for trace-preserving)."""
    d = np.asarray(kraus[0]).shape[0]
    s = np.zeros((d, d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        s = s + K.conj().T @ K
    return s

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_pauli_error_complex_phase_nonzero_imag_s3_1():
    """L649: p = (1 + 0j) * p must produce genuinely complex Kraus matrices
    when 'Y' is in operators, with nonzero imaginary parts quantitatively
    verified against the textbook Kronecker construction."""
    p = 0.37
    operators = 'Y'
    kraus = PauliError.compute_kraus_matrices(p, operators)
    assert len(kraus) == 2
    K0, K1 = [np.asarray(K) for K in kraus]
    assert np.iscomplexobj(K1)
    assert np.max(np.abs(np.imag(K1))) > 1e-06
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref_K1 = np.sqrt(p) * Y
    np.testing.assert_allclose(K1, ref_K1, rtol=1e-06, atol=1e-07)
    ref_K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    np.testing.assert_allclose(K0, ref_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s3(kraus), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_multi_qubit_y_phase_and_action_s3_2():
    """Multi-qubit PauliError with odd number of Y factors: verify complex
    Kraus entries and channel action on a complex mixed state."""
    p = 0.23
    operators = 'XYX'
    kraus = PauliError.compute_kraus_matrices(p, operators)
    K0, K1 = [np.asarray(K) for K in kraus]
    assert K1.shape == (8, 8)
    assert np.iscomplexobj(K1)
    assert np.max(np.abs(np.imag(K1))) > 1e-06
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref_op = np.kron(np.kron(X, Y), X)
    np.testing.assert_allclose(K1, np.sqrt(p) * ref_op, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=11, d=8)
    out = _apply_kraus_s3(kraus, rho)
    ref_out = (1 - p) * rho + p * (ref_op @ rho @ ref_op.conj().T)
    np.testing.assert_allclose(out, ref_out, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_kraus_exact_and_action_s3_3():
    """DepolarizingChannel.compute_kraus_matrices: exact Kraus matrices and
    channel action on a complex mixed state (covers the numpy path)."""
    p = 0.42
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = [np.asarray(K) for K in kraus]
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * X, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * Y, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * Z, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s3(kraus), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=3, d=2)
    out = _apply_kraus_s3(kraus, rho)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_kraus_and_action_s3_4():
    """AmplitudeDamping Kraus matrices and action on complex state."""
    gamma = 0.37
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = [np.asarray(K) for K in kraus]
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s3(kraus), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=13, d=2)
    out = _apply_kraus_s3(kraus, rho)
    ref = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    kraus0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(_apply_kraus_s3(kraus0, rho), rho, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.2)

def test_qsc_r2_generalized_amplitude_damping_s3_5():
    """GeneralizedAmplitudeDamping Kraus matrices and action."""
    gamma, p = (0.3, 0.4)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    np.testing.assert_allclose(_kraus_completeness_s3(kraus), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=17, d=2)
    out = _apply_kraus_s3(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    kraus_p0 = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.0)
    ad_kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    np.testing.assert_allclose(_apply_kraus_s3(kraus_p0, rho), _apply_kraus_s3(ad_kraus, rho), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_r2_phase_damping_s3_6():
    """PhaseDamping Kraus matrices and action."""
    gamma = 0.45
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = [np.asarray(K) for K in kraus]
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s3(kraus), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=19, d=2)
    out = _apply_kraus_s3(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.2)

def test_qsc_r2_bitflip_phaseflip_s3_7():
    """BitFlip and PhaseFlip Kraus matrices and action."""
    p = 0.33
    bf = BitFlip.compute_kraus_matrices(p)
    pf = PhaseFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(_kraus_completeness_s3(bf), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_kraus_completeness_s3(pf), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=23, d=2)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    out_bf = _apply_kraus_s3(bf, rho)
    ref_bf = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(out_bf, ref_bf, rtol=1e-06, atol=1e-07)
    out_pf = _apply_kraus_s3(pf, rho)
    ref_pf = (1 - p) * rho + p * (Z @ rho @ Z)
    np.testing.assert_allclose(out_pf, ref_pf, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(2.0)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-1.0)

def test_qsc_r2_reset_error_s3_8():
    """ResetError Kraus matrices and action."""
    p0, p1 = (0.2, 0.3)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    np.testing.assert_allclose(_kraus_completeness_s3(kraus), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=29, d=2)
    out = _apply_kraus_s3(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.0)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_r2_thermal_relaxation_small_and_large_t2_s3_9():
    """ThermalRelaxationError: both t2 <= t1 (small) and t2 > t1 (large) branches."""
    pe, t1, tg = (0.1, 10.0, 1.0)
    t2_small = 5.0
    kraus_small = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_small, tg)
    assert len(kraus_small) == 6
    np.testing.assert_allclose(_kraus_completeness_s3(kraus_small), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(seed=31, d=2)
    out_small = _apply_kraus_s3(kraus_small, rho)
    np.testing.assert_allclose(np.trace(out_small), 1.0, rtol=1e-06, atol=1e-07)
    t2_large = 15.0
    kraus_large = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_large, tg)
    assert len(kraus_large) == 6
    np.testing.assert_allclose(_kraus_completeness_s3(kraus_large), np.eye(2), rtol=1e-06, atol=1e-07)
    out_large = _apply_kraus_s3(kraus_large, rho)
    np.testing.assert_allclose(np.trace(out_large), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, t1, t2_small, tg)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_small, -1.0)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(pe, 0.0, t2_small, tg)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, 0.0, tg)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, 25.0, tg)

def test_qsc_r2_qubit_channels_registry_s3_10():
    """__qubit_channels__ contains all expected channel names."""
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s4(kraus, rho):
    """Channel action sum_i K_i rho K_i^dagger."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _kraus_completeness_s4(kraus):
    """sum_i K_i^dagger K_i (should be identity for trace-preserving)."""
    d = np.asarray(kraus[0]).shape[0]
    s = np.zeros((d, d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        s = s + K.conj().T @ K
    return s

def _complex_rho_s4(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary_s4(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_pauli_error_complex_phase_nonzero_s4_1():
    """PCV-COLLAPSED L649: PauliError.compute_kraus_matrices must preserve a
    nonzero imaginary phase for an odd number of Y factors.

    For a single Y operator, K1 = sqrt(p) * Y, which is purely imaginary.
    The line `p = (1 + 0j) * p` must therefore yield a nonzero imaginary part
    that is quantitatively verified against the exact analytic value.
    """
    p = 0.36
    kraus = PauliError.compute_kraus_matrices(p, 'Y')
    K1 = np.asarray(kraus[1], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = np.sqrt(p) * Y
    np.testing.assert_allclose(K1, expected, rtol=1e-06, atol=1e-07)
    max_imag = np.max(np.abs(np.imag(K1)))
    assert max_imag > 0.1, f'imaginary phase collapsed: max |Im|={max_imag}'
    np.testing.assert_allclose(max_imag, np.sqrt(p), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.real(K1))) < 1e-12
    np.testing.assert_allclose(_kraus_completeness_s4(kraus), np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho_s4(seed=11, d=2)
    out = _apply_kraus_s4(kraus, rho)
    ref = (1 - p) * rho + p * (Y @ rho @ Y.conj().T)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
