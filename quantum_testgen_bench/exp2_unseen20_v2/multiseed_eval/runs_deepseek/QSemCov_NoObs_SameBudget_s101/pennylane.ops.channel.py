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

def _apply_kraus(ks, rho):
    """Apply a Kraus channel to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in ks:
        out = out + K @ rho @ K.conj().T
    return out

def _check_trace_preserving(ks, dim):
    """Verify sum_k K_k^dag K_k == I."""
    s = np.zeros((dim, dim), dtype=complex)
    for K in ks:
        s = s + K.conj().T @ K
    np.testing.assert_allclose(s, np.eye(dim), rtol=1e-06, atol=1e-07)

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_psi(d=2, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_unitary(d=2, seed=11):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_amplitude_damping_kraus_exact_s2_1():
    gamma = 0.37
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    K0_ref = np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    np.testing.assert_allclose(ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)

def test_qsc_noobs_r1_amplitude_damping_action_complex_rho_s2_2():
    gamma = 0.73
    rho = _complex_rho(2, seed=3)
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    out = _apply_kraus(ks, rho)
    ref = np.array([[rho[0, 0] + gamma * rho[1, 1], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], (1 - gamma) * rho[1, 1]]], dtype=complex)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_amplitude_damping_boundaries_and_errors_s2_3():
    ks0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(ks0[0], np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks0[1], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    ks1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(ks1[0], np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks1[1], np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.1)

def test_qsc_noobs_r1_generalized_amplitude_damping_kraus_exact_s2_4():
    gamma, p = (0.37, 0.61)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    K0 = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    for got, ref in zip(ks, [K0, K1, K2, K3]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)

def test_qsc_noobs_r1_generalized_amplitude_damping_errors_s2_5():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.01, 0.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.01, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.01)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.01)

def test_qsc_noobs_r1_phase_damping_kraus_and_action_s2_6():
    gamma = 0.73
    ks = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)
    rho = _complex_rho(2, seed=5)
    out = _apply_kraus(ks, rho)
    ref = np.array([[rho[0, 0], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], rho[1, 1]]], dtype=complex)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_damping_errors_s2_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.5)

def test_qsc_noobs_r1_depolarizing_kraus_exact_s2_8():
    p = 0.42
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[2], np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[3], np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)

def test_qsc_noobs_r1_depolarizing_action_bloch_shrink_s2_9():
    p = 0.42
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    rho = _complex_rho(2, seed=9)
    out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_errors_s2_10():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_noobs_r1_bitflip_kraus_and_action_s2_11():
    p = 0.37
    ks = BitFlip.compute_kraus_matrices(p)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)
    rho = _complex_rho(2, seed=13)
    out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    ref = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseflip_kraus_and_action_s2_12():
    p = 0.61
    ks = PhaseFlip.compute_kraus_matrices(p)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)
    rho = _complex_rho(2, seed=17)
    out = _apply_kraus(ks, rho)
    Z = np.diag([1.0, -1.0]).astype(complex)
    ref = (1 - p) * rho + p * (Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bitflip_phaseflip_errors_s2_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.2)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.2)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.2)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.2)

def test_qsc_noobs_r1_reset_error_kraus_exact_s2_14():
    p0, p1 = (0.21, 0.33)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    K0 = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1 = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=complex)
    K3 = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=complex)
    K4 = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=complex)
    for got, ref in zip(ks, [K0, K1, K2, K3, K4]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 2)

def test_qsc_noobs_r1_reset_error_action_complex_rho_s2_15():
    p0, p1 = (0.21, 0.33)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    rho = _complex_rho(2, seed=19)
    out = _apply_kraus(ks, rho)
    ref = (1 - p0 - p1) * rho + p0 * np.array([[1, 0], [0, 0]]) + p1 * np.array([[0, 0], [0, 1]])
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_errors_s2_16():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_noobs_r1_pauli_error_single_qubit_all_ops_s2_17():
    p = 0.37
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for label, P in paulis.items():
        ks = PauliError.compute_kraus_matrices(p, label)
        assert len(ks) == 2
        np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ks[1], np.sqrt(p) * P, rtol=1e-06, atol=1e-07)
        _check_trace_preserving(ks, 2)

def test_qsc_noobs_r1_pauli_error_two_qubit_odd_y_string_s2_18():
    p = 0.42
    ops = 'XY'
    ks = PauliError.compute_kraus_matrices(p, ops)
    assert len(ks) == 2
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P_ref = np.kron(X, Y)
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * P_ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(ks[1]))) > 0.001
    _check_trace_preserving(ks, 4)

def test_qsc_noobs_r1_pauli_error_three_qubit_action_s2_19():
    p = 0.29
    ops = 'ZXY'
    ks = PauliError.compute_kraus_matrices(p, ops)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P_ref = np.kron(np.kron(Z, X), Y)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * P_ref, rtol=1e-06, atol=1e-07)
    _check_trace_preserving(ks, 8)

def test_qsc_noobs_r1_pauli_error_validation_and_metadata_s2_20():
    with pytest.raises(ValueError, match='specified operators need to be'):
        PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=[0])
    op = PauliError(['X', 'Y'], 0.37, wires=[0, 1])
    assert op.resource_params == {'operators': ['X', 'Y']}
    assert op.hyperparameters['operators'] == ['X', 'Y']
    assert op.num_params == 1

def test_qsc_noobs_r1_pauli_error_unflatten_roundtrip_s2_21():
    op = PauliError(['X', 'Z'], 0.37, wires=[0, 1])
    data, metadata = op._flatten()
    rebuilt = PauliError._unflatten(data, metadata)
    assert rebuilt.hyperparameters['operators'] == ['X', 'Z']
    assert rebuilt.wires == op.wires
    np.testing.assert_allclose(rebuilt.data[0], 0.37, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_arbitrary_kraus_action_s2_22():
    U = _complex_unitary(2, seed=23)
    gamma = 0.37
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    ks = [U @ K for K in ks]
    _check_trace_preserving(ks, 2)
    op = QubitChannel(ks, wires=0)
    assert op.grad_method is None
    assert len(op.data) == 2
    rho = _complex_rho(2, seed=29)
    out = _apply_kraus(op.compute_kraus_matrices(*op.data), rho)
    ref = U @ _apply_kraus(AmplitudeDamping.compute_kraus_matrices(gamma), rho) @ U.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_validation_s2_23():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([0.5 * np.eye(2)], wires=0)

def test_qsc_noobs_r1_qubit_channel_flatten_roundtrip_s2_24():
    ks = [np.sqrt(0.7) * np.eye(2), np.sqrt(0.3) * np.array([[0, 1], [1, 0]])]
    op = QubitChannel(ks, wires=0)
    data, metadata = op._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    rebuilt = QubitChannel(data[0], wires=metadata[0])
    for a, b in zip(rebuilt.data, op.data):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_small_t2_s2_25():
    pe, t1, t2, tg = (0.13, 2.0, 1.5, 0.7)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    _check_trace_preserving(ks, 2)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    refs = [np.sqrt(pid) * np.eye(2), np.sqrt(pz) * np.array([[1, 0], [0, -1]]), np.sqrt(pr0) * np.array([[1, 0], [0, 0]]), np.sqrt(pr0) * np.array([[0, 1], [0, 0]]), np.sqrt(pr1) * np.array([[0, 0], [1, 0]]), np.sqrt(pr1) * np.array([[0, 0], [0, 1]])]
    for got, ref in zip(ks, refs):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_large_t2_s2_26():
    pe, t1, t2, tg = (0.13, 1.0, 1.8, 0.5)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    _check_trace_preserving(ks, 2)
    rho = _complex_rho(2, seed=31)
    out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)
    evals = np.linalg.eigvalsh(out)
    assert np.min(evals) > -1e-07

def test_qsc_noobs_r1_thermal_relaxation_errors_s2_27():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(-0.1, 1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.1, 1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, -0.1)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.0, 0.1)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

def test_qsc_noobs_r1_thermal_relaxation_operator_metadata_s2_28():
    op = ThermalRelaxationError(0.13, 2.0, 1.5, 0.7, wires=0)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    np.testing.assert_allclose(op.data, [0.13, 2.0, 1.5, 0.7], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channels_registry_s2_29():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected
    import pennylane.ops.channel as ch_mod
    for name in __qubit_channels__:
        cls = getattr(ch_mod, name)
        assert issubclass(cls, ch_mod.Channel)

def test_qsc_noobs_r1_all_single_qubit_channels_trace_preserving_s2_30():
    """Every single-qubit channel's Kraus set must be trace-preserving."""
    cases = [AmplitudeDamping.compute_kraus_matrices(0.37), GeneralizedAmplitudeDamping.compute_kraus_matrices(0.37, 0.61), PhaseDamping.compute_kraus_matrices(0.73), DepolarizingChannel.compute_kraus_matrices(0.42), BitFlip.compute_kraus_matrices(0.37), PhaseFlip.compute_kraus_matrices(0.61), ResetError.compute_kraus_matrices(0.21, 0.33), ThermalRelaxationError.compute_kraus_matrices(0.13, 2.0, 1.5, 0.7), ThermalRelaxationError.compute_kraus_matrices(0.13, 1.0, 1.8, 0.5)]
    for ks in cases:
        _check_trace_preserving(ks, 2)

def test_qsc_noobs_r1_channel_choi_hermiticity_and_trace_s2_31():
    """Choi matrix of each channel must be Hermitian, PSD, and have trace = dim."""
    cases = [AmplitudeDamping.compute_kraus_matrices(0.37), GeneralizedAmplitudeDamping.compute_kraus_matrices(0.37, 0.61), PhaseDamping.compute_kraus_matrices(0.73), DepolarizingChannel.compute_kraus_matrices(0.42), BitFlip.compute_kraus_matrices(0.37), PhaseFlip.compute_kraus_matrices(0.61), ResetError.compute_kraus_matrices(0.21, 0.33)]
    for ks in cases:
        choi = np.zeros((4, 4), dtype=complex)
        for K in ks:
            v = K.reshape(-1)
            choi = choi + np.outer(v, v.conj())
        np.testing.assert_allclose(choi, choi.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(choi), 2.0, rtol=1e-06, atol=1e-07)
        evals = np.linalg.eigvalsh(choi)
        assert np.min(evals) > -1e-07

def test_qsc_noobs_r1_depolarizing_equals_pauli_error_mixture_s2_32():
    """DepolarizingChannel(p) action equals the Pauli mixture (1-p)I + p/3(X+Y+Z)."""
    p = 0.42
    rho = _complex_rho(2, seed=37)
    dep_out = _apply_kraus(DepolarizingChannel.compute_kraus_matrices(p), rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(dep_out, ref, rtol=1e-06, atol=1e-07)
    pe_out = _apply_kraus(PauliError.compute_kraus_matrices(p, 'I'), rho)
    np.testing.assert_allclose(pe_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_damping_equals_phase_flip_average_s2_33():
    """PhaseDamping(gamma) on a pure state matches dephasing of off-diagonals."""
    gamma = 0.73
    psi = _complex_psi(2, seed=41)
    rho = np.outer(psi, psi.conj())
    pd_out = _apply_kraus(PhaseDamping.compute_kraus_matrices(gamma), rho)
    np.testing.assert_allclose(pd_out[0, 1], np.sqrt(1 - gamma) * rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pd_out[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pd_out[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_amplitude_damping_pure_state_decay_s2_34():
    """AmplitudeDamping on |+> produces exact mixed state with known populations."""
    gamma = 0.37
    psi = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    out = _apply_kraus(AmplitudeDamping.compute_kraus_matrices(gamma), rho)
    ref = np.array([[0.5 + 0.5 * gamma, 0.5 * np.sqrt(1 - gamma)], [0.5 * np.sqrt(1 - gamma), 0.5 * (1 - gamma)]], dtype=complex)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    purity = np.real(np.trace(out @ out))
    assert purity < 1.0

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s3(ks, rho):
    """Apply a Kraus channel to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in ks:
        out = out + K @ rho @ K.conj().T
    return out

def _check_trace_preserving_s3(ks, dim):
    """Verify sum_k K_k^dag K_k == I."""
    s = np.zeros((dim, dim), dtype=complex)
    for K in ks:
        s = s + K.conj().T @ K
    np.testing.assert_allclose(s, np.eye(dim), rtol=1e-06, atol=1e-07)

def _complex_rho_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_psi_s3(d=2, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_unitary_s3(d=2, seed=11):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_amplitude_damping_operator_instantiation_s3_1():
    op = AmplitudeDamping(0.37, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert list(op.wires) == [0]
    np.testing.assert_allclose(op.data[0], 0.37, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_amplitude_damping_fixed_point_s3_2():
    gamma, p = (0.5, 0.3)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    _check_trace_preserving_s3(ks, 2)
    rho0 = np.diag([1.0, 0.0]).astype(complex)
    rho1 = np.diag([0.0, 1.0]).astype(complex)
    out0 = _apply_kraus_s3(ks, rho0)
    out1 = _apply_kraus_s3(ks, rho1)
    a = out1[0, 0].real / (1.0 - out0[0, 0].real + out1[0, 0].real)
    rho_fp = np.diag([a, 1.0 - a]).astype(complex)
    out = _apply_kraus_s3(ks, rho_fp)
    np.testing.assert_allclose(out, rho_fp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(rho_fp), 1.0, rtol=1e-06, atol=1e-07)
    assert a >= -1e-09 and a <= 1.0 + 1e-09

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s4(kraus, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out += K @ rho @ K.conj().T
    return out

def _choi(kraus, d):
    """Choi matrix of a channel given its Kraus operators (d = input dim)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        vec = K.reshape(-1)
        choi += np.outer(vec, vec.conj())
    return choi

def _random_density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_depolarizing_kraus_exact_and_trace_preserving_s4_1():
    """Exact Kraus matrices of DepolarizingChannel against textbook formulas."""
    p = 0.37
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = [np.sqrt(1 - p) * I, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]
    for K, E in zip(kraus, expected):
        np.testing.assert_allclose(np.asarray(K), E, rtol=1e-06, atol=1e-07)
    comp = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus))
    np.testing.assert_allclose(comp, I, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_depolarizing_channel_action_on_complex_state_s4_2():
    """Depolarizing channel action matches the analytic formula on a complex state."""
    p = 0.42
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = _apply_kraus_s4(kraus, rho)
    expected = (1 - p) * rho + p / 3 * (np.array([[0, 1], [1, 0]]) @ rho @ np.array([[0, 1], [1, 0]]) + np.array([[0, -1j], [1j, 0]]) @ rho @ np.array([[0, -1j], [1j, 0]]).conj().T + np.array([[1, 0], [0, -1]]) @ rho @ np.array([[1, 0], [0, -1]]))
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_depolarizing_choi_rank_and_hermiticity_s4_3():
    """Choi matrix of depolarizing channel is Hermitian PSD with correct trace."""
    p = 0.25
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    choi = _choi(kraus, 2)
    np.testing.assert_allclose(choi, choi.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(choi), 2.0, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(choi)
    assert np.all(eigvals >= -1e-07)

def test_qsc_noobs_r2_pauli_error_single_y_and_identity_s4_4():
    """PauliError with single Y and with I operators."""
    p = 0.2
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    kraus_y = PauliError.compute_kraus_matrices(p, ['Y'])
    np.testing.assert_allclose(np.asarray(kraus_y[1]), np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    kraus_i = PauliError.compute_kraus_matrices(p, ['I'])
    np.testing.assert_allclose(np.asarray(kraus_i[1]), np.sqrt(p) * np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_error_validation_contracts_s4_5():
    """PauliError validation: invalid operators, p out of range, wire mismatch."""
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=[0])

def test_qsc_noobs_r2_qubit_channel_shape_and_trace_validation_s4_6():
    """QubitChannel rejects non-square, mismatched-shape, and non-trace-preserving Kraus lists."""
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        QubitChannel([np.zeros((2, 3))], wires=[0])
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=[0])
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        QubitChannel([0.5 * np.eye(2)], wires=[0])

def test_qsc_noobs_r2_qubit_channel_valid_complex_kraus_action_s4_7():
    """QubitChannel with valid complex Kraus operators reproduces the channel action."""
    gamma = 0.3
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.sqrt(gamma) * np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    K1 = K1 * np.exp(1j * np.pi / 4)
    ch = QubitChannel([K0, K1], wires=[0])
    kraus = ch.compute_kraus_matrices(*ch.data)
    assert len(kraus) == 2
    rho = _random_density_matrix(2, seed=11)
    out = _apply_kraus_s4(kraus, rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qubit_channel_flatten_roundtrip_s4_8():
    """QubitChannel._flatten preserves data and wires for reconstruction."""
    K0 = np.sqrt(0.7) * np.eye(2, dtype=complex)
    K1 = np.sqrt(0.3) * np.array([[0, 1], [1, 0]], dtype=complex)
    ch = QubitChannel([K0, K1], wires=[0])
    data, metadata = ch._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    np.testing.assert_allclose(np.asarray(data[0][0]), K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(data[0][1]), K1, rtol=1e-06, atol=1e-07)
    assert metadata[0] == ch.wires

def test_qsc_noobs_r2_amplitude_damping_kraus_and_action_s4_9():
    """AmplitudeDamping Kraus matrices and action on a complex state."""
    gamma = 0.4
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0 = np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
    np.testing.assert_allclose(np.asarray(kraus[0]), K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(kraus[1]), K1, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = _apply_kraus_s4(kraus, rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.2)

def test_qsc_noobs_r2_generalized_amplitude_damping_kraus_s4_10():
    """GeneralizedAmplitudeDamping Kraus matrices match textbook formulas."""
    gamma, p = (0.3, 0.25)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0 = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]])
    for K, E in zip(kraus, [K0, K1, K2, K3]):
        np.testing.assert_allclose(np.asarray(K), E, rtol=1e-06, atol=1e-07)
    comp = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_noobs_r2_bitflip_and_phaseflip_kraus_s4_11():
    """BitFlip and PhaseFlip Kraus matrices and completeness."""
    p = 0.3
    bf = BitFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(np.asarray(bf[0]), np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(bf[1]), np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    pf = PhaseFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(np.asarray(pf[0]), np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(pf[1]), np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    for kraus in (bf, pf):
        comp = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus))
        np.testing.assert_allclose(comp, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.1)

def test_qsc_noobs_r2_reset_error_kraus_and_validation_s4_12():
    """ResetError Kraus matrices and validation contracts."""
    p0, p1 = (0.2, 0.3)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0 = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1 = np.sqrt(p0) * np.array([[1, 0], [0, 0]])
    K2 = np.sqrt(p0) * np.array([[0, 1], [0, 0]])
    K3 = np.sqrt(p1) * np.array([[0, 0], [1, 0]])
    K4 = np.sqrt(p1) * np.array([[0, 0], [0, 1]])
    for K, E in zip(kraus, [K0, K1, K2, K3, K4]):
        np.testing.assert_allclose(np.asarray(K), E, rtol=1e-06, atol=1e-07)
    comp = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_noobs_r2_thermal_relaxation_small_and_large_t2_s4_13():
    """ThermalRelaxationError Kraus matrices for both t2 <= t1 and t2 > t1 branches."""
    pe, t1, t2, tg = (0.1, 10.0, 5.0, 1.0)
    kraus_small = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus_small) == 6
    comp_small = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus_small))
    np.testing.assert_allclose(comp_small, np.eye(2), rtol=1e-06, atol=1e-07)
    t2_large = 15.0
    kraus_large = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_large, tg)
    assert len(kraus_large) == 6
    comp_large = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus_large))
    np.testing.assert_allclose(comp_large, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, t1, t2, tg)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(pe, 0.0, t2, tg)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(pe, t1, 0.0, tg)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 3.0, tg)

def test_qsc_noobs_r2_qubit_channels_registry_complete_s4_14():
    """__qubit_channels__ contains all expected channel names."""
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

def test_qsc_noobs_r2_channel_covariance_under_unitary_s4_15():
    """Depolarizing channel is covariant under a generic complex unitary."""
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rho = _random_density_matrix(2, seed=21)
    U = _random_unitary(2, seed=22)
    lhs = _apply_kraus_s4(kraus, U @ rho @ U.conj().T)
    rhs = U @ _apply_kraus_s4(kraus, rho) @ U.conj().T
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s5(kraus, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out += K @ rho @ K.conj().T
    return out

def _choi_s5(kraus, d):
    """Choi matrix of a channel given its Kraus operators (d = input dim)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        vec = K.reshape(-1)
        choi += np.outer(vec, vec.conj())
    return choi

def _random_density_matrix_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_pauli_error_choi_hermitian_psd_s5_1():
    """PauliError Choi matrix is Hermitian PSD with trace equal to input dimension."""
    p = 0.4
    operators = ['X', 'Y', 'Z']
    kraus = PauliError.compute_kraus_matrices(p, operators)
    d = 2 ** len(operators)
    choi = _choi_s5(kraus, d)
    np.testing.assert_allclose(choi, choi.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(choi), float(d), rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(choi)
    assert np.all(eigvals >= -1e-07)
