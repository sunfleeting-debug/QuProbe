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
    return sum((K @ rho @ K.conj().T for K in ks))

def _choi(ks, d):
    """Choi matrix J = sum_ij |i><j| (x) E(|i><j|)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus(ks, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = out
    return J

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _phase_state():
    return np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)

def test_qsc_noobs_r1_amplitude_damping_kraus_exact_and_tp_s2_1():
    gamma = 0.37
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    K0_ref = np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    np.testing.assert_allclose(ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_amplitude_damping_action_on_complex_state_s2_2():
    gamma = 0.73
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    psi = _phase_state()
    rho = np.outer(psi, psi.conj())
    out = _apply_kraus(ks, rho)
    expected = np.array([[rho[0, 0] + gamma * rho[1, 1], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], (1 - gamma) * rho[1, 1]]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    assert abs(out[0, 1].imag) > 0.001

def test_qsc_noobs_r1_amplitude_damping_boundaries_and_errors_s2_3():
    ks0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(ks0[0], np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks0[1], np.zeros((2, 2)), atol=1e-07)
    ks1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(ks1[0], np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks1[1], np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.1)

def test_qsc_noobs_r1_amplitude_damping_choi_hermitian_psd_s2_4():
    ks = AmplitudeDamping.compute_kraus_matrices(0.41)
    J = _choi(ks, 2)
    np.testing.assert_allclose(J, J.conj().T, rtol=1e-06, atol=1e-07)
    ev = np.linalg.eigvalsh(J)
    assert ev.min() > -1e-07
    np.testing.assert_allclose(np.trace(J), 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_amp_damping_kraus_exact_s2_5():
    gamma, p = (0.37, 0.29)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    K0 = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    for got, ref in zip(ks, [K0, K1, K2, K3]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_amp_damping_fixed_point_s2_6():
    gamma, p = (0.6, 0.3)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    rho = _complex_rho(2, seed=11)
    out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(out[0, 1], np.sqrt(1 - gamma) * rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 0], np.sqrt(1 - gamma) * rho[1, 0], rtol=1e-06, atol=1e-07)
    p0 = rho[0, 0].real
    expected_p0 = (1 - gamma) * p0 + gamma * (1 - p)
    np.testing.assert_allclose(out[0, 0].real, expected_p0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_amp_damping_errors_s2_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.2)

def test_qsc_noobs_r1_phase_damping_kraus_and_action_s2_8():
    gamma = 0.42
    ks = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=3)
    out = _apply_kraus(ks, rho)
    expected = np.array([[rho[0, 0], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], rho[1, 1]]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.diag(out), np.diag(rho), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_noobs_r1_depolarizing_kraus_exact_complex_s2_9():
    p = 0.27
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * I, rtol=1e-06, atol=1e-07)
    for got, ref in zip(ks[1:], [X, Y, Z]):
        np.testing.assert_allclose(got, np.sqrt(p / 3) * ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(ks[2].imag)) > 0.001
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_shrinkage_on_complex_rho_s2_10():
    p = 0.31
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    rho = _complex_rho(2, seed=5)
    out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    for P in (X, Y, Z):
        tr_in = np.trace(P @ rho).real
        tr_out = np.trace(P @ out).real
        np.testing.assert_allclose(tr_out, (1 - 4 * p / 3) * tr_in, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bitflip_kraus_and_action_s2_11():
    p = 0.33
    ks = BitFlip.compute_kraus_matrices(p)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=13)
    out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(np.trace(Z @ out).real, (1 - 2 * p) * np.trace(Z @ rho).real, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.2)

def test_qsc_noobs_r1_phaseflip_kraus_and_action_s2_12():
    p = 0.44
    ks = PhaseFlip.compute_kraus_matrices(p)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=17)
    out = _apply_kraus(ks, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p * (Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 1], (1 - 2 * p) * rho[0, 1], rtol=1e-06, atol=1e-07)
    assert abs(out[0, 1].imag) > 0.001
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.5)

def test_qsc_noobs_r1_reset_error_kraus_exact_s2_13():
    p0, p1 = (0.21, 0.34)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[2], np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[3], np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[4], np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_action_and_errors_s2_14():
    p0, p1 = (0.15, 0.25)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    rho = _complex_rho(2, seed=21)
    out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(out[0, 0].real, (1 - p0 - p1) * rho[0, 0].real + p0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 1].real, (1 - p0 - p1) * rho[1, 1].real + p1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 1], (1 - p0 - p1) * rho[0, 1], rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.6)

def test_qsc_noobs_r1_pauli_error_single_qubit_y_phase_s2_15():
    p = 0.37
    ks = PauliError.compute_kraus_matrices(p, 'Y')
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(ks[1], np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(ks[1].imag)) > 0.001
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_two_qubit_kron_order_s2_16():
    p = 0.23
    ops = 'XY'
    ks = PauliError.compute_kraus_matrices(p, ops)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = np.sqrt(p) * np.kron(X, Y)
    np.testing.assert_allclose(ks[1], expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[0], np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_identity_and_three_qubit_s2_17():
    p = 0.19
    ks = PauliError.compute_kraus_matrices(p, 'I')
    np.testing.assert_allclose(ks[1], np.sqrt(p) * np.eye(2), rtol=1e-06, atol=1e-07)
    ops = 'XYZ'
    ks3 = PauliError.compute_kraus_matrices(p, ops)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(ks3[1], np.sqrt(p) * np.kron(X, np.kron(Y, Z)), rtol=1e-06, atol=1e-07)
    assert ks3[1].shape == (8, 8)

def test_qsc_noobs_r1_pauli_error_validation_and_hyperparams_s2_18():
    with pytest.raises(ValueError, match='need to be either of'):
        PauliError(['X', 'Q'], 0.1, wires=[0, 1])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=[0])
    op = PauliError(['X', 'Y'], 0.2, wires=[0, 1])
    assert op.hyperparameters['operators'] == ['X', 'Y']
    assert op.resource_params == {'operators': ['X', 'Y']}
    rebuilt = PauliError._unflatten(op.data, (op.wires, tuple(op.hyperparameters.items())))
    assert rebuilt.hyperparameters['operators'] == ['X', 'Y']
    np.testing.assert_allclose(rebuilt.data[0], op.data[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_validation_errors_s2_19():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([np.eye(2) * 0.5], wires=0)

def test_qsc_noobs_r1_thermal_relaxation_small_t2_exact_s2_20():
    pe, t1, t2, tg = (0.2, 2.0, 1.0, 0.5)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    refs = [np.sqrt(pid) * np.eye(2), np.sqrt(pz) * np.diag([1.0, -1.0]), np.sqrt(pr0) * np.array([[1, 0], [0, 0]]), np.sqrt(pr0) * np.array([[0, 1], [0, 0]]), np.sqrt(pr1) * np.array([[0, 0], [1, 0]]), np.sqrt(pr1) * np.array([[0, 0], [0, 1]])]
    for got, ref in zip(ks, refs):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_large_t2_tp_and_action_s2_21():
    pe, t1, t2, tg = (0.3, 1.0, 1.8, 0.4)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    s = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)
    J = _choi(ks, 2)
    np.testing.assert_allclose(J, J.conj().T, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh(J).min() > -1e-07
    np.testing.assert_allclose(np.trace(J), 2.0, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=51)
    out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_validation_errors_s2_22():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, -0.1)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, -1.0, 0.1)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

def test_qsc_noobs_r1_qubit_channels_registry_complete_s2_23():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected
    import pennylane.ops.channel as chmod
    for name in expected:
        cls = getattr(chmod, name)
        assert issubclass(cls, chmod.Channel)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _channel_action(kraus, rho):
    """Apply a Kraus channel to a density matrix: sum_i K_i rho K_i^dagger."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi_s3(kraus, d):
    """Choi matrix of a channel given Kraus operators (unnormalized convention)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        v = K.reshape(-1, order='F')
        choi = choi + np.outer(v, v.conj())
    return choi

def _complex_rho_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_depolarizing_kraus_exact_and_trace_preserving_s3_1():
    """Exact Kraus matrices for DepolarizingChannel against textbook formulas."""
    p = 0.37
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = [np.sqrt(1 - p) * I, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]
    for K, E in zip(ks, expected):
        np.testing.assert_allclose(np.asarray(K), E, rtol=1e-06, atol=1e-07)
    s = sum((np.asarray(K).conj().T @ np.asarray(K) for K in ks))
    np.testing.assert_allclose(s, I, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_depolarizing_channel_action_on_complex_rho_s3_2():
    """Depolarizing channel action matches analytic formula on complex rho."""
    p = 0.42
    rho = _complex_rho_s3(2, seed=7)
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    out = _channel_action(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_depolarizing_invalid_p_raises_s3_3():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_noobs_r2_pauli_error_y_operator_complex_kraus_s3_4():
    """PauliError with Y operator produces complex Kraus matrices (line 651 path)."""
    p = 0.25
    operators = ['X', 'Y']
    ks = PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    K0, K1 = [np.asarray(K) for K in ks]
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K1 = np.sqrt(p) * np.kron(X, Y)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    assert np.iscomplexobj(K1)
    s = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(s, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_error_single_y_and_odd_y_string_s3_5():
    """PauliError with odd number of Y factors (IY, XYX) matches kron reference."""
    p = 0.3
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ks = PauliError.compute_kraus_matrices(p, ['Y'])
    K0, K1 = [np.asarray(K) for K in ks]
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    ks3 = PauliError.compute_kraus_matrices(p, ['X', 'Y', 'X'])
    K0_3, K1_3 = [np.asarray(K) for K in ks3]
    np.testing.assert_allclose(K0_3, np.sqrt(1 - p) * np.eye(8), rtol=1e-06, atol=1e-07)
    expected = np.sqrt(p) * np.kron(np.kron(X, Y), X)
    np.testing.assert_allclose(K1_3, expected, rtol=1e-06, atol=1e-07)
    assert np.iscomplexobj(K1_3)

def test_qsc_noobs_r2_pauli_error_channel_action_on_complex_rho_s3_6():
    """PauliError channel action matches analytic formula on complex 2-qubit rho."""
    p = 0.2
    operators = ['X', 'Y']
    rho = _complex_rho_s3(4, seed=13)
    ks = PauliError.compute_kraus_matrices(p, operators)
    out = _channel_action(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(X, Y)
    expected = (1 - p) * rho + p * (P @ rho @ P.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_error_no_y_real_kraus_s3_7():
    """PauliError without Y keeps real Kraus matrices."""
    p = 0.15
    ks = PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    K0, K1 = [np.asarray(K) for K in ks]
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.kron(X, Z), rtol=1e-06, atol=1e-07)
    assert not np.iscomplexobj(K1)

def test_qsc_noobs_r2_pauli_error_invalid_operator_and_p_s3_8():
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(['X', 'Y'], 0.1, wires=[0])

def test_qsc_noobs_r2_qubit_channel_non_2d_kraus_raises_s3_9():
    """QubitChannel rejects Kraus matrices that are not 2D (line 768)."""
    K_bad = np.zeros((2, 2, 1), dtype=complex)
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel([K_bad], wires=[0])

def test_qsc_noobs_r2_qubit_channel_non_square_raises_s3_10():
    K_bad = np.zeros((2, 3), dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([K_bad], wires=[0])

def test_qsc_noobs_r2_qubit_channel_mismatched_shapes_raises_s3_11():
    K1 = np.eye(2, dtype=complex)
    K2 = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([K1, K2], wires=[0])

def test_qsc_noobs_r2_qubit_channel_non_trace_preserving_raises_s3_12():
    K = 2.0 * np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='Only trace preserving channels'):
        QubitChannel([K], wires=[0])

def test_qsc_noobs_r2_qubit_channel_valid_complex_kraus_action_s3_13():
    """QubitChannel with generic complex Kraus ops reproduces channel action."""
    rng = np.random.default_rng(21)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=[0])
    ks = ch.compute_kraus_matrices(*ch.data)
    assert len(ks) == 1
    np.testing.assert_allclose(np.asarray(ks[0]), U, rtol=1e-06, atol=1e-07)
    rho = _complex_rho_s3(2, seed=23)
    out = _channel_action(ks, rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qubit_channel_flatten_roundtrip_s3_14():
    """QubitChannel._flatten preserves data and wires."""
    K1 = np.eye(2, dtype=complex) / np.sqrt(2)
    K2 = np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2)
    ch = QubitChannel([K1, K2], wires=[0])
    data, metadata = ch._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    np.testing.assert_allclose(np.asarray(data[0][0]), K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(data[0][1]), K2, rtol=1e-06, atol=1e-07)
    assert metadata[0] == ch.wires

def test_qsc_noobs_r2_amplitude_damping_kraus_and_action_s3_15():
    gamma = 0.3
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = [np.asarray(K) for K in ks]
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho_s3(2, seed=31)
    out = _channel_action(ks, rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_generalized_amplitude_damping_kraus_s3_16():
    gamma, p = (0.4, 0.25)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    s = sum((np.asarray(K).conj().T @ np.asarray(K) for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho_s3(2, seed=37)
    out = _channel_action(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phase_damping_kraus_s3_17():
    gamma = 0.5
    ks = PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = [np.asarray(K) for K in ks]
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    s = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_bitflip_and_phaseflip_kraus_s3_18():
    p = 0.2
    ks_bf = BitFlip.compute_kraus_matrices(p)
    K0, K1 = [np.asarray(K) for K in ks_bf]
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    ks_pf = PhaseFlip.compute_kraus_matrices(p)
    K0p, K1p = [np.asarray(K) for K in ks_pf]
    np.testing.assert_allclose(K0p, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1p, np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_reset_error_kraus_s3_19():
    p0, p1 = (0.2, 0.3)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    s = sum((np.asarray(K).conj().T @ np.asarray(K) for K in ks))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho_s3(2, seed=41)
    out = _channel_action(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_thermal_relaxation_small_and_large_t2_s3_20():
    ks_small = ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, 0.2)
    assert len(ks_small) == 6
    s = sum((np.asarray(K).conj().T @ np.asarray(K) for K in ks_small))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)
    ks_large = ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.5, 0.2)
    assert len(ks_large) == 6
    s2 = sum((np.asarray(K).conj().T @ np.asarray(K) for K in ks_large))
    np.testing.assert_allclose(s2, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_thermal_relaxation_invalid_params_s3_21():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 0.5, 0.2)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, -0.1)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 0.5, 0.2)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.0, 0.2)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.2)

def test_qsc_noobs_r2_qubit_channels_registry_complete_s3_22():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected
