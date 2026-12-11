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

def _choi(kraus_list):
    d = kraus_list[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_list:
        v = K.reshape(-1)
        choi += np.outer(v, v.conj())
    return choi

def _apply(kraus_list, rho):
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus_list:
        out += K @ rho @ K.conj().T
    return out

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

def test_fceg_r1_amplitude_damping_choi_and_action_s2_1():
    rho = _complex_rho(2, seed=1)
    gamma = 0.37
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert np.allclose(sum((K.conj().T @ K for K in ks)), np.eye(2), atol=1e-07)
    K0 = np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(_apply(ks, rho), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_choi(ks), _choi([K0, K1]), rtol=1e-06, atol=1e-07)

def test_fceg_r1_generalized_amplitude_damping_choi_s2_2():
    rho = _complex_rho(2, seed=2)
    gamma, p = (0.4, 0.3)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    assert np.allclose(sum((K.conj().T @ K for K in ks)), np.eye(2), atol=1e-07)
    K0 = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    np.testing.assert_allclose(_choi(ks), _choi([K0, K1, K2, K3]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_apply(ks, rho), _apply([K0, K1, K2, K3], rho), rtol=1e-06, atol=1e-07)

def test_fceg_r1_depolarizing_choi_and_uniform_contraction_s2_3():
    rho = _complex_rho(2, seed=4)
    p = 0.5
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    assert np.allclose(sum((K.conj().T @ K for K in ks)), np.eye(2), atol=1e-07)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    K0 = np.sqrt(1 - p) * I
    K1 = np.sqrt(p / 3) * X
    K2 = np.sqrt(p / 3) * Y
    K3 = np.sqrt(p / 3) * Z
    np.testing.assert_allclose(_choi(ks), _choi([K0, K1, K2, K3]), rtol=1e-06, atol=1e-07)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(_apply(ks, rho), expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_bitflip_phaseflip_choi_s2_4():
    rho = _complex_rho(2, seed=5)
    p = 0.25
    ks_bf = BitFlip.compute_kraus_matrices(p)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(_choi(ks_bf), _choi([np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * X]), rtol=1e-06, atol=1e-07)
    ks_pf = PhaseFlip.compute_kraus_matrices(p)
    Z = np.diag([1.0, -1.0]).astype(complex)
    np.testing.assert_allclose(_choi(ks_pf), _choi([np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * Z]), rtol=1e-06, atol=1e-07)
    expected_bf = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(_apply(ks_bf, rho), expected_bf, rtol=1e-06, atol=1e-07)

def test_fceg_r1_reset_error_choi_and_trace_s2_5():
    rho = _complex_rho(2, seed=6)
    p0, p1 = (0.2, 0.15)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    assert np.allclose(sum((K.conj().T @ K for K in ks)), np.eye(2), atol=1e-07)
    K0 = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1 = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=complex)
    K3 = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=complex)
    K4 = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(_choi(ks), _choi([K0, K1, K2, K3, K4]), rtol=1e-06, atol=1e-07)
    out = _apply(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_pauli_error_odd_y_string_s2_6():
    p = 0.3
    operators = 'IY'
    ks = PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    I2 = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_op = np.kron(I2, Y)
    K0 = np.sqrt(1 - p) * np.eye(4, dtype=complex)
    K1 = np.sqrt(p) * expected_op
    np.testing.assert_allclose(_choi(ks), _choi([K0, K1]), rtol=1e-06, atol=1e-07)
    assert np.allclose(sum((K.conj().T @ K for K in ks)), np.eye(4), atol=1e-07)

def test_fceg_r1_thermal_relaxation_small_t2_choi_s2_7():
    rho = _complex_rho(2, seed=13)
    pe, t1, t2, tg = (0.2, 1.0, 0.5, 0.3)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    assert np.allclose(sum((K.conj().T @ K for K in ks)), np.eye(2), atol=1e-07)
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
    np.testing.assert_allclose(_choi(ks), _choi([K0, K1, K2, K3, K4, K5]), rtol=1e-06, atol=1e-07)
    out = _apply(ks, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError

def _kraus_action(ks, rho):
    return sum((K @ rho @ K.conj().T for K in ks))

def _choi_s3(ks, d):
    """Choi matrix in the convention sum_ij |i><j| ⊗ E(|i><j|)."""
    C = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            C += np.kron(Eij, _kraus_action(ks, Eij))
    return C

def test_fceg_r2_amplitude_damping_boundaries_s3_1():
    """gamma=0 -> identity; gamma=1 -> |0><0| on both |0> and |1>."""
    ks0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    rho = np.array([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, 0.7]], dtype=complex)
    np.testing.assert_allclose(_kraus_action(ks0, rho), rho, rtol=1e-06, atol=1e-07)
    ks1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    out1 = _kraus_action(ks1, np.array([[0, 0], [0, 1]], dtype=complex))
    np.testing.assert_allclose(out1, np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_fceg_r2_phase_damping_boundaries_s3_2():
    """gamma=0 -> identity; gamma=1 -> diagonal (dephasing)."""
    rho = np.array([[0.4, 0.3 + 0.2j], [0.3 - 0.2j, 0.6]], dtype=complex)
    ks0 = PhaseDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(_kraus_action(ks0, rho), rho, rtol=1e-06, atol=1e-07)
    ks1 = PhaseDamping.compute_kraus_matrices(1.0)
    out1 = _kraus_action(ks1, rho)
    expected = np.diag(np.diag(rho))
    np.testing.assert_allclose(out1, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r2_bitflip_phaseflip_p1_are_pauli_s3_3():
    """At p=1, BitFlip -> X rho X, PhaseFlip -> Z rho Z."""
    rho = np.array([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, 0.7]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    out_bf = _kraus_action(BitFlip.compute_kraus_matrices(1.0), rho)
    np.testing.assert_allclose(out_bf, X @ rho @ X, rtol=1e-06, atol=1e-07)
    out_pf = _kraus_action(PhaseFlip.compute_kraus_matrices(1.0), rho)
    np.testing.assert_allclose(out_pf, Z @ rho @ Z, rtol=1e-06, atol=1e-07)

def test_fceg_r2_pauli_error_asymmetric_two_qubit_s3_4():
    """PauliError with asymmetric operator string 'XY' vs 'YX' must differ."""
    p = 0.37
    ks_xy = PauliError.compute_kraus_matrices(p, 'XY')
    ks_yx = PauliError.compute_kraus_matrices(p, 'YX')
    for ks in (ks_xy, ks_yx):
        s = sum((K.conj().T @ K for K in ks))
        np.testing.assert_allclose(s, np.eye(4), rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_xy = np.sqrt(p) * np.kron(X, Y)
    np.testing.assert_allclose(ks_xy[1], expected_xy, rtol=1e-06, atol=1e-07)
    expected_yx = np.sqrt(p) * np.kron(Y, X)
    np.testing.assert_allclose(ks_yx[1], expected_yx, rtol=1e-06, atol=1e-07)
    assert not np.allclose(ks_xy[1], ks_yx[1])

def test_fceg_r2_qubit_channel_rejects_non_trace_preserving_s3_5():
    """QubitChannel must raise ValueError for non-trace-preserving Kraus sets."""
    K0 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    K1 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0, K1], wires=0)

def test_fceg_r2_thermal_relaxation_branch_trace_preservation_s3_6():
    """Both t2 <= t1 and t2 > t1 branches must yield trace-preserving Kraus sets."""
    ks_small = ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 0.5, 0.1)
    s_small = sum((K.conj().T @ K for K in ks_small))
    np.testing.assert_allclose(s_small, np.eye(2), rtol=1e-06, atol=1e-07)
    ks_large = ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 1.5, 0.1)
    s_large = sum((K.conj().T @ K for K in ks_large))
    np.testing.assert_allclose(s_large, np.eye(2), rtol=1e-06, atol=1e-07)

def test_fceg_r2_thermal_relaxation_invalid_contracts_s3_7():
    """Documented exception contracts for ThermalRelaxationError."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 0.5, 0.1)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 0.5, -0.1)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 0.0, 0.5, 0.1)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 0.0, 0.1)
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 2.5, 0.1)

def test_fceg_r2_reset_error_boundaries_and_contract_s3_8():
    """ResetError p0=p1=0 -> identity; p0+p1=1 -> full reset; invalid -> ValueError."""
    rho = np.array([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, 0.7]], dtype=complex)
    ks0 = ResetError.compute_kraus_matrices(0.0, 0.0)
    np.testing.assert_allclose(_kraus_action(ks0, rho), rho, rtol=1e-06, atol=1e-07)
    ks1 = ResetError.compute_kraus_matrices(1.0, 0.0)
    out1 = _kraus_action(ks1, rho)
    np.testing.assert_allclose(out1, np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    ks2 = ResetError.compute_kraus_matrices(0.0, 1.0)
    out2 = _kraus_action(ks2, rho)
    np.testing.assert_allclose(out2, np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.0)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError

def _kraus_action_s4(ks, rho):
    return sum((K @ rho @ K.conj().T for K in ks))

def _choi_s4(ks, d):
    """Choi matrix in convention C = sum_ij |i><j| ⊗ E(|i><j|)."""
    C = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            C += np.kron(Eij, _kraus_action_s4(ks, Eij))
    return C

def _apply_choi(C, rho, d):
    """E(rho)[k,l] = sum_ij rho[i,j] C[i,k,j,l]."""
    return np.einsum('ikjl,ij->kl', C.reshape(d, d, d, d), rho)

def test_fceg_r2_choi_matches_kraus_action_amplitude_damping_s4_1():
    """Choi matrix built from Kraus ops must reproduce the channel action."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    gamma = 0.37
    ks = AmplitudeDamping.compute_kraus_matrices(gamma)
    C = _choi_s4(ks, 2)
    out_choi = _apply_choi(C, rho, 2)
    out_kraus = _kraus_action_s4(ks, rho)
    np.testing.assert_allclose(out_choi, out_kraus, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out_kraus), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_choi_matches_kraus_action_depolarizing_s4_2():
    """Differential cross-check for DepolarizingChannel via Choi."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    p = 0.73
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    C = _choi_s4(ks, 2)
    out_choi = _apply_choi(C, rho, 2)
    out_kraus = _kraus_action_s4(ks, rho)
    np.testing.assert_allclose(out_choi, out_kraus, rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out_kraus, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r2_qubit_channel_choi_consistency_s4_3():
    """QubitChannel Kraus action must match Choi-based action."""
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    q = 0.4
    K0 = np.sqrt(1 - q) * np.eye(2, dtype=complex)
    K1 = np.sqrt(q) * U
    ch = QubitChannel([K0, K1], wires=0)
    ks = ch.compute_kraus_matrices(K0, K1)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    out_kraus = _kraus_action_s4(ks, rho)
    C = _choi_s4(ks, 2)
    out_choi = _apply_choi(C, rho, 2)
    np.testing.assert_allclose(out_choi, out_kraus, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out_kraus), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_gad_reduces_to_amplitude_damping_at_p0_s4_4():
    """GAD(gamma, p=0) action must equal AmplitudeDamping(gamma) action."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    gamma = 0.42
    ks_gad = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.0)
    ks_ad = AmplitudeDamping.compute_kraus_matrices(gamma)
    out_gad = _kraus_action_s4(ks_gad, rho)
    out_ad = _kraus_action_s4(ks_ad, rho)
    np.testing.assert_allclose(out_gad, out_ad, rtol=1e-06, atol=1e-07)
    ks_gad1 = GeneralizedAmplitudeDamping.compute_kraus_matrices(1.0, 1.0)
    out_gad1 = _kraus_action_s4(ks_gad1, rho)
    np.testing.assert_allclose(np.trace(out_gad1), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out_gad1 @ out_gad1), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out_gad1, out_gad1.conj().T, rtol=1e-06, atol=1e-07)
    evals = np.linalg.eigvalsh(out_gad1)
    assert np.min(evals) > -1e-07
    np.testing.assert_allclose(out_gad1[0, 1], 0.0, atol=1e-07)
    np.testing.assert_allclose(out_gad1[1, 0], 0.0, atol=1e-07)
