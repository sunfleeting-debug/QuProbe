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

def _apply_kraus(K_list, rho):
    out = np.zeros_like(rho, dtype=complex)
    for K in K_list:
        out = out + K @ rho @ K.conj().T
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

def test_g2_r1_amplitude_damping_complex_rho_exact_s2_1():
    gamma = 0.37
    K = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(K) == 2
    K0_ref = np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    np.testing.assert_allclose(K[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K[1], K1_ref, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=11)
    out = _apply_kraus(K, rho)
    ref = _apply_kraus([K0_ref, K1_ref], rho)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(out) - 1.0) < 1e-09
    assert abs(out[0, 1].imag) > 1e-06 or abs(out[1, 0].imag) > 1e-06

def test_g2_r1_generalized_amplitude_damping_exact_s2_2():
    gamma, p = (0.42, 0.31)
    K = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(K) == 4
    K0_ref = np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2_ref = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0])
    K3_ref = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    for got, ref in zip(K, [K0_ref, K1_ref, K2_ref, K3_ref]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=13)
    out = _apply_kraus(K, rho)
    ref = _apply_kraus([K0_ref, K1_ref, K2_ref, K3_ref], rho)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(out) - 1.0) < 1e-09

def test_g2_r1_phase_damping_complex_rho_s2_3():
    gamma = 0.6
    K = PhaseDamping.compute_kraus_matrices(gamma)
    K0_ref = np.diag([1.0, np.sqrt(1 - gamma)])
    K1_ref = np.diag([0.0, np.sqrt(gamma)])
    np.testing.assert_allclose(K[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K[1], K1_ref, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=17)
    out = _apply_kraus(K, rho)
    np.testing.assert_allclose(out[0, 1], np.sqrt(1 - gamma) * rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 0], np.sqrt(1 - gamma) * rho[1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.diag(out), np.diag(rho), rtol=1e-06, atol=1e-07)

def test_g2_r1_depolarizing_complex_kraus_s2_4():
    p = 0.27
    K = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(K) == 4
    K0_ref = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1_ref = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2_ref = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3_ref = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    for got, ref in zip(K, [K0_ref, K1_ref, K2_ref, K3_ref]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=19)
    out = _apply_kraus(K, rho)
    ref = _apply_kraus([K0_ref, K1_ref, K2_ref, K3_ref], rho)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 1], (1 - 4 * p / 3) * rho[0, 1], rtol=1e-06, atol=1e-07)

def test_g2_r1_bitflip_phaseflip_complex_rho_s2_5():
    p = 0.23
    Kb = BitFlip.compute_kraus_matrices(p)
    Kp = PhaseFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(Kb[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Kb[1], np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Kp[0], np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Kp[1], np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=23)
    out_b = _apply_kraus(Kb, rho)
    out_p = _apply_kraus(Kp, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    ref_b = (1 - p) * rho + p * X @ rho @ X
    np.testing.assert_allclose(out_b, ref_b, rtol=1e-06, atol=1e-07)
    Z = np.diag([1, -1]).astype(complex)
    ref_p = (1 - p) * rho + p * Z @ rho @ Z
    np.testing.assert_allclose(out_p, ref_p, rtol=1e-06, atol=1e-07)

def test_g2_r1_reset_error_exact_s2_6():
    p0, p1 = (0.2, 0.15)
    K = ResetError.compute_kraus_matrices(p0, p1)
    assert len(K) == 5
    K0_ref = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1_ref = np.sqrt(p0) * np.array([[1, 0], [0, 0]])
    K2_ref = np.sqrt(p0) * np.array([[0, 1], [0, 0]])
    K3_ref = np.sqrt(p1) * np.array([[0, 0], [1, 0]])
    K4_ref = np.sqrt(p1) * np.array([[0, 0], [0, 1]])
    for got, ref in zip(K, [K0_ref, K1_ref, K2_ref, K3_ref, K4_ref]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=29)
    out = _apply_kraus(K, rho)
    ref = _apply_kraus([K0_ref, K1_ref, K2_ref, K3_ref, K4_ref], rho)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(out) - 1.0) < 1e-09

def test_g2_r1_pauli_error_odd_y_complex_s2_7():
    p = 0.3
    K = PauliError.compute_kraus_matrices(p, 'IY')
    assert len(K) == 2
    I2 = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    K0_ref = np.sqrt(1 - p) * np.eye(4, dtype=complex)
    K1_ref = np.sqrt(p) * np.kron(I2, Y)
    np.testing.assert_allclose(K[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K[1], K1_ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K[1].imag)) > 1e-06
    K_even = PauliError.compute_kraus_matrices(p, 'XYX')
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    K1_even_ref = np.sqrt(p) * np.kron(np.kron(X, Y), X)
    np.testing.assert_allclose(K_even[1], K1_even_ref, rtol=1e-06, atol=1e-07)

def test_g2_r1_qubit_channel_roundtrip_inverse_s2_8():
    U = _complex_unitary(2, seed=43)
    ch_fwd = QubitChannel([U], wires=0)
    ch_inv = QubitChannel([U.conj().T], wires=0)
    K_fwd = ch_fwd.compute_kraus_matrices(*ch_fwd.data)
    K_inv = ch_inv.compute_kraus_matrices(*ch_inv.data)
    rho = _complex_rho(2, seed=47)
    evolved = _apply_kraus(K_fwd, rho)
    recovered = _apply_kraus(K_inv, evolved)
    np.testing.assert_allclose(recovered, rho, rtol=1e-06, atol=1e-07)

def test_g2_r1_thermal_relaxation_small_t2_exact_s2_9():
    pe, t1, t2, tg = (0.25, 1.0, 0.5, 0.3)
    K = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(K) == 6
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    K0_ref = np.sqrt(pid) * np.eye(2)
    K1_ref = np.sqrt(pz) * np.array([[1, 0], [0, -1]])
    K2_ref = np.sqrt(pr0) * np.array([[1, 0], [0, 0]])
    K3_ref = np.sqrt(pr0) * np.array([[0, 1], [0, 0]])
    K4_ref = np.sqrt(pr1) * np.array([[0, 0], [1, 0]])
    K5_ref = np.sqrt(pr1) * np.array([[0, 0], [0, 1]])
    for got, ref in zip(K, [K0_ref, K1_ref, K2_ref, K3_ref, K4_ref, K5_ref]):
        np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=53)
    out = _apply_kraus(K, rho)
    ref = _apply_kraus([K0_ref, K1_ref, K2_ref, K3_ref, K4_ref, K5_ref], rho)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(out) - 1.0) < 1e-09

def test_g2_r1_qubit_channel_trace_preserving_contract_s2_10():
    bad = np.array([[1.0, 0.0], [0.0, 0.5]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([bad], wires=0)
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.5)]], dtype=complex)
    K1 = np.array([[0.0, 0.0], [0.0, np.sqrt(0.5)]], dtype=complex)
    ch = QubitChannel([K0, K1], wires=0)
    K = ch.compute_kraus_matrices(*ch.data)
    np.testing.assert_allclose(K[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K[1], K1, rtol=1e-06, atol=1e-07)
    s = K[0].conj().T @ K[0] + K[1].conj().T @ K[1]
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def _apply_kraus_s3(K_list, rho):
    out = np.zeros_like(rho, dtype=complex)
    for K in K_list:
        out = out + K @ rho @ K.conj().T
    return out

def _random_rho(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_g2_r2_amplitude_damping_boundary_and_trace_preservation_s3_1():
    K0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    K1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    rho = _random_rho(2, seed=1)
    out0 = _apply_kraus_s3(K0, rho)
    out1 = _apply_kraus_s3(K1, rho)
    np.testing.assert_allclose(out0, rho, rtol=1e-06, atol=1e-07)
    expected1 = np.array([[rho[0, 0] + rho[1, 1], 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(out1, expected1, rtol=1e-06, atol=1e-07)
    Kmid = AmplitudeDamping.compute_kraus_matrices(0.37)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(Kmid, rho)), 1.0, rtol=1e-06, atol=1e-07)

def test_g2_r2_generalized_amplitude_damping_p_swap_symmetry_s3_2():
    gamma = 0.4
    p = 0.3
    K = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    Kswap = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 1 - p)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    rho = _random_rho(2, seed=2)
    out = _apply_kraus_s3(K, rho)
    out_swap = X @ _apply_kraus_s3(Kswap, X @ rho @ X) @ X
    np.testing.assert_allclose(out, out_swap, rtol=1e-06, atol=1e-07)

def test_g2_r2_bitflip_phaseflip_commute_and_compose_s3_3():
    p = 0.3
    rho = _random_rho(2, seed=4)
    Kb = BitFlip.compute_kraus_matrices(p)
    Kp = PhaseFlip.compute_kraus_matrices(p)
    out_b = _apply_kraus_s3(Kb, rho)
    out_p = _apply_kraus_s3(Kp, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.diag([1, -1]).astype(complex)
    np.testing.assert_allclose(out_b, (1 - p) * rho + p * X @ rho @ X, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out_p, (1 - p) * rho + p * Z @ rho @ Z, rtol=1e-06, atol=1e-07)

def test_g2_r2_reseterror_boundary_and_trace_s3_4():
    rho = _random_rho(2, seed=5)
    K_id = ResetError.compute_kraus_matrices(0.0, 0.0)
    np.testing.assert_allclose(_apply_kraus_s3(K_id, rho), rho, rtol=1e-06, atol=1e-07)
    K0 = ResetError.compute_kraus_matrices(1.0, 0.0)
    out0 = _apply_kraus_s3(K0, rho)
    np.testing.assert_allclose(out0, np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    K1 = ResetError.compute_kraus_matrices(0.0, 1.0)
    out1 = _apply_kraus_s3(K1, rho)
    np.testing.assert_allclose(out1, np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    Kmid = ResetError.compute_kraus_matrices(0.2, 0.3)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(Kmid, rho)), 1.0, rtol=1e-06, atol=1e-07)

def test_g2_r2_pauli_error_odd_y_phase_and_kron_structure_s3_5():
    p = 0.25
    K = PauliError.compute_kraus_matrices(p, ['I', 'Y'])
    K0, K1 = K
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    expected_K1 = np.sqrt(p) * np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]]))
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    K_even = PauliError.compute_kraus_matrices(p, ['Y', 'Y'])
    np.testing.assert_allclose(np.imag(K_even[1]), np.zeros((4, 4)), atol=1e-07)
    rho = _random_rho(4, seed=6)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(K, rho)), 1.0, rtol=1e-06, atol=1e-07)

def test_g2_r2_qubitchannel_roundtrip_and_trace_preservation_s3_6():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=0)
    K = ch.compute_kraus_matrices(U)
    np.testing.assert_allclose(K[0], U, rtol=1e-06, atol=1e-07)
    rho = _random_rho(2, seed=8)
    out = _apply_kraus_s3(K, rho)
    np.testing.assert_allclose(out, U @ rho @ U.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    data, meta = ch._flatten()
    assert len(data) == 1
    np.testing.assert_allclose(data[0][0], U, rtol=1e-06, atol=1e-07)

def test_g2_r2_thermal_relaxation_branches_and_boundaries_s3_7():
    rho = _random_rho(2, seed=9)
    K_small = ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 0.5, 0.0)
    K_large = ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 2.0, 0.0)
    np.testing.assert_allclose(_apply_kraus_s3(K_small, rho), rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_apply_kraus_s3(K_large, rho), rho, rtol=1e-06, atol=1e-07)
    K_small2 = ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 0.5, 0.2)
    K_large2 = ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 2.0, 0.2)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(K_small2, rho)), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(_apply_kraus_s3(K_large2, rho)), 1.0, rtol=1e-06, atol=1e-07)
