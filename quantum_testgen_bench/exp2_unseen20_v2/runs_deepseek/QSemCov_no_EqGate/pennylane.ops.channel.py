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

def test_qsc_r1_aic_qubitchannel_conj_nonidentity_s2_1():
    """K_arr.conj() must be non-trivial: use a complex non-symmetric Kraus set.

    Build a trace-preserving channel whose Kraus matrices are complex and
    non-symmetric so that K_arr.conj() != K_arr.  Verify the channel is
    accepted (trace-preserving) and that the Choi state matches the explicit
    sum of outer products.
    """
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert not np.allclose(U, U.conj())
    assert not np.allclose(U, U.T)
    ch = QubitChannel([U], wires=0)
    ks = ch.compute_kraus_matrices(U)
    assert len(ks) == 1
    np.testing.assert_allclose(ks[0], U, rtol=1e-06, atol=1e-07)
    K_arr = np.array([U])
    Kraus_sum = np.einsum('ajk,ajl->kl', K_arr.conj(), K_arr)
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-06, atol=1e-07)
    p = 0.37
    V = U
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * V
    ch2 = QubitChannel([K0, K1], wires=0)
    ks2 = ch2.compute_kraus_matrices(K0, K1)
    np.testing.assert_allclose(ks2[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks2[1], K1, rtol=1e-06, atol=1e-07)
    K_arr2 = np.array([K0, K1])
    Kraus_sum2 = np.einsum('ajk,ajl->kl', K_arr2.conj(), K_arr2)
    np.testing.assert_allclose(Kraus_sum2, np.eye(2), rtol=1e-06, atol=1e-07)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    out = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    assert not np.allclose(out, rho)

def test_qsc_r1_aic_qubitchannel_conj_rejects_non_tp_s2_2():
    """A non-trace-preserving complex Kraus set must raise ValueError."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([2.0 * U], wires=0)

def test_qsc_r1_pcv_paulierror_complex_phase_s2_3():
    """L649 `p = (1 + 0j) * p` must produce a non-zero imaginary part.

    Use a fractional p and an operator string containing 'Y' so the branch
    is taken.  Verify the resulting Kraus matrices are complex and that the
    imaginary part is quantitatively correct.
    """
    p = 0.37
    operators = 'Y'
    ks = PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.1
    np.testing.assert_allclose(K1[0, 1], -1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1[1, 0], 1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pcv_paulierror_multiqubit_y_s2_4():
    """Multi-qubit PauliError with Y in the string: complex phases verified."""
    p = 0.23
    operators = 'XY'
    ks = PauliError.compute_kraus_matrices(p, operators)
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    expected = np.sqrt(p) * np.kron(X, Y)
    np.testing.assert_allclose(K1, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.1
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pcv_paulierror_no_y_real_s2_5():
    """Without Y, the Kraus matrices should be real (no forced complex cast)."""
    p = 0.41
    ks = PauliError.compute_kraus_matrices(p, 'XZ')
    K0, K1 = ks
    assert np.max(np.abs(K1.imag)) == 0.0
    X = np.array([[0, 1], [1, 0]])
    Z = np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(K1, np.sqrt(p) * np.kron(X, Z), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_kraus_s2_6():
    gamma = 0.37
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_invalid_s2_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_generalized_amplitude_damping_kraus_s2_8():
    gamma, p = (0.3, 0.6)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    K0, K1, K2, K3 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_invalid_s2_9():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r1_phase_damping_kraus_s2_10():
    gamma = 0.42
    K0, K1 = PhaseDamping.compute_kraus_matrices(gamma)
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_invalid_s2_11():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.1)

def test_qsc_r1_depolarizing_kraus_s2_12():
    p = 0.33
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    K0, K1, K2, K3 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_invalid_s2_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

def test_qsc_r1_bitflip_kraus_s2_14():
    p = 0.27
    K0, K1 = BitFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_bitflip_invalid_s2_15():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.2)

def test_qsc_r1_phaseflip_kraus_s2_16():
    p = 0.19
    K0, K1 = PhaseFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseflip_invalid_s2_17():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(2.0)

def test_qsc_r1_reseterror_kraus_s2_18():
    p0, p1 = (0.2, 0.3)
    ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    K0, K1, K2, K3, K4 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_reseterror_invalid_s2_19():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, 1.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r1_paulierror_constructor_validation_s2_20():
    with pytest.raises(ValueError, match='need to be either of'):
        PauliError('A', 0.1, wires=0)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError('X', 1.5, wires=0)
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError('XY', 0.1, wires=0)

def test_qsc_r1_paulierror_resource_params_s2_21():
    pe = PauliError('XY', 0.1, wires=[0, 1])
    assert pe.resource_params == {'operators': 'XY'}
    assert pe.hyperparameters['operators'] == 'XY'

def test_qsc_r1_paulierror_unflatten_roundtrip_s2_22():
    pe = PauliError('XZ', 0.25, wires=[0, 1])
    data, metadata = pe._flatten()
    pe2 = PauliError._unflatten(data, metadata)
    assert pe2.hyperparameters['operators'] == 'XZ'
    assert pe2.wires == pe.wires
    np.testing.assert_allclose(pe2.data[0], pe.data[0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubitchannel_flatten_roundtrip_s2_23():
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=0)
    data, metadata = ch._flatten()
    assert len(data) == 1
    assert len(data[0]) == 1
    np.testing.assert_allclose(data[0][0], U, rtol=1e-06, atol=1e-07)
    assert metadata[0] == ch.wires

def test_qsc_r1_qubitchannel_shape_validation_s2_24():
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel([np.zeros((2, 2, 2))], wires=0)

def test_qsc_r1_thermal_relaxation_small_t2_s2_25():
    pe, t1, t2, tg = (0.3, 10.0, 5.0, 1.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    total = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    np.testing.assert_allclose(ks[0], np.sqrt(pid) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(pz) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s2_26():
    pe, t1, t2, tg = (0.2, 5.0, 8.0, 1.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    total = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[4], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[5], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_invalid_s2_27():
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

def test_qsc_r1_qubit_channels_set_s2_28():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

def test_qsc_r1_channel_instances_construct_s2_29():
    """Construct each channel instance and verify basic attributes."""
    ad = AmplitudeDamping(0.1, wires=0)
    assert ad.num_params == 1
    assert ad.num_wires == 1
    gad = GeneralizedAmplitudeDamping(0.1, 0.2, wires=0)
    assert gad.num_params == 2
    pd = PhaseDamping(0.1, wires=0)
    assert pd.num_params == 1
    dc = DepolarizingChannel(0.1, wires=0)
    assert dc.num_params == 1
    bf = BitFlip(0.1, wires=0)
    assert bf.num_params == 1
    pf = PhaseFlip(0.1, wires=0)
    assert pf.num_params == 1
    re = ResetError(0.1, 0.2, wires=0)
    assert re.num_params == 2
    pe = PauliError('X', 0.1, wires=0)
    assert pe.num_params == 1
    qc = QubitChannel([np.eye(2)], wires=0)
    assert qc.grad_method is None
    tre = ThermalRelaxationError(0.1, 10.0, 5.0, 1.0, wires=0)
    assert tre.num_params == 4

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import PauliError, QubitChannel

def test_qsc_r1_close_paulierror_complex_p_imaginary_phase_s3_1():
    """PCV-COLLAPSED L649: `p = (1 + 0j) * p` must produce nonzero imaginary
    phase in the Kraus matrices when 'Y' is in operators. Verify quantitatively
    that K1 has a nonzero imaginary component and matches the analytic value."""
    p = 0.37
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1
    np.testing.assert_allclose(np.real(K1), np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_multi_qubit_Y_s3_2():
    """PCV-COLLAPSED L649 with multi-qubit operators containing 'Y'.
    Verify the full Kronecker product has the correct complex structure."""
    p = 0.25
    operators = ['X', 'Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.kron(X, Y)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_identity_only_s3_3():
    """PCV-COLLAPSED L649: when operators contain only 'I' (no 'Y'), the
    branch is NOT taken, so K1 should be purely real. This contrasts with
    the 'Y' case and confirms the branch condition is meaningful."""
    p = 0.4
    operators = ['I']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.imag(K1), np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_Z_operator_s3_4():
    """PCV-COLLAPSED L649: 'Z' alone does not trigger the complex cast branch
    (only 'Y' or tensorflow). Verify K1 is real and equals sqrt(p)*Z."""
    p = 0.6
    operators = ['Z']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.imag(K1), np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_Y_with_identity_s3_5():
    """PCV-COLLAPSED L649: mixed operators including 'Y' and 'I'.
    Verify the complex phase propagates through the Kronecker product."""
    p = 0.15
    operators = ['Y', 'I']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.kron(Y, I2)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_trace_preserving_s3_6():
    """PCV-COLLAPSED L649: verify the channel is trace-preserving with
    complex-valued Kraus matrices (sum K^dag K = I)."""
    p = 0.33
    operators = ['Y', 'Z']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(4), rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_choi_action_s3_7():
    """PCV-COLLAPSED L649: verify the channel action on a density matrix
    using the complex Kraus operators. Compare against analytic result."""
    p = 0.2
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    expected = np.array([[1 - p, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_offdiagonal_s3_8():
    """PCV-COLLAPSED L649: verify the off-diagonal elements of K1 are
    purely imaginary with the correct sign for the Y operator."""
    p = 0.5
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.isclose(K1[0, 1], -1j * np.sqrt(p), rtol=1e-10, atol=1e-12)
    assert np.isclose(K1[1, 0], 1j * np.sqrt(p), rtol=1e-10, atol=1e-12)
    assert np.isclose(K1[0, 0], 0, atol=1e-12)
    assert np.isclose(K1[1, 1], 0, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_three_qubit_Y_s3_9():
    """PCV-COLLAPSED L649: three-qubit operators with 'Y' in the middle.
    Verify the full 8x8 Kronecker product structure."""
    p = 0.1
    operators = ['X', 'Y', 'Z']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(8), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.kron(np.kron(X, Y), Z)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.05

def test_qsc_r1_close_paulierror_complex_p_hermiticity_s3_10():
    """PCV-COLLAPSED L649: verify K1 is anti-Hermitian for Y (K1^dag = -K1)
    when p is real, confirming the complex structure is correct."""
    p = 0.45
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    np.testing.assert_allclose(K1.conj().T, K1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(K0.conj().T, K0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_quantitative_imag_s3_11():
    """PCV-COLLAPSED L649: exact quantitative check of the imaginary
    magnitude in K1 for a specific p value."""
    p = 0.64
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.isclose(abs(np.imag(K1[0, 1])), np.sqrt(p), rtol=1e-10, atol=1e-12)
    assert np.isclose(abs(np.imag(K1[1, 0])), np.sqrt(p), rtol=1e-10, atol=1e-12)
    assert np.isclose(np.real(K1[0, 1]), 0, atol=1e-12)
    assert np.isclose(np.real(K1[1, 0]), 0, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_identity_Y_identity_s3_12():
    """PCV-COLLAPSED L649: operators = ['I', 'Y', 'I'] to ensure the
    complex cast propagates correctly through identity factors."""
    p = 0.3
    operators = ['I', 'Y', 'I']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(8), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.kron(np.kron(I2, Y), I2)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_all_paulis_s3_13():
    """PCV-COLLAPSED L649: operators = ['X', 'Y', 'Z', 'I'] to exercise
    the full operator dictionary with complex casting."""
    p = 0.05
    operators = ['X', 'Y', 'Z', 'I']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(16), rtol=1e-10, atol=1e-12)
    expected_K1 = np.sqrt(p) * np.kron(np.kron(np.kron(X, Y), Z), I2)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.01

def test_qsc_r1_close_paulierror_complex_p_negative_imag_check_s3_14():
    """PCV-COLLAPSED L649: verify the sign of the imaginary part in K1
    for Y operator is correct (Y[0,1] = -i, Y[1,0] = +i)."""
    p = 0.7
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.imag(K1[0, 1]) < 0
    assert np.imag(K1[1, 0]) > 0
    assert np.isclose(abs(np.imag(K1[0, 1])), np.sqrt(p), rtol=1e-10, atol=1e-12)
    assert np.isclose(abs(np.imag(K1[1, 0])), np.sqrt(p), rtol=1e-10, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_apply_to_superposition_s3_15():
    """PCV-COLLAPSED L649: apply the channel to a superposition state and
    verify the result matches the analytic prediction with complex Kraus."""
    p = 0.3
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    result = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    expected = (1 - p) * np.outer(plus, plus.conj()) + p * np.outer(minus, minus.conj())
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_identity_operator_no_cast_s3_16():
    """PCV-COLLAPSED L649: verify that when operators = ['I'] only, the
    complex cast branch is NOT taken, so K1 is real (contrast test)."""
    p = 0.5
    operators = ['I']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.allclose(np.imag(K1), 0, atol=1e-12)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_X_operator_no_cast_s3_17():
    """PCV-COLLAPSED L649: verify that when operators = ['X'] only, the
    complex cast branch is NOT taken, so K1 is real."""
    p = 0.5
    operators = ['X']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.allclose(np.imag(K1), 0, atol=1e-12)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-10, atol=1e-12)

def test_qsc_r1_close_paulierror_complex_p_Y_operator_cast_s3_18():
    """PCV-COLLAPSED L649: verify that when operators = ['Y'], the complex
    cast branch IS taken, so K1 has nonzero imaginary part."""
    p = 0.5
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert not np.allclose(np.imag(K1), 0, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_XY_operator_cast_s3_19():
    """PCV-COLLAPSED L649: verify that when operators contain 'Y' among
    others, the complex cast branch IS taken."""
    p = 0.5
    operators = ['X', 'Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert not np.allclose(np.imag(K1), 0, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_YZ_operator_cast_s3_20():
    """PCV-COLLAPSED L649: verify that when operators contain 'Y' and 'Z',
    the complex cast branch IS taken."""
    p = 0.5
    operators = ['Y', 'Z']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert not np.allclose(np.imag(K1), 0, atol=1e-12)
    assert np.max(np.abs(np.imag(K1))) > 0.1

def test_qsc_r1_close_paulierror_complex_p_quantitative_full_s3_21():
    """PCV-COLLAPSED L649: full quantitative verification of K0 and K1
    for a specific p and Y operator, checking every matrix element."""
    p = 0.81
    operators = ['Y']
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    sqrt_1mp = np.sqrt(1 - p)
    sqrt_p = np.sqrt(p)
    assert np.isclose(K0[0, 0], sqrt_1mp, rtol=1e-10, atol=1e-12)
    assert np.isclose(K0[1, 1], sqrt_1mp, rtol=1e-10, atol=1e-12)
    assert np.isclose(K0[0, 1], 0, atol=1e-12)
    assert np.isclose(K0[1, 0], 0, atol=1e-12)
    assert np.isclose(K1[0, 0], 0, atol=1e-12)
    assert np.isclose(K1[1, 1], 0, atol=1e-12)
    assert np.isclose(K1[0, 1], -1j * sqrt_p, rtol=1e-10, atol=1e-12)
    assert np.isclose(K1[1, 0], 1j * sqrt_p, rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def test_qsc_r2_pauli_error_complex_phase_nonzero_imag_s4_1():
    """L649 `p = (1 + 0j) * p` must produce a genuinely complex p when 'Y' present.

    We verify the imaginary part is nonzero and quantitatively correct by
    comparing K1 against the explicit Kronecker product of Pauli ops scaled
    by sqrt(p + eps) with complex dtype.
    """
    p = 0.37
    operators = 'Y'
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.iscomplexobj(K1)
    assert np.max(np.abs(K1.imag)) > 1e-06
    eps = np.finfo(float).eps
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    K1_ref = np.sqrt(p + eps) * Y
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-06, atol=1e-07)
    K0_ref = np.sqrt(1 - p + eps) * np.eye(2)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_complex_phase_multi_qubit_Y_s4_2():
    """Multi-qubit PauliError with odd number of Y factors: verify complex phase."""
    p = 0.23
    operators = 'XYX'
    K0, K1 = PauliError.compute_kraus_matrices(p, operators)
    assert np.iscomplexobj(K1)
    assert np.max(np.abs(K1.imag)) > 1e-06
    eps = np.finfo(float).eps
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref = X
    for op in 'YX':
        ref = np.kron({'X': X, 'Y': Y}[op], ref)
    K1_ref = np.sqrt(p + eps) * ref
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_kraus_exact_complex_s4_3():
    """DepolarizingChannel Kraus matrices: exact complex values + trace preservation."""
    p = 0.42
    Ks = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(Ks) == 4
    eps = np.finfo(float).eps
    K0_ref = np.sqrt(1 - p + eps) * np.eye(2, dtype=complex)
    K1_ref = np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2_ref = np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3_ref = np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(Ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[2], K2_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[3], K3_ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(Ks[2].imag)) > 1e-06
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_action_on_plus_state_s4_4():
    """Depolarizing channel action on |+> must give (1-p)|+><+| + p/3 * (I-|+><+|)."""
    p = 0.31
    Ks = DepolarizingChannel.compute_kraus_matrices(p)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    out = sum((K @ rho @ K.conj().T for K in Ks))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_kraus_exact_s4_5():
    """AmplitudeDamping Kraus matrices exact values + trace preservation."""
    gamma = 0.6
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    eps = np.finfo(float).eps
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma + eps)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma + eps) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_boundary_gamma_s4_6():
    """Boundary: gamma=0 -> identity; gamma=1 -> full decay."""
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(K0, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.zeros((2, 2)), atol=1e-07)
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(K0, np.diag([1, 0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_invalid_gamma_s4_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r2_generalized_amplitude_damping_exact_s4_8():
    """GeneralizedAmplitudeDamping: 4 Kraus ops, exact values, trace preservation."""
    gamma, p = (0.4, 0.3)
    Ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(Ks) == 4
    eps = np.finfo(float).eps
    K0_ref = np.sqrt(1 - p + eps) * np.diag([1, np.sqrt(1 - gamma + eps)])
    K1_ref = np.sqrt(1 - p + eps) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
    K2_ref = np.sqrt(p + eps) * np.diag([np.sqrt(1 - gamma + eps), 1])
    K3_ref = np.sqrt(p + eps) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]])
    np.testing.assert_allclose(Ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[2], K2_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[3], K3_ref, rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_amplitude_damping_invalid_s4_9():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r2_phase_damping_exact_s4_10():
    gamma = 0.55
    K0, K1 = PhaseDamping.compute_kraus_matrices(gamma)
    eps = np.finfo(float).eps
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma + eps)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0, np.sqrt(gamma + eps)]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_damping_invalid_s4_11():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.1)

def test_qsc_r2_bitflip_exact_s4_12():
    p = 0.27
    K0, K1 = BitFlip.compute_kraus_matrices(p)
    eps = np.finfo(float).eps
    np.testing.assert_allclose(K0, np.sqrt(1 - p + eps) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p + eps) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_bitflip_invalid_s4_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.5)

def test_qsc_r2_phaseflip_exact_s4_14():
    p = 0.33
    K0, K1 = PhaseFlip.compute_kraus_matrices(p)
    eps = np.finfo(float).eps
    np.testing.assert_allclose(K0, np.sqrt(1 - p + eps) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p + eps) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseflip_invalid_s4_15():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.2)

def test_qsc_r2_reset_error_exact_s4_16():
    p0, p1 = (0.2, 0.3)
    Ks = ResetError.compute_kraus_matrices(p0, p1)
    assert len(Ks) == 5
    eps = np.finfo(float).eps
    K0_ref = np.sqrt(1 - p0 - p1 + eps) * np.eye(2)
    K1_ref = np.sqrt(p0 + eps) * np.array([[1, 0], [0, 0]])
    K2_ref = np.sqrt(p0 + eps) * np.array([[0, 1], [0, 0]])
    K3_ref = np.sqrt(p1 + eps) * np.array([[0, 0], [1, 0]])
    K4_ref = np.sqrt(p1 + eps) * np.array([[0, 0], [0, 1]])
    np.testing.assert_allclose(Ks[0], K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], K1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[2], K2_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[3], K3_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[4], K4_ref, rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_reset_error_invalid_s4_17():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.2, 0.0)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, 1.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r2_pauli_error_wire_mismatch_s4_18():
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        PauliError('XY', 0.5, wires=[0])

def test_qsc_r2_pauli_error_resource_params_s4_19():
    pe = PauliError('XZ', 0.4, wires=[0, 1])
    assert pe.resource_params == {'operators': 'XZ'}
    assert pe.resource_keys == {'operators'}

def test_qsc_r2_pauli_error_unflatten_roundtrip_s4_20():
    pe = PauliError('XY', 0.3, wires=[0, 1])
    data, metadata = pe._flatten()
    pe2 = PauliError._unflatten(data, metadata)
    assert pe2.hyperparameters['operators'] == 'XY'
    np.testing.assert_allclose(pe2.data[0], pe.data[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_flatten_roundtrip_s4_21():
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=0)
    data, metadata = ch._flatten()
    assert len(data) == 1
    assert len(metadata) == 2
    np.testing.assert_allclose(data[0][0], U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_invalid_non_square_s4_22():
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        QubitChannel([np.zeros((2, 3))], wires=0)

def test_qsc_r2_qubit_channel_invalid_shape_mismatch_s4_23():
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=0)

def test_qsc_r2_qubit_channel_invalid_not_trace_preserving_s4_24():
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        QubitChannel([2 * np.eye(2)], wires=0)

def test_qsc_r2_qubit_channel_compute_kraus_matrices_s4_25():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Ks = QubitChannel.compute_kraus_matrices(U)
    assert len(Ks) == 1
    np.testing.assert_allclose(Ks[0], U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_small_t2_s4_26():
    """ThermalRelaxationError with t2 <= t1: 6 Kraus ops, trace preservation."""
    pe, t1, t2, tg = (0.3, 10.0, 5.0, 1.0)
    Ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_large_t2_s4_27():
    """ThermalRelaxationError with t2 > t1: 6 Kraus ops, trace preservation."""
    pe, t1, t2, tg = (0.2, 5.0, 8.0, 1.0)
    Ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_invalid_s4_28():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, -1.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 10.0, -1.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 3.0, 1.0)

def test_qsc_r2_qubit_channels_set_s4_29():
    """__qubit_channels__ contains all expected channel names."""
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert __qubit_channels__ == expected

def test_qsc_r2_pauli_error_large_nq_warning_s4_30():
    """PauliError with nq > 20 emits a warning."""
    with pytest.warns(UserWarning, match='resulting Kronecker matrices'):
        PauliError('I' * 21, 0.5, wires=list(range(21)))

def test_qsc_r2_depolarizing_action_on_plus_i_state_s4_31():
    """Depolarizing channel on |+i> state: verify against explicit formula."""
    p = 0.19
    Ks = DepolarizingChannel.compute_kraus_matrices(p)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus_i, plus_i.conj())
    out = sum((K @ rho @ K.conj().T for K in Ks))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_action_on_excited_s4_32():
    """AmplitudeDamping on |1>: population decays to gamma in ground state."""
    gamma = 0.7
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    excited = np.array([0, 1], dtype=complex)
    rho = np.outer(excited, excited.conj())
    out = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    expected = np.diag([gamma, 1 - gamma])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_action_on_superposition_s4_33():
    """QubitChannel with complex unitary: verify action on |+>."""
    rng = np.random.default_rng(99)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=0)
    Ks = ch.compute_kraus_matrices(*ch.data)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    out = sum((K @ rho @ K.conj().T for K in Ks))
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, ResetError, PauliError, QubitChannel, ThermalRelaxationError, __qubit_channels__

def test_qsc_r2_pauli_error_complex_phase_nonzero_s5_1():
    """PCV-COLLAPSED L649: exercise `p = (1 + 0j) * p` with nonzero imaginary part.

    Use a complex-valued p so the imaginary phase is nonzero and quantitatively
    verified. The Kraus matrices must scale by the complex p exactly.
    """
    p = 0.3 + 0.4j
    K0, K1 = PauliError.compute_kraus_matrices(p, 'X')
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * X, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.001
    np.testing.assert_allclose(K1[0, 1], np.sqrt(p), rtol=1e-06, atol=1e-07)
    assert abs(K1[0, 1].imag) > 0.001
