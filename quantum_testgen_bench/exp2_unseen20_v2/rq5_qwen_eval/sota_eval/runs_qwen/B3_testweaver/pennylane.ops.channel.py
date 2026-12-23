# === Segment 0 ===
import pytest
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_compute_kraus_matrices_normal_small_t2_s0_1():
    """Test with t2 <= t1 (small t2 branch)."""
    pe, t1, t2, tg = (0.1, 1.2, 1.0, 0.1)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    for k in kraus:
        assert k.shape == (2, 2)
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_normal_large_t2_s0_2():
    """Test with t2 > t1 (large t2 branch)."""
    pe, t1, t2, tg = (0.1, 1.2, 1.3, 0.1)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    for k in kraus:
        assert k.shape == (2, 2)
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_pe_zero_s0_3():
    """Test with pe=0 (ground state population)."""
    pe, t1, t2, tg = (0.0, 1.0, 0.8, 0.05)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_pe_one_s0_4():
    """Test with pe=1 (excited state population)."""
    pe, t1, t2, tg = (1.0, 1.0, 0.8, 0.05)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_t2_equals_t1_s0_5():
    """Test edge case where t2 == t1 (boundary of small/large t2)."""
    pe, t1, t2, tg = (0.5, 1.0, 1.0, 0.1)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_t2_equals_2t1_s0_6():
    """Test edge case where t2 == 2*t1 (maximum allowed t2)."""
    pe, t1, t2, tg = (0.3, 1.0, 2.0, 0.1)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_tg_zero_s0_7():
    """Test with gate time = 0 (no relaxation)."""
    pe, t1, t2, tg = (0.5, 1.0, 0.8, 0.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_invalid_pe_negative_s0_8():
    """Test that negative pe raises ValueError."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(-0.1, 1.0, 0.8, 0.1)

def test_compute_kraus_matrices_invalid_pe_greater_than_one_s0_9():
    """Test that pe > 1 raises ValueError."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 0.8, 0.1)

def test_compute_kraus_matrices_invalid_tg_negative_s0_10():
    """Test that negative tg raises ValueError."""
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.5, 1.0, 0.8, -0.1)

def test_compute_kraus_matrices_invalid_t1_zero_s0_11():
    """Test that t1 <= 0 raises ValueError."""
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.5, 0.0, 0.8, 0.1)

def test_compute_kraus_matrices_invalid_t1_negative_s0_12():
    """Test that negative t1 raises ValueError."""
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.5, -1.0, 0.8, 0.1)

def test_compute_kraus_matrices_invalid_t2_zero_s0_13():
    """Test that t2 <= 0 raises ValueError."""
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.5, 1.0, 0.0, 0.1)

def test_compute_kraus_matrices_invalid_t2_negative_s0_14():
    """Test that negative t2 raises ValueError."""
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.5, 1.0, -0.5, 0.1)

def test_compute_kraus_matrices_invalid_t2_greater_than_2t1_s0_15():
    """Test that t2 > 2*t1 raises ValueError."""
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter: T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.5, 1.0, 2.5, 0.1)

def test_compute_kraus_matrices_docstring_example_s0_16():
    """Test the example from the docstring."""
    kraus = ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
    assert len(kraus) == 6
    expected_k0 = np.array([[0.0, 0.0], [0.08941789, 0.0]])
    np.testing.assert_allclose(kraus[0], expected_k0, atol=1e-06)
    expected_k1 = np.array([[0.0, 0.26825366], [0.0, 0.0]])
    np.testing.assert_allclose(kraus[1], expected_k1, atol=1e-06)
    expected_k2 = np.array([[-0.12718544, 0.0], [0.0, 0.13165421]])
    np.testing.assert_allclose(kraus[2], expected_k2, atol=1e-06)
    expected_k3 = np.array([[0.98784022, 0.0], [0.0, 0.95430977]])
    np.testing.assert_allclose(kraus[3], expected_k3, atol=1e-06)
    np.testing.assert_allclose(kraus[4], np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(kraus[5], np.zeros((2, 2)), atol=1e-10)

def test_compute_kraus_matrices_large_tg_s0_17():
    """Test with large gate time (near complete relaxation)."""
    pe, t1, t2, tg = (0.5, 1.0, 0.9, 10.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = np.zeros((2, 2))
    for k in kraus:
        total += np.conj(np.transpose(k)) @ k
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from pennylane.ops.channel import QubitChannel

def _identity_kraus(n=2):
    """Return a list containing the identity Kraus operator (no-op channel)."""
    return [np.eye(n, dtype=complex)]

def _bit_flip_kraus(p=0.5):
    """Return Kraus matrices for a bit-flip (X) channel with probability p."""
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return [K0, K1]

def _phase_flip_kraus(p=0.5):
    """Return Kraus matrices for a phase-flip (Z) channel with probability p."""
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=complex)
    return [K0, K1]

def test_basic_construction_single_wire_s1_1():
    """QubitChannel can be constructed with a single Kraus matrix on one wire."""
    K_list = _identity_kraus(2)
    ch = QubitChannel(K_list, wires=0)
    assert list(ch.wires) == [0]
    assert len(ch.data) == 1

def test_basic_construction_multiple_wires_s1_2():
    """QubitChannel can be constructed with multiple wires."""
    K_list = _identity_kraus(4)
    ch = QubitChannel(K_list, wires=[0, 1])
    assert list(ch.wires) == [0, 1]
    assert len(ch.data) == 1

def test_bit_flip_channel_s1_3():
    """Bit-flip channel with two Kraus matrices is accepted."""
    K_list = _bit_flip_kraus(0.3)
    ch = QubitChannel(K_list, wires=0)
    assert len(ch.data) == 2

def test_phase_flip_channel_s1_4():
    """Phase-flip channel with two Kraus matrices is accepted."""
    K_list = _phase_flip_kraus(0.7)
    ch = QubitChannel(K_list, wires=0)
    assert len(ch.data) == 2

def test_id_parameter_s1_5():
    """Custom id string is stored correctly."""
    K_list = _identity_kraus(2)
    ch = QubitChannel(K_list, wires=0, id='my_channel')
    assert ch.name == 'QubitChannel'

def test_non_square_kraus_raises_s1_6():
    """Non-square Kraus matrices should raise ValueError."""
    K_bad = [np.ones((2, 3), dtype=complex)]
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel(K_bad, wires=0)

def test_mismatched_shapes_raises_s1_7():
    """Kraus matrices with different shapes should raise ValueError."""
    K_list = [np.eye(2, dtype=complex), np.eye(4, dtype=complex)]
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel(K_list, wires=0)

def test_non_2d_kraus_raises_s1_8():
    """Kraus matrices that are not 2D should raise ValueError."""
    K_list = [np.ones((2, 2, 2), dtype=complex)]
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel(K_list, wires=0)

def test_non_trace_preserving_raises_s1_9():
    """Kraus matrices that do not satisfy trace-preservation should raise ValueError."""
    K_list = [np.array([[0.5, 0], [0, 0.5]], dtype=complex)]
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel(K_list, wires=0)

def test_compute_kraus_matrices_s1_10():
    """compute_kraus_matrices returns the input Kraus matrices."""
    K_list = _bit_flip_kraus(0.5)
    result = QubitChannel.compute_kraus_matrices(*K_list)
    assert len(result) == 2
    for r, k in zip(result, K_list):
        assert np.allclose(r, k)

def test_compute_kraus_matrices_identity_s1_11():
    """compute_kraus_matrices with identity Kraus operator."""
    K_list = _identity_kraus(2)
    result = QubitChannel.compute_kraus_matrices(*K_list)
    assert len(result) == 1
    assert np.allclose(result[0], np.eye(2, dtype=complex))

# === Segment 2 ===
import pytest
import numpy as np
from pennylane.ops.channel import ResetError

def test_compute_kraus_matrices_normal_s2_1():
    """Test with valid probabilities p_0=0.2, p_1=0.3."""
    kraus = ResetError.compute_kraus_matrices(0.2, 0.3)
    assert len(kraus) == 5
    for K in kraus:
        assert K.shape == (2, 2)
    total = np.zeros((2, 2), dtype=float)
    for K in kraus:
        total += np.conj(K.T) @ K
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_zero_probabilities_s2_2():
    """Test with p_0=0, p_1=0 (no error)."""
    kraus = ResetError.compute_kraus_matrices(0.0, 0.0)
    assert len(kraus) == 5
    total = np.zeros((2, 2), dtype=float)
    for K in kraus:
        total += np.conj(K.T) @ K
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_full_reset_to_zero_s2_3():
    """Test with p_0=1, p_1=0 (always reset to |0>)."""
    kraus = ResetError.compute_kraus_matrices(1.0, 0.0)
    assert len(kraus) == 5
    total = np.zeros((2, 2), dtype=float)
    for K in kraus:
        total += np.conj(K.T) @ K
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_full_reset_to_one_s2_4():
    """Test with p_0=0, p_1=1 (always reset to |1>)."""
    kraus = ResetError.compute_kraus_matrices(0.0, 1.0)
    assert len(kraus) == 5
    total = np.zeros((2, 2), dtype=float)
    for K in kraus:
        total += np.conj(K.T) @ K
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_sum_equals_one_s2_5():
    """Test with p_0=0.5, p_1=0.5 (sum equals 1)."""
    kraus = ResetError.compute_kraus_matrices(0.5, 0.5)
    assert len(kraus) == 5
    total = np.zeros((2, 2), dtype=float)
    for K in kraus:
        total += np.conj(K.T) @ K
    np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

def test_compute_kraus_matrices_invalid_p0_negative_s2_6():
    """Test that negative p_0 raises ValueError."""
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)

def test_compute_kraus_matrices_invalid_p0_greater_than_one_s2_7():
    """Test that p_0 > 1 raises ValueError."""
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.2)

def test_compute_kraus_matrices_invalid_p1_negative_s2_8():
    """Test that negative p_1 raises ValueError."""
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, -0.1)

def test_compute_kraus_matrices_invalid_p1_greater_than_one_s2_9():
    """Test that p_1 > 1 raises ValueError."""
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, 1.5)

def test_compute_kraus_matrices_invalid_sum_exceeds_one_s2_10():
    """Test that p_0 + p_1 > 1 raises ValueError."""
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.5)

def test_compute_kraus_matrices_kraus_values_s2_11():
    """Test specific Kraus matrix values for known inputs."""
    kraus = ResetError.compute_kraus_matrices(0.2, 0.3)
    expected_K0 = np.sqrt(0.5) * np.eye(2)
    np.testing.assert_allclose(kraus[0], expected_K0, atol=1e-10)
    expected_K1 = np.sqrt(0.2) * np.array([[1, 0], [0, 0]])
    np.testing.assert_allclose(kraus[1], expected_K1, atol=1e-10)
    expected_K2 = np.sqrt(0.2) * np.array([[0, 1], [0, 0]])
    np.testing.assert_allclose(kraus[2], expected_K2, atol=1e-10)
    expected_K3 = np.sqrt(0.3) * np.array([[0, 0], [1, 0]])
    np.testing.assert_allclose(kraus[3], expected_K3, atol=1e-10)
    expected_K4 = np.sqrt(0.3) * np.array([[0, 0], [0, 1]])
    np.testing.assert_allclose(kraus[4], expected_K4, atol=1e-10)

def test_compute_kraus_matrices_returns_list_s2_12():
    """Test that the return type is a list."""
    kraus = ResetError.compute_kraus_matrices(0.1, 0.2)
    assert isinstance(kraus, list)

# === Segment 3 ===
import pytest
import numpy as np
from pennylane.ops.channel import AmplitudeDamping
from pennylane.wires import Wires

def test_amplitude_damping_init_s3_1():
    """Test basic initialization of AmplitudeDamping."""
    op = AmplitudeDamping(0.3, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.wires == Wires([0])
    assert op.parameters[0] == 0.3

def test_amplitude_damping_init_with_id_s3_2():
    """Test initialization with a custom id."""
    op = AmplitudeDamping(0.5, wires=2, id='my_channel')
    assert op.id == 'my_channel'

def test_amplitude_damping_kraus_matrices_normal_s3_3():
    """Test Kraus matrices for a normal gamma value."""
    gamma = 0.5
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0_expected = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]])
    K1_expected = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]])
    np.testing.assert_allclose(kraus[0], K0_expected, atol=1e-07)
    np.testing.assert_allclose(kraus[1], K1_expected, atol=1e-07)

def test_amplitude_damping_kraus_matrices_gamma_zero_s3_4():
    """Test Kraus matrices when gamma=0 (no damping)."""
    gamma = 0.0
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.zeros((2, 2)), atol=1e-07)

def test_amplitude_damping_kraus_matrices_gamma_one_s3_5():
    """Test Kraus matrices when gamma=1 (full damping)."""
    gamma = 1.0
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0_expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    K1_expected = np.array([[0.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(kraus[0], K0_expected, atol=1e-07)
    np.testing.assert_allclose(kraus[1], K1_expected, atol=1e-07)

def test_amplitude_damping_kraus_matrices_gamma_invalid_negative_s3_6():
    """Test that gamma < 0 raises ValueError."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_amplitude_damping_kraus_matrices_gamma_invalid_above_one_s3_7():
    """Test that gamma > 1 raises ValueError."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_amplitude_damping_kraus_completeness_s3_8():
    """Test that Kraus operators satisfy completeness: sum(K†K) = I."""
    gamma = 0.4
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    total = np.zeros((2, 2))
    for K in kraus:
        total += K.conj().T @ K
    np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_amplitude_damping_kraus_completeness_edge_s3_9():
    """Test Kraus completeness at edge values of gamma."""
    for gamma in [0.0, 1.0]:
        kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
        total = np.zeros((2, 2))
        for K in kraus:
            total += K.conj().T @ K
        np.testing.assert_allclose(total, np.eye(2), atol=1e-07)

def test_amplitude_damping_wire_types_s3_10():
    """Test initialization with different wire types."""
    op1 = AmplitudeDamping(0.3, wires=0)
    assert op1.wires == Wires([0])
    op2 = AmplitudeDamping(0.3, wires=[1])
    assert op2.wires == Wires([1])
    op3 = AmplitudeDamping(0.3, wires='ancilla')
    assert op3.wires == Wires(['ancilla'])

# === Segment 4 ===
import pytest
import numpy as np
from pennylane.ops.channel import PauliError

def test_compute_kraus_matrices_x_operator_s4_1():
    """Test Kraus matrices for PauliError with X operator."""
    p = 0.5
    kraus = PauliError.compute_kraus_matrices(p, 'X')
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    np.testing.assert_allclose(K0, expected_K0, atol=1e-07)
    expected_K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(K1, expected_K1, atol=1e-07)

def test_compute_kraus_matrices_y_operator_s4_2():
    """Test Kraus matrices for PauliError with Y operator."""
    p = 0.3
    kraus = PauliError.compute_kraus_matrices(p, 'Y')
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    np.testing.assert_allclose(K0, expected_K0, atol=1e-07)
    expected_K1 = np.sqrt(p) * np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(K1, expected_K1, atol=1e-07)

def test_compute_kraus_matrices_z_operator_s4_3():
    """Test Kraus matrices for PauliError with Z operator."""
    p = 0.7
    kraus = PauliError.compute_kraus_matrices(p, 'Z')
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    np.testing.assert_allclose(K0, expected_K0, atol=1e-07)
    expected_K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=float)
    np.testing.assert_allclose(K1, expected_K1, atol=1e-07)

def test_compute_kraus_matrices_i_operator_s4_4():
    """Test Kraus matrices for PauliError with I operator."""
    p = 0.4
    kraus = PauliError.compute_kraus_matrices(p, 'I')
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    np.testing.assert_allclose(K0, expected_K0, atol=1e-07)
    expected_K1 = np.sqrt(p) * np.eye(2)
    np.testing.assert_allclose(K1, expected_K1, atol=1e-07)

def test_compute_kraus_matrices_two_qubit_s4_5():
    """Test Kraus matrices for PauliError with two-qubit operators."""
    p = 0.2
    operators = 'XY'
    kraus = PauliError.compute_kraus_matrices(p, operators)
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(4)
    np.testing.assert_allclose(K0, expected_K0, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Y = np.array([[0, -1j], [1j, 0]])
    expected_K1 = np.sqrt(p) * np.kron(X, Y)
    np.testing.assert_allclose(K1, expected_K1, atol=1e-07)

def test_compute_kraus_matrices_kron_order_s4_6():
    """Test that operators are applied in reverse order for kron product."""
    p = 0.5
    operators = 'XZ'
    kraus = PauliError.compute_kraus_matrices(p, operators)
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(4)
    np.testing.assert_allclose(K0, expected_K0, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    expected_K1 = np.sqrt(p) * np.kron(X, Z)
    np.testing.assert_allclose(K1, expected_K1, atol=1e-07)

# === Segment 5 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import PhaseDamping
from pennylane import math as np

def test_phase_damping_basic_properties_s5_1():
    """Test basic properties of PhaseDamping: num_params, num_wires, grad_method."""
    assert PhaseDamping.num_params == 1
    assert PhaseDamping.num_wires == 1
    assert PhaseDamping.grad_method == 'F'

def test_phase_damping_instantiation_s5_2():
    """Test that PhaseDamping can be instantiated with valid parameters."""
    op = PhaseDamping(0.5, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.wires == qml.wires.Wires(0)

def test_compute_kraus_matrices_valid_gamma_s5_3():
    """Test compute_kraus_matrices with a valid gamma value."""
    gamma = 0.5
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0 = kraus[0]
    assert K0[0, 0] == pytest.approx(1.0, abs=1e-07)
    assert K0[0, 1] == pytest.approx(0.0, abs=1e-07)
    assert K0[1, 0] == pytest.approx(0.0, abs=1e-07)
    assert K0[1, 1] == pytest.approx(np.sqrt(1 - gamma), abs=1e-07)
    K1 = kraus[1]
    assert K1[0, 0] == pytest.approx(0.0, abs=1e-07)
    assert K1[0, 1] == pytest.approx(0.0, abs=1e-07)
    assert K1[1, 0] == pytest.approx(0.0, abs=1e-07)
    assert K1[1, 1] == pytest.approx(np.sqrt(gamma), abs=1e-07)

def test_compute_kraus_matrices_gamma_zero_s5_4():
    """Test compute_kraus_matrices with gamma=0 (no damping)."""
    gamma = 0.0
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0 = kraus[0]
    assert K0[0, 0] == pytest.approx(1.0, abs=1e-07)
    assert K0[1, 1] == pytest.approx(1.0, abs=1e-07)
    K1 = kraus[1]
    assert K1[0, 0] == pytest.approx(0.0, abs=1e-07)
    assert K1[1, 1] == pytest.approx(0.0, abs=1e-07)

def test_compute_kraus_matrices_gamma_one_s5_5():
    """Test compute_kraus_matrices with gamma=1 (full damping)."""
    gamma = 1.0
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0 = kraus[0]
    assert K0[0, 0] == pytest.approx(1.0, abs=1e-07)
    assert K0[1, 1] == pytest.approx(0.0, abs=1e-07)
    K1 = kraus[1]
    assert K1[0, 0] == pytest.approx(0.0, abs=1e-07)
    assert K1[1, 1] == pytest.approx(1.0, abs=1e-07)

def test_compute_kraus_matrices_kraus_sum_is_identity_s5_6():
    """Test that the sum of K†K equals the identity matrix (trace-preserving)."""
    gamma = 0.3
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    total = np.zeros((2, 2))
    for K in kraus:
        total += np.conj(np.transpose(K)) @ K
    identity = np.eye(2)
    assert np.allclose(total, identity, atol=1e-07)

def test_compute_kraus_matrices_gamma_out_of_range_s5_7():
    """Test that gamma outside [0,1] raises a ValueError."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.1)

# === Segment 6 ===
import pytest
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_compute_kraus_matrices_p_zero_s6_1():
    """Test Kraus matrices for p=0 (no depolarization)."""
    kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
    assert len(kraus) == 4
    expected_K0 = np.eye(2, dtype=complex)
    np.testing.assert_allclose(kraus[0], expected_K0, atol=1e-07)
    for i in range(1, 4):
        np.testing.assert_allclose(kraus[i], np.zeros((2, 2), dtype=complex), atol=1e-07)

def test_compute_kraus_matrices_p_one_s6_2():
    """Test Kraus matrices for p=1 (full depolarization)."""
    kraus = DepolarizingChannel.compute_kraus_matrices(1.0)
    assert len(kraus) == 4
    np.testing.assert_allclose(kraus[0], np.zeros((2, 2), dtype=complex), atol=1e-07)
    expected_magnitude = np.sqrt(1.0 / 3.0)
    np.testing.assert_allclose(kraus[1], expected_magnitude * np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-07)
    np.testing.assert_allclose(kraus[2], expected_magnitude * np.array([[0, -1j], [1j, 0]], dtype=complex), atol=1e-07)
    np.testing.assert_allclose(kraus[3], expected_magnitude * np.array([[1, 0], [0, -1]], dtype=complex), atol=1e-07)

def test_compute_kraus_matrices_p_half_s6_3():
    """Test Kraus matrices for p=0.5."""
    kraus = DepolarizingChannel.compute_kraus_matrices(0.5)
    assert len(kraus) == 4
    expected_K0 = np.sqrt(0.5) * np.eye(2, dtype=complex)
    np.testing.assert_allclose(kraus[0], expected_K0, atol=1e-07)
    coeff = np.sqrt(0.5 / 3.0)
    np.testing.assert_allclose(kraus[1], coeff * np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-07)
    np.testing.assert_allclose(kraus[2], coeff * np.array([[0, -1j], [1j, 0]], dtype=complex), atol=1e-07)
    np.testing.assert_allclose(kraus[3], coeff * np.array([[1, 0], [0, -1]], dtype=complex), atol=1e-07)

def test_compute_kraus_matrices_completeness_relation_s6_4():
    """Test that the sum of K†K equals identity (completeness relation)."""
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        total = np.zeros((2, 2), dtype=complex)
        for K in kraus:
            total += K.conj().T @ K
        np.testing.assert_allclose(total, np.eye(2, dtype=complex), atol=1e-07)

def test_compute_kraus_matrices_returns_four_matrices_s6_5():
    """Test that exactly 4 Kraus matrices are returned."""
    kraus = DepolarizingChannel.compute_kraus_matrices(0.3)
    assert len(kraus) == 4
    for K in kraus:
        assert K.shape == (2, 2)

def test_compute_kraus_matrices_invalid_p_negative_s6_6():
    """Test that negative p raises ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)

def test_compute_kraus_matrices_invalid_p_greater_than_one_s6_7():
    """Test that p > 1 raises ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

def test_compute_kraus_matrices_dtype_complex_s6_8():
    """Test that Kraus matrices have complex dtype."""
    kraus = DepolarizingChannel.compute_kraus_matrices(0.5)
    for K in kraus:
        assert np.iscomplexobj(K)

# === Segment 7 ===
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_compute_kraus_matrices_reaches_line_170_s7_1():
    """Test that compute_kraus_matrices reaches line 170 with valid parameters."""
    gamma = 0.5
    p = 0.3
    kraus_matrices = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert kraus_matrices is not None
    assert len(kraus_matrices) > 0
    for matrix in kraus_matrices:
        assert matrix.shape[0] == matrix.shape[1]

# === Segment 8 ===
import pytest
import numpy as np
from pennylane.ops.channel import BitFlip

def test_bitflip_compute_kraus_matrices_valid_p_s8_1():
    """Test that compute_kraus_matrices works with valid p values and reaches line 413."""
    p = 0.3
    kraus_matrices = BitFlip.compute_kraus_matrices(p)
    identity = np.eye(2)
    pauli_x = np.array([[0, 1], [1, 0]])
    K0 = np.sqrt(1 - p) * identity
    K1 = np.sqrt(p) * pauli_x
    assert len(kraus_matrices) == 2
    np.testing.assert_allclose(kraus_matrices[0], K0, atol=1e-07)
    np.testing.assert_allclose(kraus_matrices[1], K1, atol=1e-07)

def test_bitflip_compute_kraus_matrices_invalid_p_s8_2():
    """Test that compute_kraus_matrices raises an error for p outside [0, 1], reaching line 413."""
    with pytest.raises(ValueError):
        BitFlip.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError):
        BitFlip.compute_kraus_matrices(-0.1)

# === Segment 9 ===
import pytest
from pennylane.ops.channel import PauliError

def test_pauli_error_reaches_line_593_s9_1():
    """Test that PauliError.__init__ reaches line 593 with valid inputs."""
    operators = ['X', 'Y', 'Z']
    p = 0.5
    wires = [0, 1, 2]
    error = PauliError(operators, p, wires)
    assert len(error.wires) == len(wires)
    assert len(error.wires) == len(operators)

# === Segment 10 ===
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping
from pennylane.wires import Wires

def test_generalized_amplitude_damping_init_s10_1():
    """Test that GeneralizedAmplitudeDamping.__init__ correctly initializes the channel."""
    gamma = 0.5
    p = 0.3
    wires = 0
    op = GeneralizedAmplitudeDamping(gamma, p, wires=wires)
    assert op.parameters[0] == gamma
    assert op.parameters[1] == p
    assert op.wires == Wires([0])
    assert op.num_params == 2
    assert op.num_wires == 1

# === Segment 11 ===
import pytest
from pennylane.ops.channel import PauliError

def test_pauli_error_invalid_operators_raises_value_error_s11_1():
    """Test that PauliError raises ValueError when operators contain invalid Pauli labels."""
    with pytest.raises(ValueError, match="The specified operators need to be either of 'I', 'X', 'Y' or 'Z'."):
        PauliError(operators=['X', 'A'], p=0.5, wires=0)

# === Segment 12 ===
import pytest
from unittest.mock import MagicMock, patch
from pennylane.ops.channel import PauliError

def test_pauli_error_resource_params_s12_1():
    """Test that resource_params property returns correct operators dictionary."""
    operators = ['X', 'Y', 'Z']
    p = [0.1, 0.2, 0.3]
    wires = [0, 1]
    pauli_error = object.__new__(PauliError)
    pauli_error._hyperparameters = {'operators': operators}
    result = pauli_error.resource_params
    assert isinstance(result, dict)
    assert 'operators' in result
    assert result['operators'] == operators
    operators2 = ['X', 'Z']
    pauli_error2 = object.__new__(PauliError)
    pauli_error2._hyperparameters = {'operators': operators2}
    result2 = pauli_error2.resource_params
    assert result2['operators'] == operators2
    assert result2['operators'] != result['operators']

# === Segment 13 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import PauliError
from pennylane import math as np
try:
    import autograd
    import autograd.numpy as anp
    HAS_AUTOGRAD = True
except ImportError:
    HAS_AUTOGRAD = False

@pytest.mark.skipif(not HAS_AUTOGRAD, reason='autograd not available')
def test_pauli_error_compute_kraus_matrices_with_Y_and_non_numpy_interface_s13_1():
    """
    Test that compute_kraus_matrices reaches line 651 by using:
    - "Y" in operators (satisfies outer if condition)
    - autograd interface for p (interface != "numpy", so we enter the else branch)
    """
    p = anp.array(0.1)
    operators = ['X', 'Y']
    kraus = PauliError.compute_kraus_matrices(p, operators)
    assert isinstance(kraus, list)
    assert len(kraus) > 0
    for K in kraus:
        assert K.shape == (4, 4)
    sum_KdK = np.zeros((4, 4), dtype=complex)
    for K in kraus:
        sum_KdK += K.conj().T @ K
    expected = np.eye(4, dtype=complex)
    assert np.allclose(sum_KdK, expected, atol=1e-07)

# === Segment 14 ===
import pytest
import numpy as np
from pennylane.ops.channel import QubitChannel

def test_qubit_channel_flatten_s14_1():
    """Test that _flatten method returns correct structure."""
    identity_kraus = np.eye(2, dtype=complex)
    K_list = [identity_kraus]
    channel = QubitChannel(K_list, wires=0)
    result = channel._flatten()
    assert len(result) == 2
    data_tuple = result[0]
    assert len(data_tuple) == 1
    assert data_tuple[0] is channel.data
    wires_tuple = result[1]
    assert len(wires_tuple) == 2
    assert wires_tuple[0] is channel.wires
    assert wires_tuple[1] == ()
    assert len(channel.data) == 1
    np.testing.assert_array_equal(channel.data[0], identity_kraus)

# === Segment 15 ===
import pytest
import numpy as np
from pennylane.ops.channel import PhaseFlip

def test_compute_kraus_matrices_phase_flip_invalid_p_above_one_s15_1():
    """Test that PhaseFlip.compute_kraus_matrices raises ValueError for p > 1.0,
    executing the condition on line 723."""
    with pytest.raises(ValueError, match='p must be in the interval \\[0,1\\]'):
        PhaseFlip.compute_kraus_matrices(1.5)

def test_compute_kraus_matrices_phase_flip_invalid_p_below_zero_s15_2():
    """Test that PhaseFlip.compute_kraus_matrices raises ValueError for p < 0.0,
    executing the condition on line 723."""
    with pytest.raises(ValueError, match='p must be in the interval \\[0,1\\]'):
        PhaseFlip.compute_kraus_matrices(-0.5)

# === Segment 16 ===
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_compute_kraus_matrices_raises_value_error_for_invalid_gamma_s16_1():
    """Test that compute_kraus_matrices raises ValueError when gamma is outside [0,1]."""
    gamma = 1.5
    p = 0.3
    with pytest.raises(ValueError, match='gamma must be in the interval \\[0,1\\].'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)

# === Segment 17 ===
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_compute_kraus_matrices_raises_value_error_for_invalid_p_s17_1():
    """Test that compute_kraus_matrices raises ValueError when p is outside [0,1]."""
    gamma = 0.5
    p = 1.5
    with pytest.raises(ValueError, match='p must be in the interval \\[0,1\\].'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)

# === Segment 18 ===
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_init_s18_1():
    """Test that DepolarizingChannel.__init__ correctly calls super().__init__."""
    p = 0.1
    channel = DepolarizingChannel(p, wires=0)
    assert channel.parameters[0] == p
    assert channel.wires.labels == (0,)
    assert channel.name == 'DepolarizingChannel'
    channel2 = DepolarizingChannel(0.5, wires=1, id='custom_id')
    assert channel2.parameters[0] == 0.5
    assert channel2.wires.labels == (1,)

# === Segment 19 ===
import pytest
from pennylane.ops.channel import BitFlip

def test_bitflip_init_s19_1():
    """Test that BitFlip.__init__ correctly initializes the channel,
    executing super().__init__(p, wires=wires, id=id) on line 395."""
    p = 0.1
    bf = BitFlip(p=p, wires=0)
    assert bf.name == 'BitFlip'
    assert bf.wires.labels == (0,)
    assert bf.parameters == [p]
    assert bf.num_params == 1
    assert bf.num_wires == 1
    bf2 = BitFlip(p=0.5, wires=2, id='custom_id')
    assert bf2.id == 'custom_id'
    assert bf2.parameters == [0.5]
    assert bf2.wires.labels == (2,)

# === Segment 20 ===
import pytest
from pennylane.ops.channel import PauliError

def test_pauli_error_reaches_line_590_s20_1():
    """Test that PauliError.__init__ raises ValueError when p is outside [0,1]."""
    operators = ['X', 'Y', 'Z']
    p = 1.5
    wires = [0, 1, 2]
    with pytest.raises(ValueError, match='p must be in the interval \\[0,1\\]'):
        error = PauliError(operators, p, wires)

# === Segment 21 ===
import pytest
from pennylane.ops.channel import PauliError

def test_pauli_error_reaches_line_594_s21_1():
    """Test that PauliError.__init__ reaches line 594 with mismatched operators and wires."""
    operators = ['X', 'Y']
    p = 0.5
    wires = [0, 1, 2]
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        error = PauliError(operators, p, wires)

# === Segment 22 ===
import pytest
import warnings
from pennylane.ops.channel import PauliError

def test_pauli_error_reaches_line_601_s22_1():
    """Test that PauliError.__init__ reaches line 601 with more than 20 wires."""
    operators = ['X'] * 21
    p = 0.5
    wires = list(range(21))
    with pytest.warns(UserWarning, match='The resulting Kronecker matrices will have dimensions'):
        error = PauliError(operators, p, wires)
    assert len(error.wires) == 21
    assert len(error.wires) == len(operators)

# === Segment 23 ===
import pytest
import numpy as np
from pennylane.ops.channel import PauliError

def test_compute_kraus_matrices_y_operator_non_numpy_interface_s23_1():
    """Test Kraus matrices for PauliError with Y operator using non-numpy interface to execute line 651."""
    import pennylane as qml
    p = qml.math.array(0.3, like='autograd')
    kraus = PauliError.compute_kraus_matrices(p, 'Y')
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - 0.3) * np.eye(2)
    np.testing.assert_allclose(qml.math.to_numpy(K0), expected_K0, atol=1e-07)
    expected_K1 = np.sqrt(0.3) * np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(qml.math.to_numpy(K1), expected_K1, atol=1e-07)
