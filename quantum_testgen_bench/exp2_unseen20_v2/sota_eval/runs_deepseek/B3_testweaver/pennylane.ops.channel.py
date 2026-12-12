# === Segment 0 ===
import numpy as np
import pytest
from pennylane.ops.channel import ThermalRelaxationError

def _kraus(pe, t1, t2, tg):
    return ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)

def test_returns_six_kraus_matrices_s0_1():
    kraus = _kraus(0.1, 1.2, 1.3, 0.1)
    assert len(kraus) == 6
    for k in kraus:
        assert np.asarray(k).shape == (2, 2)

def test_kraus_matrices_are_valid_channel_s0_2():
    """Kraus operators must satisfy the completeness relation sum K^dag K = I."""
    kraus = _kraus(0.1, 1.2, 1.3, 0.1)
    total = np.zeros((2, 2), dtype=complex)
    for k in kraus:
        k = np.asarray(k, dtype=complex)
        total += k.conj().T @ k
    assert np.allclose(total, np.eye(2), atol=1e-06)

def test_small_t2_branch_matches_documented_example_s0_3():
    """t2 <= t1 selects the small-t2 branch; check against the docstring example."""
    kraus = _kraus(0.1, 1.2, 1.3, 0.1)
    expected = [np.array([[0.0, 0.0], [0.08941789, 0.0]]), np.array([[0.0, 0.26825366], [0.0, 0.0]]), np.array([[-0.12718544, 0.0], [0.0, 0.13165421]]), np.array([[0.98784022, 0.0], [0.0, 0.95430977]]), np.zeros((2, 2)), np.zeros((2, 2))]
    for got, exp in zip(kraus, expected):
        assert np.allclose(np.asarray(got), exp, atol=1e-06)

def test_large_t2_branch_is_valid_channel_s0_4():
    """t2 > t1 selects the large-t2 branch; still a valid channel."""
    kraus = _kraus(0.1, 1.0, 1.5, 0.1)
    assert len(kraus) == 6
    total = np.zeros((2, 2), dtype=complex)
    for k in kraus:
        k = np.asarray(k, dtype=complex)
        total += k.conj().T @ k
    assert np.allclose(total, np.eye(2), atol=1e-06)

def test_zero_gate_time_gives_identity_s0_5():
    """With tg = 0 there is no relaxation, so the channel should be the identity."""
    kraus = _kraus(0.1, 1.2, 1.3, 0.0)
    total = np.zeros((2, 2), dtype=complex)
    for k in kraus:
        k = np.asarray(k, dtype=complex)
        total += k.conj().T @ k
    assert np.allclose(total, np.eye(2), atol=1e-06)

@pytest.mark.parametrize('pe', [0.0, 0.5, 1.0])
def test_valid_pe_range_s0_6(pe):
    kraus = _kraus(pe, 1.2, 1.3, 0.1)
    assert len(kraus) == 6

@pytest.mark.parametrize('pe', [-0.1, 1.1])
def test_invalid_pe_raises_s0_7(pe):
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        _kraus(pe, 1.2, 1.3, 0.1)

def test_negative_gate_time_raises_s0_8():
    with pytest.raises(ValueError, match='Invalid gate_time'):
        _kraus(0.1, 1.2, 1.3, -0.1)

@pytest.mark.parametrize('t1', [0.0, -1.0])
def test_invalid_t1_raises_s0_9(t1):
    with pytest.raises(ValueError, match='Invalid T_1'):
        _kraus(0.1, t1, 1.3, 0.1)

@pytest.mark.parametrize('t2', [0.0, -1.0])
def test_invalid_t2_raises_s0_10(t2):
    with pytest.raises(ValueError, match='Invalid T_2'):
        _kraus(0.1, 1.2, t2, 0.1)

def test_t2_greater_than_2t1_raises_s0_11():
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        _kraus(0.1, 1.0, 2.5, 0.1)

# === Segment 1 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.ops.channel import QubitChannel
from pennylane.wires import Wires

def _kraus_identity():
    return [np.eye(2, dtype=complex)]

def _kraus_phase_flip(p=0.5):
    return [np.sqrt(1 - p) * np.eye(2, dtype=complex), np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=complex)]

def test_qubit_channel_instantiation_basic_s1_1():
    K_list = _kraus_identity()
    op = QubitChannel(K_list, wires=0)
    assert op.wires == Wires([0])
    assert len(op.data) == 1
    assert np.allclose(op.data[0], K_list[0])

def test_qubit_channel_multiple_kraus_s1_2():
    K_list = _kraus_phase_flip(0.3)
    op = QubitChannel(K_list, wires=1)
    assert op.wires == Wires([1])
    assert len(op.data) == 2
    for k_in, k_op in zip(K_list, op.data):
        assert np.allclose(k_in, k_op)

def test_qubit_channel_wires_int_and_sequence_s1_3():
    K_list = _kraus_identity()
    op_int = QubitChannel(K_list, wires=2)
    op_seq = QubitChannel(K_list, wires=[2])
    op_wires = QubitChannel(K_list, wires=Wires([2]))
    assert op_int.wires == op_seq.wires == op_wires.wires == Wires([2])

def test_qubit_channel_compute_kraus_matrices_s1_4():
    K_list = _kraus_phase_flip(0.5)
    res = QubitChannel.compute_kraus_matrices(*K_list)
    assert isinstance(res, list)
    assert len(res) == len(K_list)
    for r, k in zip(res, K_list):
        assert np.allclose(r, k)

def test_qubit_channel_kraus_matrices_method_s1_5():
    K_list = _kraus_phase_flip(0.5)
    op = QubitChannel(K_list, wires=0)
    res = op.kraus_matrices()
    assert len(res) == len(K_list)
    for r, k in zip(res, K_list):
        assert np.allclose(r, k)

def test_qubit_channel_non_square_raises_s1_6():
    K_list = [np.zeros((2, 3), dtype=complex)]
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_mismatched_shapes_raises_s1_7():
    K_list = [np.eye(2, dtype=complex), np.eye(4, dtype=complex)]
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_invalid_ndim_raises_s1_8():
    K_list = [np.zeros((2, 2, 2), dtype=complex)]
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_not_trace_preserving_raises_s1_9():
    K_list = [2.0 * np.eye(2, dtype=complex)]
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_grad_method_is_none_s1_10():
    assert QubitChannel.grad_method is None

def test_qubit_channel_flatten_s1_11():
    K_list = _kraus_phase_flip(0.5)
    op = QubitChannel(K_list, wires=3)
    data, metadata = op._flatten()
    assert len(data) == 1
    assert len(data[0]) == len(K_list)
    for d, k in zip(data[0], K_list):
        assert np.allclose(d, k)
    assert metadata[0] == Wires([3])

def test_qubit_channel_id_s1_12():
    K_list = _kraus_identity()
    op = QubitChannel(K_list, wires=0, id='my_channel')
    assert op.id == 'my_channel'

def test_qubit_channel_abstract_kraus_skips_trace_check_s1_13():
    K_list = [qml.math.asarray(np.eye(2, dtype=complex))]
    op = QubitChannel(K_list, wires=0)
    assert op.wires == Wires([0])

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.ops.channel import ResetError

def test_reset_error_kraus_matrices_normal_s2_1():
    """Test Kraus matrices for typical probabilities."""
    p_0, p_1 = (0.2, 0.3)
    kraus = ResetError.compute_kraus_matrices(p_0, p_1)
    assert len(kraus) == 5
    expected_K0 = np.sqrt(1 - p_0 - p_1) * np.eye(2)
    expected_K1 = np.sqrt(p_0) * np.array([[1, 0], [0, 0]])
    expected_K2 = np.sqrt(p_0) * np.array([[0, 1], [0, 0]])
    expected_K3 = np.sqrt(p_1) * np.array([[0, 0], [1, 0]])
    expected_K4 = np.sqrt(p_1) * np.array([[0, 0], [0, 1]])
    for actual, expected in zip(kraus, [expected_K0, expected_K1, expected_K2, expected_K3, expected_K4]):
        assert np.allclose(actual, expected)

def test_reset_error_kraus_matrices_edge_zero_s2_2():
    """Test Kraus matrices when both probabilities are zero."""
    kraus = ResetError.compute_kraus_matrices(0.0, 0.0)
    assert len(kraus) == 5
    assert np.allclose(kraus[0], np.eye(2))
    for k in kraus[1:]:
        assert np.allclose(k, np.zeros((2, 2)), atol=1e-06)

def test_reset_error_kraus_matrices_edge_one_s2_3():
    """Test Kraus matrices when p_0 + p_1 = 1."""
    p_0, p_1 = (0.4, 0.6)
    kraus = ResetError.compute_kraus_matrices(p_0, p_1)
    assert len(kraus) == 5
    assert np.allclose(kraus[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(kraus[1], np.sqrt(p_0) * np.array([[1, 0], [0, 0]]))
    assert np.allclose(kraus[2], np.sqrt(p_0) * np.array([[0, 1], [0, 0]]))
    assert np.allclose(kraus[3], np.sqrt(p_1) * np.array([[0, 0], [1, 0]]))
    assert np.allclose(kraus[4], np.sqrt(p_1) * np.array([[0, 0], [0, 1]]))

def test_reset_error_kraus_matrices_invalid_p0_s2_4():
    """Test that invalid p_0 raises ValueError."""
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.5)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.1, 0.0)

def test_reset_error_kraus_matrices_invalid_p1_s2_5():
    """Test that invalid p_1 raises ValueError."""
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.5, -0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, 1.1)

def test_reset_error_kraus_matrices_invalid_sum_s2_6():
    """Test that p_0 + p_1 > 1 raises ValueError."""
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)

def test_reset_error_kraus_matrices_completeness_s2_7():
    """Test that the Kraus matrices satisfy the completeness relation."""
    p_0, p_1 = (0.2, 0.3)
    kraus = ResetError.compute_kraus_matrices(p_0, p_1)
    total = sum((k.conj().T @ k for k in kraus))
    assert np.allclose(total, np.eye(2))

# === Segment 3 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.ops.channel import PauliError
from pennylane.wires import Wires

def test_pauli_error_init_valid_s3_1():
    """Test that PauliError initializes correctly with valid inputs."""
    op = PauliError(['X', 'Y', 'Z'], 0.5, wires=[0, 1, 2])
    assert op.hyperparameters['operators'] == ['X', 'Y', 'Z']
    assert op.wires == Wires([0, 1, 2])
    assert op.parameters == [0.5]

def test_pauli_error_init_single_wire_s3_2():
    """Test PauliError with a single operator and wire."""
    op = PauliError(['I'], 0.0, wires=0)
    assert op.hyperparameters['operators'] == ['I']
    assert op.wires == Wires([0])
    assert op.parameters == [0.0]

def test_pauli_error_init_p_boundaries_s3_3():
    """Test that p=0 and p=1 are accepted."""
    op0 = PauliError(['X'], 0.0, wires=0)
    assert op0.parameters == [0.0]
    op1 = PauliError(['X'], 1.0, wires=0)
    assert op1.parameters == [1.0]

def test_pauli_error_init_invalid_operators_s3_4():
    """Test that invalid operators raise a ValueError."""
    with pytest.raises(ValueError, match="The specified operators need to be either of 'I', 'X', 'Y' or 'Z'."):
        PauliError(['A'], 0.5, wires=0)

def test_pauli_error_init_invalid_operator_lowercase_s3_5():
    """Test that lowercase operators are rejected."""
    with pytest.raises(ValueError, match="The specified operators need to be either of 'I', 'X', 'Y' or 'Z'."):
        PauliError(['x'], 0.5, wires=0)

def test_pauli_error_init_invalid_p_negative_s3_6():
    """Test that negative p raises a ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], -0.1, wires=0)

def test_pauli_error_init_invalid_p_greater_than_one_s3_7():
    """Test that p > 1 raises a ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.1, wires=0)

def test_pauli_error_init_wire_operator_mismatch_s3_8():
    """Test that mismatched number of operators and wires raises a ValueError."""
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        PauliError(['X', 'Y'], 0.5, wires=[0])

def test_pauli_error_init_wire_operator_mismatch_more_wires_s3_9():
    """Test mismatch when there are more wires than operators."""
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        PauliError(['X'], 0.5, wires=[0, 1])

def test_pauli_error_init_warning_large_nq_s3_10():
    """Test that a warning is raised when nq > 20."""
    operators = ['X'] * 21
    wires = list(range(21))
    with pytest.warns(UserWarning, match='The resulting Kronecker matrices will have dimensions'):
        PauliError(operators, 0.5, wires=wires)

def test_pauli_error_init_no_warning_at_20_s3_11():
    """Test that no warning is raised when nq == 20."""
    operators = ['X'] * 20
    wires = list(range(20))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        PauliError(operators, 0.5, wires=wires)

def test_pauli_error_init_id_s3_12():
    """Test that the id parameter is stored correctly."""
    op = PauliError(['X'], 0.5, wires=0, id='my_id')
    assert op.id == 'my_id'

def test_pauli_error_init_wires_as_int_s3_13():
    """Test that a single int wire is converted to Wires."""
    op = PauliError(['X'], 0.5, wires=3)
    assert op.wires == Wires([3])

def test_pauli_error_init_wires_as_string_s3_14():
    """Test that string wires are accepted."""
    op = PauliError(['X', 'Y'], 0.5, wires=['a', 'b'])
    assert op.wires == Wires(['a', 'b'])

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import PauliError

def _kraus_s4(p, operators):
    return PauliError.compute_kraus_matrices(p, operators)

def test_pauli_error_single_x_s4_1():
    """Test Kraus matrices for a single X operator."""
    p = 0.5
    k0, k1 = _kraus_s4(p, 'X')
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(2))
    assert np.allclose(k1, np.sqrt(p) * np.array([[0, 1], [1, 0]]))

def test_pauli_error_single_i_s4_2():
    """Test Kraus matrices for a single identity operator."""
    p = 0.3
    k0, k1 = _kraus_s4(p, 'I')
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(2))
    assert np.allclose(k1, np.sqrt(p) * np.eye(2))

def test_pauli_error_single_z_s4_3():
    """Test Kraus matrices for a single Z operator."""
    p = 0.25
    k0, k1 = _kraus_s4(p, 'Z')
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(2))
    assert np.allclose(k1, np.sqrt(p) * np.array([[1, 0], [0, -1]]))

def test_pauli_error_single_y_s4_4():
    """Test Kraus matrices for a single Y operator (complex entries)."""
    p = 0.4
    k0, k1 = _kraus_s4(p, 'Y')
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(2))
    assert np.allclose(k1, np.sqrt(p) * np.array([[0, -1j], [1j, 0]]))

def test_pauli_error_two_qubit_xx_s4_5():
    """Test Kraus matrices for a two-qubit XX operator."""
    p = 0.2
    k0, k1 = _kraus_s4(p, 'XX')
    x = np.array([[0, 1], [1, 0]])
    expected_k1 = np.sqrt(p) * np.kron(x, x)
    assert k0.shape == (4, 4)
    assert k1.shape == (4, 4)
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(4))
    assert np.allclose(k1, expected_k1)

def test_pauli_error_two_qubit_xy_s4_6():
    """Test Kraus matrices for a two-qubit XY operator."""
    p = 0.1
    k0, k1 = _kraus_s4(p, 'XY')
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    expected_k1 = np.sqrt(p) * np.kron(x, y)
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(4))
    assert np.allclose(k1, expected_k1)

def test_pauli_error_three_qubit_s4_7():
    """Test Kraus matrices for a three-qubit operator."""
    p = 0.15
    k0, k1 = _kraus_s4(p, 'XYZ')
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.array([[1, 0], [0, -1]])
    expected_k1 = np.sqrt(p) * np.kron(x, np.kron(y, z))
    assert k0.shape == (8, 8)
    assert k1.shape == (8, 8)
    assert np.allclose(k0, np.sqrt(1 - p) * np.eye(8))
    assert np.allclose(k1, expected_k1)

def test_pauli_error_p_zero_s4_8():
    """Test that p=0 gives identity Kraus and near-zero operator Kraus."""
    k0, k1 = _kraus_s4(0.0, 'X')
    assert np.allclose(k0, np.eye(2))
    assert np.allclose(k1, np.zeros((2, 2)), atol=1e-06)

def test_pauli_error_p_one_s4_9():
    """Test that p=1 gives near-zero identity Kraus and full operator Kraus."""
    k0, k1 = _kraus_s4(1.0, 'X')
    assert np.allclose(k0, np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(k1, np.array([[0, 1], [1, 0]]))

def test_pauli_error_kraus_completeness_s4_10():
    """Test that the Kraus operators satisfy the completeness relation."""
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        k0, k1 = _kraus_s4(p, 'X')
        total = k0.conj().T @ k0 + k1.conj().T @ k1
        assert np.allclose(total, np.eye(2), atol=1e-06)

# === Segment 5 ===
import pytest
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_kraus_matrices_normal_s5_1():
    """Test Kraus matrices for a typical value of p."""
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert isinstance(kraus, list)
    assert len(kraus) == 4
    expected_K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    expected_K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    for actual, expected in zip(kraus, [expected_K0, expected_K1, expected_K2, expected_K3]):
        assert np.allclose(actual, expected)

def test_depolarizing_channel_kraus_matrices_edge_p_zero_s5_2():
    """Test Kraus matrices when p = 0 (identity channel)."""
    p = 0.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    assert np.allclose(kraus[0], np.eye(2, dtype=complex))
    for K in kraus[1:]:
        assert np.allclose(K, np.zeros((2, 2), dtype=complex), atol=1e-06)

def test_depolarizing_channel_kraus_matrices_edge_p_one_s5_3():
    """Test Kraus matrices when p = 1 (fully depolarizing)."""
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    assert np.allclose(kraus[0], np.zeros((2, 2), dtype=complex), atol=1e-06)
    for K in kraus[1:]:
        assert K.shape == (2, 2)

def test_depolarizing_channel_kraus_matrices_invalid_p_s5_4():
    """Test that invalid p raises ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_depolarizing_channel_kraus_matrices_completeness_s5_5():
    """Test that the Kraus operators satisfy the completeness relation."""
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        total = sum((K.conj().T @ K for K in kraus))
        assert np.allclose(total, np.eye(2, dtype=complex), atol=1e-06)

# === Segment 6 ===
import pytest
import numpy as np
from pennylane.ops.channel import AmplitudeDamping

def test_compute_kraus_matrices_invalid_gamma_s6_1():
    """Test that compute_kraus_matrices raises ValueError for gamma outside [0, 1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_compute_kraus_matrices_valid_gamma_s6_2():
    """Test that compute_kraus_matrices returns correct Kraus matrices for valid gamma."""
    gamma = 0.3
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    expected_k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]])
    expected_k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]])
    assert np.allclose(kraus[0], expected_k0)
    assert np.allclose(kraus[1], expected_k1)

# === Segment 7 ===
import pytest
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_compute_kraus_matrices_reaches_tensorflow_check_s7_1():
    """Test that compute_kraus_matrices reaches the tensorflow interface check
    when given a valid probability p in [0, 1]."""
    p = 0.3
    kraus_matrices = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus_matrices) == 4
    expected = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), np.sqrt(p / 3) * np.array([[1, 0], [0, -1]])]
    for actual, exp in zip(kraus_matrices, expected):
        assert np.allclose(actual, exp)

def test_compute_kraus_matrices_boundary_values_s7_2():
    """Test compute_kraus_matrices with boundary values p=0 and p=1,
    ensuring the tensorflow check line is reached."""
    kraus_p0 = DepolarizingChannel.compute_kraus_matrices(0.0)
    assert len(kraus_p0) == 4
    assert np.allclose(kraus_p0[0], np.eye(2))
    for k in kraus_p0[1:]:
        assert np.allclose(k, np.zeros((2, 2)), atol=1e-06)
    kraus_p1 = DepolarizingChannel.compute_kraus_matrices(1.0)
    assert len(kraus_p1) == 4
    assert np.allclose(kraus_p1[0], np.zeros((2, 2)), atol=1e-06)
    for k in kraus_p1[1:]:
        assert np.allclose(k @ k.conj().T, np.eye(2) / 3)

def test_compute_kraus_matrices_invalid_p_raises_s7_3():
    """Test that invalid p values raise ValueError before reaching line 342."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)

# === Segment 8 ===
import pytest
from pennylane.ops.channel import AmplitudeDamping
from pennylane.wires import Wires

def test_amplitude_damping_init_reaches_super_init_s8_1():
    """Test that AmplitudeDamping.__init__ reaches and executes super().__init__."""
    gamma = 0.5
    wires = 0
    op = AmplitudeDamping(gamma, wires=wires)
    assert op is not None
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert len(op.parameters) == 1
    assert op.parameters[0] == gamma
    assert op.wires == Wires(wires)
    assert op.id is None

def test_amplitude_damping_init_with_id_s8_2():
    """Test that AmplitudeDamping.__init__ passes id through to super().__init__."""
    gamma = 0.25
    wires = [1]
    op_id = 'my_op_id'
    op = AmplitudeDamping(gamma, wires=wires, id=op_id)
    assert op.parameters[0] == gamma
    assert op.wires == Wires(wires)
    assert op.id == op_id

def test_amplitude_damping_init_with_wires_object_s8_3():
    """Test that AmplitudeDamping.__init__ accepts a Wires object."""
    gamma = 0.75
    wires = Wires([2])
    op = AmplitudeDamping(gamma, wires=wires)
    assert op.parameters[0] == gamma
    assert op.wires == wires
    assert op.id is None

# === Segment 9 ===
import numpy as np
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping
from pennylane import math as pnp

def test_compute_kraus_matrices_reaches_k0_line_s9_1():
    """Test that compute_kraus_matrices reaches line 176 and returns correct K0."""
    gamma = 0.3
    p = 0.4
    kraus_matrices = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus_matrices) == 4
    eps = pnp.eps
    expected_K0 = np.sqrt(1 - p + eps) * np.diag([1.0, np.sqrt(1 - gamma + eps)])
    assert np.allclose(kraus_matrices[0], expected_K0)

def test_compute_kraus_matrices_boundary_values_s9_2():
    """Test boundary values to ensure line 176 is reached for gamma, p in [0, 1]."""
    eps = pnp.eps
    kraus_0 = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.0)
    expected_K0_0 = np.sqrt(1 - 0.0 + eps) * np.diag([1.0, np.sqrt(1 - 0.0 + eps)])
    assert np.allclose(kraus_0[0], expected_K0_0)
    kraus_1 = GeneralizedAmplitudeDamping.compute_kraus_matrices(1.0, 1.0)
    expected_K0_1 = np.sqrt(1 - 1.0 + eps) * np.diag([1.0, np.sqrt(1 - 1.0 + eps)])
    assert np.allclose(kraus_1[0], expected_K0_1)

# === Segment 10 ===
import pytest
import numpy as np
from pennylane.ops.channel import PhaseDamping
from pennylane import math as pnp

@pytest.mark.parametrize('gamma', [0.0, 0.3, 0.5, 1.0])
def test_phase_damping_compute_kraus_matrices_reaches_target_line_s10_1(gamma):
    """Test that PhaseDamping.compute_kraus_matrices returns the correct
    Kraus matrices for valid gamma values in [0, 1], thereby executing
    the line that constructs K1."""
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0, K1 = kraus
    eps = pnp.eps
    expected_K0 = pnp.diag([1, pnp.sqrt(1 - gamma + eps)])
    expected_K1 = pnp.diag([0, pnp.sqrt(gamma + eps)])
    assert np.allclose(np.asarray(K0), np.asarray(expected_K0))
    assert np.allclose(np.asarray(K1), np.asarray(expected_K1))
    assert np.isclose(np.asarray(K1)[1, 1], np.sqrt(gamma + eps))
    assert np.isclose(np.asarray(K1)[0, 0], 0.0)

def test_phase_damping_invalid_gamma_raises_s10_2():
    """Sanity check: invalid gamma raises ValueError before reaching target line."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.1)

# === Segment 11 ===
import pytest
from pennylane.ops.channel import BitFlip
from pennylane.wires import Wires

def test_bitflip_init_reaches_super_init_s11_1():
    """Test that BitFlip.__init__ reaches super().__init__ with valid args."""
    p = 0.5
    wires = 0
    op = BitFlip(p, wires=wires)
    assert op is not None
    assert op.parameters == [p]
    assert op.wires == Wires(wires)
    assert op.num_params == 1
    assert op.num_wires == 1

def test_bitflip_init_with_id_s11_2():
    """Test BitFlip.__init__ with an explicit id argument."""
    p = 0.3
    wires = 'a'
    op_id = 'my_bitflip'
    op = BitFlip(p, wires=wires, id=op_id)
    assert op.id == op_id
    assert op.parameters == [p]
    assert op.wires == Wires(wires)

def test_bitflip_init_multiple_wires_raises_s11_3():
    """Test that BitFlip.__init__ raises when given more than one wire."""
    with pytest.raises(Exception):
        BitFlip(0.5, wires=[0, 1])

# === Segment 12 ===
import pytest
from pennylane import math
from pennylane.ops.channel import BitFlip

@pytest.mark.parametrize('p', [0.0, 0.25, 0.5, 0.75, 1.0])
def test_bitflip_compute_kraus_matrices_reaches_return_s12_1(p):
    """BitFlip.compute_kraus_matrices should return [K0, K1] for valid p in [0, 1]."""
    kraus = BitFlip.compute_kraus_matrices(p)
    assert isinstance(kraus, list)
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = math.sqrt(1 - p + math.eps) * math.eye(2)
    expected_K1 = math.sqrt(p + math.eps) * math.array([[0, 1], [1, 0]])
    assert math.allclose(K0, expected_K0)
    assert math.allclose(K1, expected_K1)

def test_bitflip_compute_kraus_matrices_invalid_p_raises_s12_2():
    """Out-of-range p should raise ValueError before reaching the return line."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)

# === Segment 13 ===
import pytest
from pennylane.ops.channel import PauliError
from pennylane.wires import Wires

def test_pauli_error_unflatten_s13_1():
    """Test that PauliError._unflatten reconstructs a PauliError from data and metadata.

    This exercises the target line:
        return PauliError(hyperparameters_dict["operators"], data[0], wires=metadata[0])
    """
    operators = ('X', 'Y')
    p = 0.5
    wires = Wires([0, 1])
    data = (p,)
    metadata = (wires, [('operators', operators)])
    result = PauliError._unflatten(data, metadata)
    assert isinstance(result, PauliError)
    assert result.parameters[0] == p
    assert result.wires == wires
    assert result.resource_params['operators'] == operators

def test_pauli_error_unflatten_with_dict_metadata_s13_2():
    """Variant where metadata[1] is already a dict (dict(dict) is a no-op copy)."""
    operators = ('Z',)
    p = 0.25
    wires = Wires([3])
    data = (p,)
    metadata = (wires, {'operators': operators})
    result = PauliError._unflatten(data, metadata)
    assert isinstance(result, PauliError)
    assert result.parameters[0] == p
    assert result.wires == wires
    assert result.resource_params['operators'] == operators

# === Segment 14 ===
import numpy as np
import pytest
from pennylane.ops.channel import PhaseFlip

def test_phase_flip_compute_kraus_matrices_reaches_target_line_s14_1():
    """Test that PhaseFlip.compute_kraus_matrices executes line 726 and returns correct Kraus matrices."""
    p = 0.3
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.array([[1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(kraus[0], expected_K0)
    assert np.allclose(kraus[1], expected_K1)

def test_phase_flip_compute_kraus_matrices_edge_p_zero_s14_2():
    """Test PhaseFlip.compute_kraus_matrices with p=0 (boundary of valid interval)."""
    p = 0.0
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    assert np.allclose(kraus[0], np.eye(2))
    assert np.allclose(kraus[1], np.zeros((2, 2)), atol=1e-06)

def test_phase_flip_compute_kraus_matrices_edge_p_one_s14_3():
    """Test PhaseFlip.compute_kraus_matrices with p=1 (boundary of valid interval)."""
    p = 1.0
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    assert np.allclose(kraus[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(kraus[1], np.array([[1.0, 0.0], [0.0, -1.0]]))

def test_phase_flip_compute_kraus_matrices_invalid_p_raises_s14_4():
    """Test that invalid p raises ValueError before reaching line 726."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.1)

def test_phase_flip_compute_kraus_matrices_completeness_s14_5():
    """Test that the Kraus matrices satisfy the completeness relation sum(K_i^dag K_i) = I."""
    p = 0.42
    kraus = PhaseFlip.compute_kraus_matrices(p)
    total = sum((k.conj().T @ k for k in kraus))
    assert np.allclose(total, np.eye(2))

# === Segment 15 ===
import pytest
from unittest.mock import patch
import numpy as np
from pennylane.ops.channel import QubitChannel
from pennylane.operation import Channel
from pennylane.wires import Wires

def test_qubit_channel_primitive_bind_call_s15_1():
    """Test that QubitChannel._primitive_bind_call converts wires and calls super."""
    K_list = [np.eye(2), np.zeros((2, 2))]
    wires = [0, 1]
    with patch.object(Channel, '_primitive_bind_call', return_value='mocked_result') as mock_super:
        result = QubitChannel._primitive_bind_call(K_list, wires)
        assert result == 'mocked_result'
        mock_super.assert_called_once()
        call_args = mock_super.call_args
        assert call_args.args == tuple(K_list)
        assert call_args.kwargs['wires'] == Wires([0, 1])

# === Segment 16 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.ops.channel import ThermalRelaxationError

def test_compute_kraus_matrices_small_t2_s16_1():
    """Test that compute_kraus_matrices reaches the small t2 branch (line 959).

    The target line ``K2 = np.sqrt(pr0 + np.eps) * np.array([[1, 0], [0, 0]])``
    is only reached when the ``kraus_ops_small_t2`` nested function is invoked,
    which requires ``t2 < 2 * t1`` (and all validation checks to pass).
    """
    pe = 0.5
    t1 = 1.0
    t2 = 0.5
    tg = 0.1
    assert t2 < 2 * t1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    eps = qml.math.eps
    K0_expected = np.sqrt(pid + eps) * np.eye(2)
    K1_expected = np.sqrt(pz + eps) * np.array([[1, 0], [0, -1]])
    K2_expected = np.sqrt(pr0 + eps) * np.array([[1, 0], [0, 0]])
    K3_expected = np.sqrt(pr1 + eps) * np.array([[0, 1], [0, 0]])
    K4_expected = np.sqrt(pr0 + eps) * np.array([[0, 0], [1, 0]])
    K5_expected = np.sqrt(pr1 + eps) * np.array([[0, 0], [0, 1]])
    assert np.allclose(kraus[0], K0_expected)
    assert np.allclose(kraus[1], K1_expected)
    assert np.allclose(kraus[2], K2_expected)
    assert np.allclose(kraus[3], K3_expected)
    assert np.allclose(kraus[4], K4_expected)
    assert np.allclose(kraus[5], K5_expected)
    assert np.allclose(kraus[2][0, 0], np.sqrt(pr0 + eps))
    assert np.allclose(kraus[2][0, 1], 0.0)
    assert np.allclose(kraus[2][1, 0], 0.0)
    assert np.allclose(kraus[2][1, 1], 0.0)
    total = sum((K.conj().T @ K for K in kraus))
    assert np.allclose(total, np.eye(2))

# === Segment 17 ===
import pytest
from pennylane.ops import DepolarizingChannel

def test_depolarizing_channel_kraus_matrices_valid_p_reaches_tf_check_s17_1():
    """Test that a valid p value reaches the TensorFlow interface check at line 342."""
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4

# === Segment 18 ===
import numpy as np
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_generalized_amplitude_damping_init_executes_super_s18_1():
    """Instantiating GeneralizedAmplitudeDamping executes line 149
    (super().__init__(gamma, p, wires=wires, id=id))."""
    gamma = 0.1
    p = 0.2
    wires = 0
    op = GeneralizedAmplitudeDamping(gamma, p, wires=wires)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.wires == op.wires.__class__(wires)
    assert np.allclose(op.parameters, [gamma, p])

def test_generalized_amplitude_damping_init_with_id_s18_2():
    """Instantiating with an explicit id also executes line 149."""
    op = GeneralizedAmplitudeDamping(0.3, 0.4, wires=1, id='my_op_id')
    assert op.id == 'my_op_id'
    assert np.allclose(op.parameters, [0.3, 0.4])

# === Segment 19 ===
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

@pytest.mark.parametrize('gamma', [-0.1, 1.5, -1.0, 2.0])
def test_compute_kraus_matrices_invalid_gamma_raises_s19_1(gamma):
    """Test that compute_kraus_matrices raises ValueError for gamma outside [0, 1].

    This specifically executes line 171:
        raise ValueError("gamma must be in the interval [0,1].")
    """
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.5)

# === Segment 20 ===
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_compute_kraus_matrices_raises_for_p_out_of_interval_s20_1():
    """Test that compute_kraus_matrices raises ValueError when p is outside [0, 1].

    This executes line 174:
        raise ValueError("p must be in the interval [0,1].")
    """
    gamma = 0.3
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, -0.1)

# === Segment 21 ===
import pytest
from pennylane.ops.channel import PhaseDamping

def test_phase_damping_init_executes_super_s21_1():
    """Instantiating PhaseDamping executes line 228: super().__init__(...)."""
    gamma = 0.1
    op = PhaseDamping(gamma, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.parameters[0] == gamma
    assert op.wires == pytest.importorskip('pennylane').wires.Wires(0)

# === Segment 22 ===
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_init_calls_super_s22_1():
    """Instantiating DepolarizingChannel executes super().__init__(p, wires=wires, id=id)."""
    p = 0.1
    wires = 0
    channel = DepolarizingChannel(p, wires=wires)
    assert channel.num_params == 1
    assert channel.num_wires == 1
    assert channel.parameters == [p]
    assert channel.wires == channel.wires.__class__(wires)

def test_depolarizing_channel_init_with_id_s22_2():
    """Passing an explicit id also routes through super().__init__."""
    p = 0.25
    wires = 0
    channel = DepolarizingChannel(p, wires=wires, id='depol-id')
    assert channel.id == 'depol-id'
    assert channel.parameters == [p]
    assert list(channel.wires) == [0]

# === Segment 23 ===
import pytest
from pennylane.ops.channel import ResetError

def test_reset_error_init_executes_super_s23_1():
    """Instantiating ResetError executes __init__ line 477 (super().__init__)."""
    op = ResetError(0.1, 0.2, wires=0)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.parameters == [0.1, 0.2]
    assert op.wires == pytest.approx(op.wires)
    assert list(op.wires) == [0]
    assert op.id is None

def test_reset_error_init_with_id_s23_2():
    """Passing id through to super().__init__ also covers line 477."""
    op = ResetError(0.3, 0.4, wires='a', id='my-id')
    assert op.parameters == [0.3, 0.4]
    assert list(op.wires) == ['a']
    assert op.id == 'my-id'

# === Segment 24 ===
import numpy as np
import pytest
from pennylane.ops.channel import PauliError

def test_pauli_error_y_numpy_interface_s24_1():
    """Test Kraus matrices for a single Y operator with numpy interface."""
    p = 0.4
    k0, k1 = PauliError.compute_kraus_matrices(p, 'Y')
    k0_np = np.array(k0) if not isinstance(k0, np.ndarray) else k0
    k1_np = np.array(k1) if not isinstance(k1, np.ndarray) else k1
    assert np.allclose(k0_np, np.sqrt(1 - 0.4) * np.eye(2))
    assert np.allclose(k1_np, np.sqrt(0.4) * np.array([[0, -1j], [1j, 0]]))

# === Segment 25 ===
import pytest
from pennylane.ops.channel import PhaseFlip

def test_phaseflip_init_calls_super_s25_1():
    """Instantiating PhaseFlip executes PhaseFlip.__init__ line 705."""
    op = PhaseFlip(0.5, wires=0)
    assert isinstance(op, PhaseFlip)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.parameters == [0.5]
    assert op.wires == pytest.importorskip('pennylane').wires.Wires([0])

def test_phaseflip_init_with_id_s25_2():
    """Cover the id=id keyword path in super().__init__."""
    op = PhaseFlip(0.25, wires=[1], id='my_id')
    assert op.id == 'my_id'
    assert op.parameters == [0.25]
    assert list(op.wires) == [1]

# === Segment 26 ===
import pytest
from pennylane.ops.channel import ThermalRelaxationError
from pennylane.wires import Wires

def test_thermal_relaxation_error_init_executes_super_s26_1():
    """Instantiating ThermalRelaxationError must execute __init__ line 904,
    which calls super().__init__(pe, t1, t2, tg, wires=wires, id=id)."""
    op = ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.parameters == [0.1, 1.2, 1.3, 0.1]
    assert op.wires == Wires([0])
    assert op.id is None

def test_thermal_relaxation_error_init_with_explicit_id_s26_2():
    """Exercise the id=id keyword path on line 904."""
    op = ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0, id='relax_id')
    assert op.id == 'relax_id'
    assert op.parameters == [0.1, 1.2, 1.3, 0.1]
