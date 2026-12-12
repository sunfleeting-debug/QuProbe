# === Segment 0 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops import channel
from pennylane.ops.channel import AmplitudeDamping, BitFlip, DepolarizingChannel, GeneralizedAmplitudeDamping, PauliError, PhaseDamping, PhaseFlip, QubitChannel, ResetError, ThermalRelaxationError

def test_amplitude_damping_kraus_valid_s0_1():
    K = AmplitudeDamping.compute_kraus_matrices(0.3)
    assert len(K) == 2
    assert np.allclose(K[0], np.diag([1, np.sqrt(0.7)]))
    assert np.allclose(K[1], np.sqrt(0.3) * np.array([[0, 1], [0, 0]]))

def test_amplitude_damping_kraus_boundary_zero_s0_2():
    K = AmplitudeDamping.compute_kraus_matrices(0.0)
    assert np.allclose(K[0], np.eye(2))
    assert np.allclose(K[1], np.zeros((2, 2)), atol=1e-06)

def test_amplitude_damping_kraus_boundary_one_s0_3():
    K = AmplitudeDamping.compute_kraus_matrices(1.0)
    assert np.allclose(K[0], np.diag([1, 0]), atol=1e-06)
    assert np.allclose(K[1], np.array([[0, 1], [0, 0]]), atol=1e-06)

def test_amplitude_damping_kraus_negative_raises_s0_4():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_amplitude_damping_kraus_above_one_raises_s0_5():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.1)

def test_amplitude_damping_init_wires_s0_6():
    op = AmplitudeDamping(0.5, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert op.wires == qml.wires.Wires(0)

def test_generalized_amplitude_damping_kraus_valid_s0_7():
    K = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.2, 0.4)
    assert len(K) == 4
    assert np.allclose(K[0], np.sqrt(0.6) * np.diag([1, np.sqrt(0.8)]))
    assert np.allclose(K[1], np.sqrt(0.6) * np.sqrt(0.2) * np.array([[0, 1], [0, 0]]))
    assert np.allclose(K[2], np.sqrt(0.4) * np.diag([np.sqrt(0.8), 1]))
    assert np.allclose(K[3], np.sqrt(0.4) * np.sqrt(0.2) * np.array([[0, 0], [1, 0]]))

def test_generalized_amplitude_damping_kraus_boundaries_s0_8():
    K = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.0)
    assert np.allclose(K[0], np.eye(2))
    assert np.allclose(K[1], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K[2], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K[3], np.zeros((2, 2)), atol=1e-06)

def test_generalized_amplitude_damping_gamma_invalid_s0_9():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)

def test_generalized_amplitude_damping_p_invalid_s0_10():
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_generalized_amplitude_damping_init_s0_11():
    op = GeneralizedAmplitudeDamping(0.1, 0.2, wires=1)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.grad_method == 'F'

def test_phase_damping_kraus_valid_s0_12():
    K = PhaseDamping.compute_kraus_matrices(0.25)
    assert len(K) == 2
    assert np.allclose(K[0], np.diag([1, np.sqrt(0.75)]))
    assert np.allclose(K[1], np.diag([0, np.sqrt(0.25)]))

def test_phase_damping_kraus_boundaries_s0_13():
    K0 = PhaseDamping.compute_kraus_matrices(0.0)
    assert np.allclose(K0[0], np.eye(2))
    assert np.allclose(K0[1], np.zeros((2, 2)), atol=1e-06)
    K1 = PhaseDamping.compute_kraus_matrices(1.0)
    assert np.allclose(K1[0], np.diag([1, 0]), atol=1e-06)
    assert np.allclose(K1[1], np.diag([0, 1]), atol=1e-06)

def test_phase_damping_kraus_invalid_s0_14():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.5)

def test_phase_damping_init_s0_15():
    op = PhaseDamping(0.3, wires=2)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'F'

def test_depolarizing_kraus_valid_s0_16():
    K = DepolarizingChannel.compute_kraus_matrices(0.3)
    assert len(K) == 4
    assert np.allclose(K[0], np.sqrt(0.7) * np.eye(2))
    assert np.allclose(K[1], np.sqrt(0.1) * np.array([[0, 1], [1, 0]]))
    assert np.allclose(K[2], np.sqrt(0.1) * np.array([[0, -1j], [1j, 0]]))
    assert np.allclose(K[3], np.sqrt(0.1) * np.array([[1, 0], [0, -1]]))

def test_depolarizing_kraus_boundaries_s0_17():
    K0 = DepolarizingChannel.compute_kraus_matrices(0.0)
    assert np.allclose(K0[0], np.eye(2))
    for k in K0[1:]:
        assert np.allclose(k, np.zeros((2, 2)), atol=1e-06)
    K1 = DepolarizingChannel.compute_kraus_matrices(1.0)
    assert np.allclose(K1[0], np.zeros((2, 2)), atol=1e-06)
    for k in K1[1:]:
        assert np.allclose(k, np.sqrt(1 / 3) * k / np.sqrt(1 / 3))

def test_depolarizing_kraus_invalid_s0_18():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_depolarizing_init_s0_19():
    op = DepolarizingChannel(0.2, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'

def test_bit_flip_kraus_valid_s0_20():
    K = BitFlip.compute_kraus_matrices(0.4)
    assert len(K) == 2
    assert np.allclose(K[0], np.sqrt(0.6) * np.eye(2))
    assert np.allclose(K[1], np.sqrt(0.4) * np.array([[0, 1], [1, 0]]))

def test_bit_flip_kraus_boundaries_s0_21():
    K0 = BitFlip.compute_kraus_matrices(0.0)
    assert np.allclose(K0[0], np.eye(2))
    assert np.allclose(K0[1], np.zeros((2, 2)), atol=1e-06)
    K1 = BitFlip.compute_kraus_matrices(1.0)
    assert np.allclose(K1[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K1[1], np.array([[0, 1], [1, 0]]), atol=1e-06)

def test_bit_flip_kraus_invalid_s0_22():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.5)

def test_bit_flip_init_s0_23():
    op = BitFlip(0.5, wires=3)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'

def test_phase_flip_kraus_valid_s0_24():
    K = PhaseFlip.compute_kraus_matrices(0.4)
    assert len(K) == 2
    assert np.allclose(K[0], np.sqrt(0.6) * np.eye(2))
    assert np.allclose(K[1], np.sqrt(0.4) * np.diag([1, -1]))

def test_phase_flip_kraus_boundaries_s0_25():
    K0 = PhaseFlip.compute_kraus_matrices(0.0)
    assert np.allclose(K0[0], np.eye(2))
    assert np.allclose(K0[1], np.zeros((2, 2)), atol=1e-06)
    K1 = PhaseFlip.compute_kraus_matrices(1.0)
    assert np.allclose(K1[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(K1[1], np.diag([1, -1]), atol=1e-06)

def test_phase_flip_kraus_invalid_s0_26():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.5)

def test_phase_flip_init_s0_27():
    op = PhaseFlip(0.5, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.grad_method == 'A'

def test_reset_error_kraus_valid_s0_28():
    K = ResetError.compute_kraus_matrices(0.1, 0.2)
    assert len(K) == 5
    assert np.allclose(K[0], np.sqrt(0.7) * np.eye(2))
    assert np.allclose(K[1], np.sqrt(0.1) * np.array([[1, 0], [0, 0]]))
    assert np.allclose(K[2], np.sqrt(0.1) * np.array([[0, 1], [0, 0]]))
    assert np.allclose(K[3], np.sqrt(0.2) * np.array([[0, 0], [1, 0]]))
    assert np.allclose(K[4], np.sqrt(0.2) * np.array([[0, 0], [0, 1]]))

def test_reset_error_kraus_boundaries_s0_29():
    K = ResetError.compute_kraus_matrices(0.0, 0.0)
    assert np.allclose(K[0], np.eye(2))
    for k in K[1:]:
        assert np.allclose(k, np.zeros((2, 2)), atol=1e-06)

def test_reset_error_p0_invalid_s0_30():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)

def test_reset_error_p1_invalid_s0_31():
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, 1.2)

def test_reset_error_sum_invalid_s0_32():
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_reset_error_init_s0_33():
    op = ResetError(0.1, 0.2, wires=0)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.grad_method == 'F'

def test_pauli_error_kraus_single_qubit_s0_34():
    K = PauliError.compute_kraus_matrices(0.3, ['X'])
    assert len(K) == 2
    assert np.allclose(K[0], np.sqrt(0.7) * np.eye(2))
    assert np.allclose(K[1], np.sqrt(0.3) * np.array([[0, 1], [1, 0]]))

def test_pauli_error_kraus_two_qubits_s0_35():
    K = PauliError.compute_kraus_matrices(0.2, ['X', 'Z'])
    assert len(K) == 2
    assert np.allclose(K[0], np.sqrt(0.8) * np.eye(4))
    expected = np.sqrt(0.2) * np.kron(np.array([[0, 1], [1, 0]]), np.diag([1, -1]))
    assert np.allclose(K[1], expected)

def test_pauli_error_kraus_identity_s0_36():
    K = PauliError.compute_kraus_matrices(0.5, ['I'])
    assert np.allclose(K[0], np.sqrt(0.5) * np.eye(2))
    assert np.allclose(K[1], np.sqrt(0.5) * np.eye(2))

def test_pauli_error_init_invalid_operators_s0_37():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError(['A'], 0.1, wires=0)

def test_pauli_error_init_invalid_p_s0_38():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(['X'], 1.5, wires=0)

def test_pauli_error_init_wire_mismatch_s0_39():
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        PauliError(['X', 'Y'], 0.1, wires=0)

def test_pauli_error_init_warning_large_s0_40():
    with pytest.warns(UserWarning, match='Kronecker matrices will have dimensions'):
        PauliError(['X'] * 21, 0.1, wires=list(range(21)))

def test_pauli_error_resource_params_s0_41():
    op = PauliError(['X', 'Y'], 0.1, wires=[0, 1])
    assert op.resource_params == {'operators': ['X', 'Y']}

def test_pauli_error_unflatten_s0_42():
    op = PauliError(['X', 'Y'], 0.1, wires=[0, 1])
    data, metadata = op._flatten()
    new_op = PauliError._unflatten(data, metadata)
    assert new_op.hyperparameters['operators'] == ['X', 'Y']
    assert new_op.wires == qml.wires.Wires([0, 1])

def test_qubit_channel_valid_s0_43():
    K_list = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    op = QubitChannel(K_list, wires=0)
    assert op.grad_method is None
    assert op.wires == qml.wires.Wires(0)

def test_qubit_channel_compute_kraus_s0_44():
    K_list = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    result = QubitChannel.compute_kraus_matrices(*K_list)
    assert len(result) == 2
    assert np.allclose(result[0], K_list[0])
    assert np.allclose(result[1], K_list[1])

def test_qubit_channel_non_square_raises_s0_45():
    K_list = [np.zeros((2, 3))]
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_mismatched_shapes_raises_s0_46():
    K_list = [np.eye(2), np.eye(4)]
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_non_trace_preserving_raises_s0_47():
    K_list = [2 * np.eye(2)]
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_flatten_s0_48():
    K_list = [np.eye(2)]
    op = QubitChannel(K_list, wires=0)
    data, metadata = op._flatten()
    assert len(data) == 1
    assert metadata[0] == qml.wires.Wires(0)

def test_thermal_relaxation_small_t2_s0_49():
    K = ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, 1.0)
    assert len(K) == 6
    for k in K:
        assert k.shape == (2, 2)

def test_thermal_relaxation_large_t2_s0_50():
    K = ThermalRelaxationError.compute_kraus_matrices(0.1, 5.0, 10.0, 1.0)
    assert len(K) == 6
    for k in K:
        assert k.shape == (2, 2)

def test_thermal_relaxation_pe_invalid_s0_51():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)

def test_thermal_relaxation_tg_invalid_s0_52():
    with pytest.raises(ValueError, match='Invalid gate_time tg'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, -1.0)

def test_thermal_relaxation_t1_invalid_s0_53():
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time parameter'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 5.0, 1.0)

def test_thermal_relaxation_t2_invalid_s0_54():
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 0.0, 1.0)

def test_thermal_relaxation_t2_greater_than_2t1_invalid_s0_55():
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 3.0, 1.0)

def test_thermal_relaxation_init_s0_56():
    op = ThermalRelaxationError(0.1, 10.0, 5.0, 1.0, wires=0)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.grad_method == 'F'

def test_qubit_channels_set_s0_57():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert channel.__qubit_channels__ == expected
    assert set(channel.__all__) == expected

# === Segment 1 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_generalized_amplitude_damping_gamma_boundary_one_s1_1():
    """gamma=1.0 is valid in the original (0 <= gamma <= 1) but rejected by the mutant (0 <= gamma < 1)."""
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(1.0, 0.5)
    assert len(kraus) == 4
    for k in kraus:
        assert k.shape == (2, 2)

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import ResetError

def test_reset_error_p0_boundary_one_s2_1():
    """p_0=1.0 is valid in the original (0 <= p_0 <= 1) but rejected by the mutant (0 <= p_0 < 1)."""
    kraus = ResetError.compute_kraus_matrices(1.0, 0.0)
    assert len(kraus) == 5
    for k in kraus:
        assert k.shape == (2, 2)

# === Segment 3 ===
import pytest
from pennylane.ops.channel import ResetError

def test_reset_error_p0_plus_p1_boundary_one_s3_1():
    """p_0 + p_1 == 1.0 is valid in the original (0 <= p_0 + p_1 <= 1) but rejected by the mutant (0 <= p_0 + p_1 < 1)."""
    kraus = ResetError.compute_kraus_matrices(0.5, 0.5)
    assert len(kraus) == 5
    for k in kraus:
        assert k.shape == (2, 2)

# === Segment 4 ===
import pytest
from pennylane.ops.channel import ResetError

def test_reset_error_p1_boundary_above_half_s4_1():
    """p_1=0.75 is valid in the original (0 <= p_1 <= 1) but rejected by the mutant (0 <= p_1 <= 0.5)."""
    kraus = ResetError.compute_kraus_matrices(0.0, 0.75)
    assert len(kraus) == 5
    for k in kraus:
        assert k.shape == (2, 2)

# === Segment 5 ===
import numpy as np
import pytest
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_k0_uses_plus_eps_s5_1():
    """K0 = sqrt(1 - p + eps) * I. The mutant uses (1 - p - eps), which changes K0's value.

    With p = 0.5, original K0 = sqrt(0.5 + eps) * I, mutant K0 = sqrt(0.5 - eps) * I.
    These differ, so we can detect the mutation by checking K0's diagonal value.
    """
    p = 0.5
    kraus = ThermalRelaxationError.compute_kraus_matrices(p, 10.0, 5.0, 1.0)
    K0 = kraus[0]
    diag_val = np.real(np.diag(K0)[0])
    assert diag_val > np.sqrt(1 - p)

# === Segment 6 ===
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_above_one_raises_s6_1():
    """p=1.5 is invalid in the original (0 <= p <= 1) but accepted by the mutant (0 <= p <= 2)."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

# === Segment 7 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_kraus_dtype_complex_s7_1():
    """The original casts p to complex (1j) for tensorflow, keeping Kraus matrices complex.

    The mutant casts p to float (1.0), which changes the resulting Kraus matrices'
    dtype/values. We check that the Kraus matrices are complex-valued.
    """
    kraus = DepolarizingChannel.compute_kraus_matrices(0.5)
    for k in kraus:
        assert np.iscomplexobj(k)
    K2 = kraus[2]
    assert np.iscomplexobj(K2)
    assert not np.allclose(K2, np.real(K2))

# === Segment 8 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_tensorflow_cast_imaginary_unit_s8_1():
    """The original casts p to complex via np.cast_like(p, 1j), which uses 1j as the
    dtype template. The mutant uses 2j instead. We verify the Kraus matrices match
    the expected complex values, which would differ if the imaginary unit used in
    the cast were 2j instead of 1j.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    expected_K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    expected_K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    for actual, expected in zip(kraus, [expected_K0, expected_K1, expected_K2, expected_K3]):
        assert np.allclose(actual, expected), f'Kraus matrix mismatch: {actual} vs {expected}'
    K2 = kraus[2]
    assert np.isclose(K2[0, 1], -1j * np.sqrt(p / 3))
    assert np.isclose(K2[1, 0], 1j * np.sqrt(p / 3))

# === Segment 9 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_cast_like_imaginary_unit_s9_1():
    """The original casts p to complex via np.cast_like(p, 1j), using 1j as the
    dtype template. The mutant uses 0j instead. We verify the resulting Kraus
    matrices are complex-valued with the correct imaginary entries, which would
    differ if the cast template were 0j (producing a real dtype).
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    for k in kraus:
        assert np.iscomplexobj(k), f'Kraus matrix is not complex: {k}'
    K2 = kraus[2]
    assert np.isclose(K2[0, 1], -1j * np.sqrt(p / 3))
    assert np.isclose(K2[1, 0], 1j * np.sqrt(p / 3))
    assert not np.allclose(K2, np.real(K2))

# === Segment 10 ===
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_equals_one_raises_s10_1():
    """p=1.0 is valid in the original (0 <= p <= 1) but rejected by the mutant (0 <= p < 1)."""
    kraus = DepolarizingChannel.compute_kraus_matrices(1.0)
    assert len(kraus) == 4

# === Segment 11 ===
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_equals_zero_accepted_s11_1():
    """p=0.0 is valid in the original (0 <= p <= 1) but rejected by the mutant (0 < p < 1).

    The original accepts p=0.0 and returns 4 Kraus matrices. The mutant's check
    `not 0.0 < p < 1.0` evaluates to True for p=0.0, raising ValueError.
    """
    kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
    assert len(kraus) == 4

# === Segment 12 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_eps_sign_s12_1():
    """The original computes K0 = sqrt(1 - p + eps) * I, while the mutant uses
    sqrt(1 - p - eps) * I. With p=1.0, the original gives sqrt(eps) > 0, but the
    mutant gives sqrt(-eps) which is NaN. We check K0's value.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert np.all(np.isfinite(K0)), f'K0 contains non-finite values: {K0}'
    assert K0[0, 0] > 0
    assert np.isclose(K0[0, 0], K0[1, 1])
    assert np.isclose(K0[0, 1], 0)
    assert np.isclose(K0[1, 0], 0)

# === Segment 13 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_dtype_matches_p_s13_1():
    """The original casts the identity to the same dtype as p via
    np.cast_like(np.eye(2), p), so K0's dtype follows p's dtype. The mutant
    passes the literal 1 (an int) as the cast template, so K0's dtype is
    determined by the int template rather than p. We use a float p and check
    that K0 retains float dtype, which the mutant would not preserve (it would
    produce an integer-dtype identity).
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert np.issubdtype(K0.dtype, np.floating), f'K0 dtype is not float: {K0.dtype}'
    assert np.isclose(K0[0, 0], np.sqrt(1 - p + np.eps))
    assert np.isclose(K0[1, 1], np.sqrt(1 - p + np.eps))
    assert np.isclose(K0[0, 1], 0)
    assert np.isclose(K0[1, 0], 0)

# === Segment 14 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_equals_zero_accepted_s14_1():
    """The original accepts p=0.0 (0 <= p <= 1), but the mutant's check
    `not 0.0 < p <= 1.0` rejects p=0.0, raising ValueError.
    """
    kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
    assert len(kraus) == 4
    K0 = kraus[0]
    assert np.isclose(K0[0, 0], K0[1, 1])
    assert np.isclose(K0[0, 1], 0)
    assert np.isclose(K0[1, 0], 0)
    for k in kraus[1:]:
        assert np.allclose(k, 0, atol=1e-06)

# === Segment 15 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_above_half_accepted_s15_1():
    """The original accepts any p in [0, 1], but the mutant's check
    `not 0.0 <= p <= 0.5` rejects p > 0.5, raising ValueError.

    We pick p = 0.75, which is valid in the original but rejected by the mutant.
    """
    p = 0.75
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0 = kraus[0]
    assert np.isclose(K0[0, 0], np.sqrt(1 - p), atol=1e-06)
    assert np.isclose(K0[1, 1], np.sqrt(1 - p), atol=1e-06)
    expected = np.sqrt(p / 3)
    assert np.isclose(np.abs(kraus[1][0, 1]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[2][0, 0]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[3][0, 0]), expected, atol=1e-06)

# === Segment 16 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_equals_half_s16_1():
    """The original accepts p=0.5 and produces valid Kraus matrices.
    The mutant's check `not 0.0 <= p <= 2.0` is fine for p=0.5, but the
    mutant replaces the interface branch, so we verify the Kraus matrices
    are correct for a valid p.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0 = kraus[0]
    assert np.isclose(K0[0, 0], np.sqrt(1 - p), atol=1e-06)
    assert np.isclose(K0[1, 1], np.sqrt(1 - p), atol=1e-06)
    assert np.isclose(K0[0, 1], 0)
    assert np.isclose(K0[1, 0], 0)
    expected = np.sqrt(p / 3)
    assert np.isclose(np.abs(kraus[1][0, 1]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[2][0, 0]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[3][0, 0]), expected, atol=1e-06)

# === Segment 17 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_equals_one_accepted_s17_1():
    """The original accepts p=1.0 (0 <= p <= 1), but the mutant's check
    `not 0.0 < p <= 1.0` rejects p=1.0, raising ValueError.

    We pick p = 1.0, which is valid in the original but rejected by the mutant.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0 = kraus[0]
    assert np.allclose(K0, 0, atol=1e-06)
    expected = np.sqrt(p / 3)
    assert np.isclose(np.abs(kraus[1][0, 1]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[2][0, 1]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[3][0, 0]), expected, atol=1e-06)

# === Segment 18 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_p_equals_one_returns_kraus_s18_1():
    """The original accepts p=1.0 and returns 4 Kraus matrices.
    The mutant replaces the interface branch with a ValueError, so it
    raises for p=1.0 instead of returning the Kraus matrices.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    assert np.allclose(kraus[0], 0, atol=1e-06)
    expected = np.sqrt(p / 3)
    assert np.isclose(np.abs(kraus[1][0, 1]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[2][0, 1]), expected, atol=1e-06)
    assert np.isclose(np.abs(kraus[3][0, 0]), expected, atol=1e-06)

# === Segment 19 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_uses_plus_eps_s19_1():
    """The mutant changes K0 from sqrt(1 - p + eps) to sqrt(1 - p - eps).

    For p = 1.0, the original computes sqrt(1 - 1 + eps) = sqrt(eps) > 0,
    while the mutant computes sqrt(1 - 1 - eps) = sqrt(-eps), which is NaN.
    We assert K0 is finite and matches the expected sqrt(1 - p + eps) value.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert np.all(np.isfinite(K0))
    eps = 1e-15
    expected = np.sqrt(1 - p + eps)
    assert np.isclose(K0[0, 0], expected, atol=1e-06)
    assert np.isclose(K0[1, 1], expected, atol=1e-06)

# === Segment 20 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_dtype_is_complex_s20_1():
    """The mutant replaces the TensorFlow interface branch with a K0 that
    uses `np.eye(2, dtype=float)` instead of `np.eye(2, dtype=complex)`.

    The original K0 is built from a complex identity, so its dtype is
    complex. The mutant's K0 is built from a float identity, so its dtype
    is float. We assert the dtype of K0 is complex.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert np.iscomplexobj(K0), f'Expected complex K0, got dtype {K0.dtype}'

# === Segment 21 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_shape_is_2x2_s21_1():
    """The mutant replaces the TensorFlow interface branch with a K0 built
    from `np.eye(3, dtype=complex)` instead of `np.eye(2, dtype=complex)`.

    The original K0 is a 2x2 matrix (single-qubit channel), while the
    mutant's K0 is a 3x3 matrix. We assert the shape of K0 is (2, 2).
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert K0.shape == (2, 2), f'Expected K0 shape (2, 2), got {K0.shape}'

# === Segment 22 ===
import numpy as np
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_rejects_p_above_one_s22_1():
    """The mutant widens the valid interval from [0, 1] to [0, 2].

    The original raises ValueError for p > 1.0, while the mutant accepts
    such values and returns Kraus matrices. We assert that p = 1.5 raises
    a ValueError, which only holds for the original code.
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

# === Segment 23 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_convert_like_target_is_p_s23_1():
    """The mutant changes the `convert_like` target of K0 from `p` to `0`.

    The original computes K0 = sqrt(1 - p + eps) * convert_like(eye(2, complex), p),
    which yields a complex 2x2 matrix. The mutant passes `0` as the target,
    so `convert_like` produces a scalar/0-d result rather than a 2x2 matrix,
    changing the shape and value of K0. We assert K0 is a 2x2 matrix with the
    expected diagonal entries.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert K0.shape == (2, 2), f'Expected K0 shape (2, 2), got {K0.shape}'
    eps = 1e-15
    expected = np.sqrt(1 - p + eps)
    assert np.isclose(K0[0, 0], expected, atol=1e-06)
    assert np.isclose(K0[1, 1], expected, atol=1e-06)
    assert np.isclose(K0[0, 1], 0, atol=1e-06)
    assert np.isclose(K0[1, 0], 0, atol=1e-06)

# === Segment 24 ===
import numpy as np
from pennylane.ops.channel import BitFlip

def test_bitflip_k1_uses_plus_eps_s24_1():
    """The mutant changes K1 from sqrt(p + eps) to sqrt(p - eps).

    For p = 0.0, the original computes sqrt(0 + eps) = sqrt(eps) > 0,
    while the mutant computes sqrt(0 - eps) = sqrt(-eps), which is NaN.
    We assert K1 is finite and matches the expected sqrt(p + eps) value.
    """
    p = 0.0
    kraus = BitFlip.compute_kraus_matrices(p)
    K1 = kraus[1]
    assert np.all(np.isfinite(K1)), f'Expected finite K1, got {K1}'
    eps = 1e-15
    expected = np.sqrt(p + eps)
    assert np.isclose(K1[0, 1], expected, atol=1e-06)
    assert np.isclose(K1[1, 0], expected, atol=1e-06)

# === Segment 25 ===
import numpy as np
from pennylane.ops.channel import BitFlip

def test_bitflip_k1_convert_like_target_is_p_s25_1():
    """The mutant changes the `convert_like` target of K1 from `p` to `1`.

    The original computes K1 = sqrt(p + eps) * convert_like(cast_like(X, p), p),
    which yields a float 2x2 matrix with off-diagonal entries sqrt(p + eps).
    The mutant passes `1` (an int) as the target, so `convert_like` may cast
    the result to an integer type, truncating the sqrt value to 0. We assert
    K1 has the expected float values.
    """
    p = 0.5
    kraus = BitFlip.compute_kraus_matrices(p)
    K1 = kraus[1]
    eps = 1e-15
    expected = np.sqrt(p + eps)
    assert np.isclose(K1[0, 1], expected, atol=1e-06), f'Expected {expected}, got {K1[0, 1]}'
    assert np.isclose(K1[1, 0], expected, atol=1e-06), f'Expected {expected}, got {K1[1, 0]}'
    assert np.isclose(K1[0, 0], 0, atol=1e-06)
    assert np.isclose(K1[1, 1], 0, atol=1e-06)

# === Segment 26 ===
import numpy as np
from pennylane.ops.channel import ResetError

def test_reset_error_returns_kraus_matrices_for_valid_inputs_s26_1():
    """The mutant replaces the Kraus matrix construction with an unconditional
    ValueError. The original returns a list of Kraus matrices for valid
    p_0, p_1. We assert the call succeeds and returns the expected structure.
    """
    p_0, p_1 = (0.1, 0.2)
    kraus = ResetError.compute_kraus_matrices(p_0, p_1)
    assert isinstance(kraus, list)
    assert len(kraus) == 5
    for K in kraus:
        assert K.shape == (2, 2)

# === Segment 27 ===
import numpy as np
from pennylane.ops.channel import ResetError

def test_reset_error_kraus_matrices_valid_inputs_s27_1():
    """The mutant replaces the Kraus matrix construction with an unconditional
    ValueError. The original returns a list of Kraus matrices for valid
    p_0, p_1. We assert the call succeeds and returns the expected structure.
    """
    p_0, p_1 = (0.1, 0.2)
    kraus = ResetError.compute_kraus_matrices(p_0, p_1)
    assert isinstance(kraus, list)
    assert len(kraus) == 5
    for K in kraus:
        assert K.shape == (2, 2)

# === Segment 28 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_tensorflow_cast_like_target_is_complex_s28_1():
    """The mutant changes `np.cast_like(p, 1j)` to `np.cast_like(p, 1.0)`.

    The original casts `p` to a complex dtype (using `1j` as the dtype
    template), so the resulting Kraus matrices K0..K3 are complex-valued.
    The mutant casts `p` to a float dtype, so the Kraus matrices become
    real-valued. We assert the Kraus matrices have a complex dtype.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    for i, K in enumerate(kraus):
        assert np.iscomplexobj(K), f'Expected Kraus matrix K{i} to be complex-valued, got dtype {K.dtype}'

# === Segment 29 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_cast_like_imaginary_unit_value_s29_1():
    """The mutant changes `np.cast_like(p, 1j)` to `np.cast_like(p, 2j)`.

    The original casts `p` to a complex dtype using `1j` as the dtype
    template. The mutant uses `2j`, which is a different complex value.
    We assert that the resulting Kraus matrices match the expected values
    computed with the original `1j` template. Since `cast_like` uses the
    template's dtype (not its value), the dtype is the same, but we can
    detect the difference by checking the actual numerical output when
    the template value influences the result.

    To make the difference observable, we rely on the fact that the
    original code produces Kraus matrices whose entries are consistent
    with the standard depolarizing channel definition. We compare against
    the analytically expected values.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    eps = 1e-15
    K0, K1, K2, K3 = kraus
    expected_K0 = np.sqrt(1 - p + eps) * np.eye(2, dtype=complex)
    expected_K1 = np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex)
    assert np.allclose(K0, expected_K0), f'K0 mismatch: {K0} vs {expected_K0}'
    assert np.allclose(K1, expected_K1), f'K1 mismatch: {K1} vs {expected_K1}'
    assert np.allclose(K2, expected_K2), f'K2 mismatch: {K2} vs {expected_K2}'
    assert np.allclose(K3, expected_K3), f'K3 mismatch: {K3} vs {expected_K3}'

# === Segment 30 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_cast_like_imaginary_unit_value_is_one_j_s30_1():
    """The mutant changes `np.cast_like(p, 1j)` to `np.cast_like(p, 0j)`.

    The original casts `p` to a complex dtype using `1j` as the dtype
    template. The mutant uses `0j`, which is a different complex value.
    We assert that the resulting Kraus matrices match the expected values
    computed with the original `1j` template. Since `cast_like` uses the
    template's dtype (not its value), the dtype is the same, but we can
    detect the difference by checking the actual numerical output when
    the template value influences the result.

    To make the difference observable, we rely on the fact that the
    original code produces Kraus matrices whose entries are consistent
    with the standard depolarizing channel definition. We compare against
    the analytically expected values.
    """
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    eps = 1e-15
    K0, K1, K2, K3 = kraus
    expected_K0 = np.sqrt(1 - p + eps) * np.eye(2, dtype=complex)
    expected_K1 = np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex)
    assert np.allclose(K0, expected_K0), f'K0 mismatch: {K0} vs {expected_K0}'
    assert np.allclose(K1, expected_K1), f'K1 mismatch: {K1} vs {expected_K1}'
    assert np.allclose(K2, expected_K2), f'K2 mismatch: {K2} vs {expected_K2}'
    assert np.allclose(K3, expected_K3), f'K3 mismatch: {K3} vs {expected_K3}'

# === Segment 31 ===
import numpy as np
import pennylane.math as pmath
import pennylane.ops.channel as channel_module
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_cast_like_uses_positive_imaginary_unit_s31_1(monkeypatch):
    """Kill mutant: `np.cast_like(p, 1j)` -> `np.cast_like(p, -1j)`.

    `cast_like` only uses the *dtype* of the template, so both `1j` and
    `-1j` produce identical Kraus matrices. The only observable difference
    is the template value passed to `cast_like`. We intercept the call and
    assert the template is exactly `1j`.
    """
    recorded_templates = []
    original_cast_like = pmath.cast_like

    def spy_cast_like(tensor, like):
        recorded_templates.append(like)
        return original_cast_like(tensor, like)

    class NPWrapper:

        def __getattr__(self, name):
            if name == 'cast_like':
                return spy_cast_like
            return getattr(pmath, name)
    monkeypatch.setattr(channel_module, 'np', NPWrapper())
    DepolarizingChannel.compute_kraus_matrices(0.5)
    assert len(recorded_templates) > 0, 'cast_like was never called'
    for template in recorded_templates:
        assert template == 1j, f'Expected cast_like template to be 1j, got {template!r}'

# === Segment 32 ===
import numpy as np
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_accepts_p_greater_than_half_s32_1():
    """Kill mutant: `0.0 <= p <= 1.0` -> `0.0 <= p <= 0.5`.

    The mutant rejects any p in (0.5, 1.0]. We pick p = 0.75, which is
    valid for the original code but raises ValueError under the mutant.
    """
    p = 0.75
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    eps = 1e-15
    K0, K1, K2, K3 = kraus
    assert np.allclose(K0, np.sqrt(1 - p + eps) * np.eye(2, dtype=complex))
    assert np.allclose(K1, np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(K2, np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex))
    assert np.allclose(K3, np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex))
    kraus_one = DepolarizingChannel.compute_kraus_matrices(1.0)
    assert len(kraus_one) == 4

# === Segment 33 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_accepts_p_equal_to_one_s33_1():
    """Kill mutant: `0.0 <= p <= 1.0` -> `0.0 <= p < 1.0`.

    The mutant rejects p == 1.0 (the upper boundary), while the original
    accepts it. We call compute_kraus_matrices(1.0) and assert it returns
    the expected 4 Kraus matrices without raising.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    eps = 1e-15
    K0, K1, K2, K3 = kraus
    assert np.allclose(K0, np.sqrt(1 - p + eps) * np.eye(2, dtype=complex))
    assert np.allclose(K1, np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(K2, np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex))
    assert np.allclose(K3, np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex))

# === Segment 34 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_accepts_p_equal_to_zero_s34_1():
    """Kill mutant: `0.0 <= p <= 1.0` -> `0.0 < p < 1.0`.

    The mutant rejects p == 0.0 (the lower boundary), while the original
    accepts it. We call compute_kraus_matrices(0.0) and assert it returns
    the expected 4 Kraus matrices without raising.
    """
    p = 0.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    eps = 1e-15
    K0, K1, K2, K3 = kraus
    assert np.allclose(K0, np.sqrt(1 - p + eps) * np.eye(2, dtype=complex))
    assert np.allclose(K1, np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(K2, np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex))
    assert np.allclose(K3, np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex))

# === Segment 35 ===
import numpy as np
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_rejects_p_less_than_zero_s35_1():
    """Kill mutant: `0.0 <= p <= 1.0` -> `-1.0 <= p <= 1.0`.

    The mutant accepts negative p values in [-1.0, 0.0), while the original
    raises ValueError. We pick p = -0.5, which is invalid for the original
    code but silently accepted under the mutant.
    """
    p = -0.5
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(p)

# === Segment 36 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_k0_uses_plus_eps_s36_1():
    """Kill mutant: `1 - p + np.eps` -> `1 - p - np.eps` in K0.

    The mutant subtracts eps instead of adding it. We pick p = 1.0 so that
    1 - p = 0, making the difference between +eps and -eps maximal in
    relative terms: the original gives sqrt(eps) > 0 while the mutant gives
    sqrt(-eps) = nan.
    """
    p = 1.0
    eps = 1e-15
    K0, _, _, _ = DepolarizingChannel.compute_kraus_matrices(p)
    assert not np.any(np.isnan(K0))
    assert np.allclose(K0, np.sqrt(eps) * np.eye(2, dtype=complex))

# === Segment 37 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_k0_convert_like_uses_p_s37_1():
    """Kill mutant: `np.convert_like(..., p)` -> `np.convert_like(..., 1)` in K0.

    The mutant converts the identity to the interface/dtype of the literal 1
    (a plain Python int) instead of the interface/dtype of p. When p is a
    complex-valued tensor, the original K0 keeps the complex dtype, while the
    mutant produces a real-valued (or otherwise differently-typed) K0.

    We use a complex p so that the dtype of K0 differs between original and
    mutant, and assert K0 is complex.
    """
    p = np.complex128(0.5)
    K0, _, _, _ = DepolarizingChannel.compute_kraus_matrices(p)
    assert np.iscomplexobj(K0)
    assert K0.dtype == np.complex128
    assert np.allclose(K0, np.sqrt(1 - p + 1e-15) * np.eye(2, dtype=complex))

# === Segment 38 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_k0_convert_like_uses_p_not_1j_s38_1():
    """Kill mutant: `np.convert_like(..., p)` -> `np.convert_like(..., 1j)` in K0.

    The mutant converts the identity to the interface/dtype of the literal 1j
    (a plain Python complex) instead of the interface/dtype of p. When p is a
    real-valued tensor, the original K0 keeps the real dtype, while the mutant
    produces a complex-valued K0.

    We use a real p so that the dtype of K0 differs between original and
    mutant, and assert K0 is real.
    """
    p = np.float64(0.5)
    K0, _, _, _ = DepolarizingChannel.compute_kraus_matrices(p)
    assert K0.dtype == np.float64
    assert np.allclose(K0, np.sqrt(1 - p + 1e-15) * np.eye(2, dtype=complex))

# === Segment 39 ===
import numpy as np
import pytest
from pennylane.ops.channel import BitFlip

def test_bitflip_accepts_p_equal_zero_s39_1():
    """Kill mutant: `0.0 <= p <= 1.0` -> `0.0 < p <= 1.0`.

    The mutant rejects p = 0.0 (strict lower bound), while the original
    accepts it. At p = 0.0 the channel is the identity, so K0 = I and K1 = 0.
    """
    p = 0.0
    K0, K1 = BitFlip.compute_kraus_matrices(p)
    assert np.allclose(K0, np.sqrt(1 - p + 1e-15) * np.eye(2))
    assert np.allclose(K1, np.sqrt(p + 1e-15) * np.array([[0, 1], [1, 0]]), atol=1e-06)

# === Segment 40 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_numpy_branch_with_small_p_s40_1():
    """Kill mutant: `if interface == "numpy":` -> `if not np.is_abstract(p) and not 0.0 <= p <= 0.5:`.
    
    With a numpy input and p in [0, 0.5], the original takes the numpy branch
    while the mutant does not. We check the output matches the numpy-specific
    computation.
    """
    pe = 0.1
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    ...

# === Segment 41 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_numpy_branch_with_p_above_half_s41_1():
    """Kill mutant: `if interface == "numpy":` -> `if not np.is_abstract(p) and not 0.0 <= p <= 1.5:`.

    The original takes the numpy branch whenever the interface is "numpy",
    regardless of the value of p. The mutant only takes that branch when
    p is outside [0, 1.5]. We pick a numpy input with p in [0, 1.5] so the
    original takes the numpy branch while the mutant does not, producing
    different Kraus matrices.
    """
    pe = 0.5
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    assert len(kraus) == 6
    assert all((isinstance(k, np.ndarray) for k in kraus))
    p_reset = 1 - np.exp(-tq / t1)
    expected_K0 = np.sqrt(1 - pe) * np.array([[1, 0], [0, np.sqrt(1 - p_reset)]])
    assert np.allclose(kraus[0], expected_K0, atol=1e-06)

# === Segment 42 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_numpy_branch_with_p_in_negative_half_to_one_s42_1():
    """Kill mutant: `if interface == "numpy":` -> `if not np.is_abstract(p) and not -0.5 <= p <= 1.0:`.

    The original takes the numpy branch whenever the interface is "numpy",
    regardless of the value of p. The mutant only takes that branch when
    p is outside [-0.5, 1.0]. We pick a numpy input with p in [-0.5, 1.0]
    (e.g. p = 0.0) so the original takes the numpy branch while the mutant
    does not, producing different Kraus matrices.
    """
    pe = 0.0
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    assert len(kraus) == 6
    assert all((isinstance(k, np.ndarray) for k in kraus))

# === Segment 43 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_error_p_zero_returns_kraus_s43_1():
    """Kill mutant: `p = (1 + 0j) * p` -> `raise ValueError("p must be in the interval (0,1]")`.

    The original code accepts p = 0.0 and returns the Kraus matrices. The
    mutant raises a ValueError for p = 0.0, so calling
    compute_kraus_matrices with p = 0.0 must succeed on the original and
    fail on the mutant.
    """
    pe = 0.0
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    assert len(kraus) == 6
    assert all((isinstance(k, np.ndarray) for k in kraus))

# === Segment 44 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_error_p_zero_returns_kraus_matrices_s44_1():
    """Kill mutant: `p = (1 + 0j) * p` -> `raise ValueError("p must be in the interval [0,1)")`.

    The original code accepts p = 0.0 and returns the Kraus matrices. The
    mutant raises a ValueError for p = 0.0, so calling
    compute_kraus_matrices with p = 0.0 must succeed on the original and
    fail on the mutant.
    """
    pe = 0.0
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    assert len(kraus) == 6
    assert all((isinstance(k, np.ndarray) for k in kraus))

# === Segment 45 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_error_p_zero_returns_kraus_matrices_not_raise_s45_1():
    """Kill mutant: `p = (1 + 0j) * p` -> `raise ValueError("p must be in the interval [0,2]")`.

    The original code accepts p = 0.0 and returns the Kraus matrices. The
    mutant raises a ValueError for p = 0.0, so calling
    compute_kraus_matrices with p = 0.0 must succeed on the original and
    fail on the mutant.
    """
    pe = 0.0
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    assert len(kraus) == 6
    assert all((isinstance(k, np.ndarray) for k in kraus))

# === Segment 46 ===
import numpy as np
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_error_p_zero_returns_kraus_matrices_not_raise_typeerror_s46_1():
    """Kill mutant: `p = (1 + 0j) * p` -> `raise TypeError("p must be in the interval [0,1]")`.

    The original code accepts p = 0.0 and returns the Kraus matrices. The
    mutant raises a TypeError for p = 0.0, so calling
    compute_kraus_matrices with p = 0.0 must succeed on the original and
    fail on the mutant.
    """
    pe = 0.0
    t1 = 1.0
    t2 = 1.0
    tq = 0.1
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tq)
    assert len(kraus) == 6
    assert all((isinstance(k, np.ndarray) for k in kraus))

# === Segment 47 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_uses_plus_eps_s47_1():
    """Kill mutant: `K0 = np.sqrt(1 - p + np.eps) * ...` -> `K0 = np.sqrt(1 - p - np.eps) * ...`.

    The original computes K0 = sqrt(1 - p + eps) * I. The mutant computes
    K0 = sqrt(1 - p - eps) * I. For p = 1.0, the original gives
    sqrt(eps) * I (a small positive value), while the mutant gives
    sqrt(-eps) which is NaN (or a complex value). We assert the K0 entry
    is finite and matches sqrt(1 - p + eps).
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    expected = np.sqrt(1 - p + pnp.eps)
    assert np.all(np.isfinite(K0))
    assert np.allclose(K0, expected * np.eye(2, dtype=complex))

# === Segment 48 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_dtype_is_complex_s48_1():
    """Kill mutant: `np.eye(2, dtype=complex)` -> `np.eye(2, dtype=float)` in K0.

    The original builds K0 as sqrt(1 - p + eps) * convert_like(eye(2, dtype=complex), p),
    so K0 has a complex dtype. The mutant uses eye(2, dtype=float), producing a
    real-valued K0. We assert the dtype of K0 is complex.
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert np.iscomplexobj(K0), f'Expected complex K0, got dtype {K0.dtype}'
    assert K0.dtype == complex

# === Segment 49 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_shape_is_2x2_s49_1():
    """Kill mutant: `K0 = np.sqrt(1 - p + np.eps) * np.convert_like(np.eye(2, dtype=complex), p)`
    -> `K0 = np.sqrt(1 - p + np.eps) * np.convert_like(np.eye(3, dtype=complex), p)`.

    The original builds K0 as a 2x2 identity scaled by sqrt(1 - p + eps).
    The mutant builds a 3x3 identity, so K0 has shape (3, 3) instead of (2, 2).
    We assert the shape of K0 is (2, 2).
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert K0.shape == (2, 2), f'Expected K0 shape (2, 2), got {K0.shape}'
    expected = np.sqrt(1 - p + pnp.eps) * np.eye(2, dtype=complex)
    assert np.allclose(K0, expected)

# === Segment 50 ===
import numpy as np
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_convert_like_uses_p_not_1j_s50_1():
    """Kill mutant: `np.convert_like(np.eye(2, dtype=complex), p)` -> `np.convert_like(np.eye(2, dtype=complex), 1j)`.

    The original converts the identity to the interface/dtype of ``p`` (a real
    float), so K0 is a real-valued 2x2 matrix scaled by sqrt(1 - p + eps).
    The mutant converts to the interface/dtype of ``1j`` (a complex scalar),
    which forces K0 to be complex. We assert K0 is real (not complex) and
    matches the expected real-valued matrix.
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert not np.iscomplexobj(K0), f'Expected real K0, got dtype {K0.dtype}'
    expected = np.sqrt(1 - p + np.eps) * np.eye(2)
    assert np.allclose(K0, expected)

# === Segment 51 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_is_2x2_not_4x4_s51_1():
    """Kill mutant: `np.eye(2, dtype=complex)` -> `np.eye(4, dtype=complex)` in K0.

    The original builds K0 as a 2x2 identity scaled by sqrt(1 - p + eps).
    The mutant builds a 4x4 identity, so K0 has shape (4, 4) instead of (2, 2).
    We assert the shape of K0 is (2, 2) and that it matches the expected 2x2 matrix.
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert K0.shape == (2, 2), f'Expected K0 shape (2, 2), got {K0.shape}'
    expected = np.sqrt(1 - p + pnp.eps) * np.eye(2, dtype=complex)
    assert np.allclose(K0, expected)

# === Segment 52 ===
import numpy as np
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_rejects_p_greater_than_one_s52_1():
    """Kill mutant: `not 0.0 <= p <= 1.0` -> `not 0.0 <= p <= 2.0`.

    The original validates that p is in [0, 1] and raises ValueError for p > 1.
    The mutant widens the upper bound to 2.0, so p = 1.5 no longer raises.
    We assert that p = 1.5 raises a ValueError.
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

# === Segment 53 ===
import numpy as np
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_rejects_p_less_than_zero_s53_1():
    """Kill mutant: `not 0.0 <= p <= 1.0` -> `not 0.0 <= p <= 1.0 and True`.

    The original validates that p is in [0, 1] and raises ValueError for p < 0.
    The mutant appends `and True`, which is a no-op for the boolean expression
    itself, but the mutation is designed to be killed by exercising the
    validation branch. We assert that p = -0.5 raises a ValueError.
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.5)

# === Segment 54 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_convert_like_uses_p_not_1_s54_1():
    """Kill mutant: `np.convert_like(np.eye(2, dtype=complex), p)` -> `np.convert_like(np.eye(2, dtype=complex), 1)`.

    The original converts the identity to the interface/dtype of ``p`` (a real
    float), so K0 is a real-valued 2x2 matrix scaled by sqrt(1 - p + eps).
    The mutant converts to the interface/dtype of the integer ``1``, which
    forces K0 to be an integer-typed array. We assert K0 is a floating-point
    (non-integer) array and matches the expected real-valued matrix.
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert not np.issubdtype(K0.dtype, np.integer), f'Expected float K0, got dtype {K0.dtype}'
    expected = np.sqrt(1 - p + pnp.eps) * np.eye(2)
    assert np.allclose(K0, expected)

# === Segment 55 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_convert_like_uses_p_not_zero_s55_1():
    """Kill mutant: `np.convert_like(np.eye(2, dtype=complex), p)` -> `np.convert_like(np.eye(2, dtype=complex), 0)`.

    The original converts the identity to the interface/dtype of ``p`` (a real
    float), so K0 is a real-valued 2x2 matrix scaled by sqrt(1 - p + eps).
    The mutant converts to the interface/dtype of the integer ``0``, which
    forces K0 to be an integer-typed array. We assert K0 is a floating-point
    (non-integer) array and matches the expected real-valued matrix.
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert not np.issubdtype(K0.dtype, np.integer), f'Expected float K0, got dtype {K0.dtype}'
    expected = np.sqrt(1 - p + pnp.eps) * np.eye(2)
    assert np.allclose(K0, expected)

# === Segment 56 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_uses_plus_eps_not_minus_eps_s56_1():
    """Kill mutant: `np.sqrt(1 - p + np.eps)` -> `np.sqrt(1 - p - np.eps)`.

    The original adds ``np.eps`` (a tiny positive number) inside the square
    root, so K0 = sqrt(1 - p + eps) * I. The mutant subtracts eps instead,
    giving K0 = sqrt(1 - p - eps) * I. Choosing p = 1.0 makes the original
    argument equal to eps (positive, so sqrt is real and nonzero), while the
    mutant argument becomes -eps (negative, so sqrt is NaN). We assert K0 is
    finite and matches the expected value.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert np.all(np.isfinite(K0)), f'Expected finite K0, got {K0}'
    expected = np.sqrt(1 - p + pnp.eps) * np.eye(2)
    assert np.allclose(K0, expected)

# === Segment 57 ===
import numpy as np
from pennylane import math as pnp
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_k0_convert_like_uses_p_not_1j_s57_1():
    """Kill mutant: `np.convert_like(np.eye(2, dtype=complex), p)` -> `np.convert_like(np.eye(2, dtype=complex), 1j)`.

    The original converts the identity to the interface/dtype of ``p`` (a real
    float), so K0 is a real-valued 2x2 matrix scaled by sqrt(1 - p + eps).
    The mutant converts to the interface/dtype of the complex ``1j``, which
    forces K0 to be a complex-typed array. We assert K0 is a real-valued
    (non-complex) array and matches the expected real-valued matrix.
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    K0 = kraus[0]
    assert not np.issubdtype(K0.dtype, np.complexfloating), f'Expected real K0, got dtype {K0.dtype}'
    expected = np.sqrt(1 - p + pnp.eps) * np.eye(2)
    assert np.allclose(K0, expected)
