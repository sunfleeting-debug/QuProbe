# === Segment 0 ===
import numpy as np
import pytest
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_error_small_t2_s0_1():
    """Test the small-t2 branch (t2 <= t1) of compute_kraus_matrices."""
    pe, t1, t2, tg = (0.1, 1.2, 1.0, 0.1)
    K = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(K) == 6
    for k in K:
        assert k.shape == (2, 2)
    total = sum((k.conj().T @ k for k in K))
    assert np.allclose(total, np.eye(2), atol=1e-06)

def test_thermal_relaxation_error_large_t2_s0_2():
    """Test the large-t2 branch (t2 > t1) of compute_kraus_matrices."""
    pe, t1, t2, tg = (0.1, 1.0, 1.3, 0.1)
    K = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(K) == 6
    for k in K:
        assert k.shape == (2, 2)
    assert np.allclose(K[4], np.zeros((2, 2)))
    assert np.allclose(K[5], np.zeros((2, 2)))
    total = sum((k.conj().T @ k for k in K))
    assert np.allclose(total, np.eye(2), atol=1e-06)

def test_thermal_relaxation_error_invalid_pe_s0_3():
    """Test that pe outside [0, 1] raises a ValueError."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1.'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.2, 1.0, 0.1)
    with pytest.raises(ValueError, match='pe must be between 0 and 1.'):
        ThermalRelaxationError.compute_kraus_matrices(-0.1, 1.2, 1.0, 0.1)

def test_thermal_relaxation_error_invalid_tg_s0_4():
    """Test that a negative gate time raises a ValueError."""
    with pytest.raises(ValueError, match='Invalid gate_time tg'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, -0.1)

def test_thermal_relaxation_error_invalid_t1_s0_5():
    """Test that a non-positive T1 raises a ValueError."""
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time parameter'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.0, 0.1)

def test_thermal_relaxation_error_invalid_t2_s0_6():
    """Test that a non-positive T2 raises a ValueError."""
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter: T_2 <= 0.'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 0.0, 0.1)

def test_thermal_relaxation_error_t2_greater_than_2t1_s0_7():
    """Test that T2 > 2 * T1 raises a ValueError."""
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter: T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

# === Segment 1 ===
import numpy as np
import pytest
from pennylane.ops.channel import QubitChannel

def test_qubit_channel_valid_s1_1():
    """Test that a valid trace-preserving channel is constructed correctly."""
    K_list = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    ch = QubitChannel(K_list, wires=0)
    assert ch.wires == __import__('pennylane').wires.Wires(0)
    assert len(ch.parameters) == 2

def test_qubit_channel_non_square_s1_2():
    """Test that non-square Kraus matrices raise a ValueError (line 757-759)."""
    K_list = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])]
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_different_shapes_s1_3():
    """Test that Kraus matrices with different shapes raise a ValueError (line 763-764)."""
    K_list = [np.eye(2), np.eye(3)]
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_bad_ndim_s1_4():
    """Test that Kraus matrices with wrong ndim raise a ValueError (line 767-769)."""
    K_list = [np.ones((2, 2, 2))]
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices must be'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_not_trace_preserving_s1_5():
    """Test that a non trace-preserving channel raises a ValueError (line 773-777)."""
    K_list = [np.eye(2) * 2.0]
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        QubitChannel(K_list, wires=0)

def test_qubit_channel_abstract_skips_trace_check_s1_6(monkeypatch):
    """Test that abstract Kraus matrices skip the trace-preserving check (line 773 branch)."""
    import pennylane.ops.channel as channel_mod
    K_list = [np.eye(2) * 2.0]
    monkeypatch.setattr(channel_mod.np, 'is_abstract', lambda K: True)
    ch = QubitChannel(K_list, wires=0)
    assert ch is not None

# === Segment 2 ===
import numpy as onp
import pytest
from pennylane.ops.channel import ResetError

def test_reset_error_compute_kraus_matrices_valid_s2_1():
    """Test that valid probabilities produce the expected Kraus matrices."""
    kraus = ResetError.compute_kraus_matrices(0.2, 0.3)
    assert len(kraus) == 5
    expected = [onp.sqrt(1 - 0.2 - 0.3) * onp.eye(2), onp.sqrt(0.2) * onp.array([[1, 0], [0, 0]]), onp.sqrt(0.2) * onp.array([[0, 1], [0, 0]]), onp.sqrt(0.3) * onp.array([[0, 0], [1, 0]]), onp.sqrt(0.3) * onp.array([[0, 0], [0, 1]])]
    for k, e in zip(kraus, expected):
        assert onp.allclose(onp.asarray(k), e)

def test_reset_error_p_0_out_of_range_s2_2():
    """Test that p_0 outside [0, 1] raises a ValueError."""
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.3)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.1, 0.0)

def test_reset_error_p_1_out_of_range_s2_3():
    """Test that p_1 outside [0, 1] raises a ValueError."""
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, -0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.0, 1.1)

def test_reset_error_sum_out_of_range_s2_4():
    """Test that p_0 + p_1 outside [0, 1] raises a ValueError."""
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_reset_error_boundary_values_s2_5():
    """Test boundary values p_0 = 0, p_1 = 0 and p_0 + p_1 = 1."""
    kraus = ResetError.compute_kraus_matrices(0.0, 0.0)
    assert len(kraus) == 5
    assert onp.allclose(onp.asarray(kraus[0]), onp.eye(2))
    kraus = ResetError.compute_kraus_matrices(0.5, 0.5)
    assert len(kraus) == 5
    assert onp.allclose(onp.asarray(kraus[0]), onp.sqrt(onp.finfo(float).eps) * onp.eye(2), atol=1e-06)

# === Segment 3 ===
import warnings
import pytest
import pennylane as qml
from pennylane.ops.channel import PauliError

def test_pauli_error_operators_hyperparameter_and_wires_s3_1():
    """Lines 581-601: valid construction sets wires and operators hyperparameter."""
    op = PauliError(['X', 'Y'], 0.5, wires=[0, 1])
    assert op.hyperparameters['operators'] == ['X', 'Y']
    assert op.wires == qml.wires.Wires([0, 1])
    assert op.parameters == [0.5]

def test_pauli_error_invalid_operators_s3_2():
    """Line 586: illegal operators raise ValueError."""
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError(['X', 'A'], 0.5, wires=[0, 1])

def test_pauli_error_invalid_probability_s3_3():
    """Line 590: out-of-range probability raises ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval \\[0,1\\]'):
        PauliError(['X', 'Y'], 1.5, wires=[0, 1])

def test_pauli_error_mismatched_wires_s3_4():
    """Line 594: number of operators must match number of wires."""
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        PauliError(['X', 'Y'], 0.5, wires=[0])

def test_pauli_error_large_wire_warning_s3_5():
    """Lines 600-601: more than 20 wires triggers a warning."""
    with pytest.warns(UserWarning, match='Kronecker matrices will have dimensions'):
        op = PauliError(['I'] * 21, 0.5, wires=list(range(21)))
    assert len(op.wires) == 21
    assert op.hyperparameters['operators'] == ['I'] * 21

# === Segment 4 ===
import numpy as onp
import pytest
from pennylane.ops.channel import PauliError

def test_pauli_error_numpy_no_y_s4_1():
    """Covers line 641, 644, 646, 647(False), 653, 661-665 for numpy without 'Y'."""
    p = 0.3
    operators = 'X'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(k0, onp.sqrt(1 - p) * onp.eye(2))
    assert onp.allclose(k1, onp.sqrt(p) * onp.array([[0, 1], [1, 0]]))
    assert not onp.iscomplexobj(k0)
    assert not onp.iscomplexobj(k1)

def test_pauli_error_numpy_with_y_s4_2():
    """Covers line 647(True), 648(True), 649 for numpy with 'Y'."""
    p = 0.4
    operators = 'Y'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(k0, onp.sqrt(1 - p) * onp.eye(2))
    assert onp.allclose(k1, onp.sqrt(p) * onp.array([[0, -1j], [1j, 0]]))
    assert onp.iscomplexobj(k1)

def test_pauli_error_numpy_multi_operator_loop_s4_3():
    """Covers lines 662-663 loop over multiple operators (reversed)."""
    p = 0.25
    operators = 'XY'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(k0, onp.sqrt(1 - p) * onp.eye(4))
    X = onp.array([[0, 1], [1, 0]])
    Y = onp.array([[0, -1j], [1j, 0]])
    expected = onp.sqrt(p) * onp.kron(X, Y)
    assert onp.allclose(k1, expected)

def test_pauli_error_numpy_three_operators_s4_4():
    """Covers loop with three operators and 'I'/'Z' entries."""
    p = 0.1
    operators = 'IZX'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(k0, onp.sqrt(1 - p) * onp.eye(8))
    I = onp.eye(2)
    Z = onp.array([[1, 0], [0, -1]])
    X = onp.array([[0, 1], [1, 0]])
    expected = onp.sqrt(p) * onp.kron(I, onp.kron(Z, X))
    assert onp.allclose(k1, expected)

def test_pauli_error_torch_with_y_s4_5():
    """Covers line 647(True), 648(False), 651 for non-numpy interface with 'Y'."""
    torch = pytest.importorskip('torch')
    p = torch.tensor(0.5)
    operators = 'Y'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(onp.array(k0), onp.sqrt(0.5) * onp.eye(2))
    assert onp.allclose(onp.array(k1), onp.sqrt(0.5) * onp.array([[0, -1j], [1j, 0]]))
    assert onp.iscomplexobj(onp.array(k1))

def test_pauli_error_torch_no_y_s4_6():
    """Covers line 647(False) for non-numpy interface without 'Y'."""
    torch = pytest.importorskip('torch')
    p = torch.tensor(0.5)
    operators = 'X'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(onp.array(k0), onp.sqrt(0.5) * onp.eye(2))
    assert onp.allclose(onp.array(k1), onp.sqrt(0.5) * onp.array([[0, 1], [1, 0]]))

# === Segment 5 ===
import numpy as onp
import pytest
from pennylane.ops.channel import PauliError
from pennylane import math as pnp

def test_pauli_error_torch_with_y_requires_grad_s5_1():
    """Covers line 647(True), 648(False), 651 for non-numpy interface with 'Y'."""
    torch = pytest.importorskip('torch')
    p = torch.tensor(0.5, requires_grad=True)
    assert pnp.get_interface(p) == 'torch'
    operators = 'Y'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(onp.array(k0), onp.sqrt(0.5) * onp.eye(2))
    assert onp.allclose(onp.array(k1), onp.sqrt(0.5) * onp.array([[0, -1j], [1j, 0]]))
    assert onp.iscomplexobj(onp.array(k1))

def test_pauli_error_autograd_with_y_s5_2():
    """Covers line 647(True), 648(False), 651 using the autograd interface with 'Y'."""
    from pennylane import numpy as pnp_np
    p = pnp_np.tensor(0.5, requires_grad=True)
    assert pnp.get_interface(p) == 'autograd'
    operators = 'Y'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(onp.array(k0), onp.sqrt(0.5) * onp.eye(2))
    assert onp.allclose(onp.array(k1), onp.sqrt(0.5) * onp.array([[0, -1j], [1j, 0]]))
    assert onp.iscomplexobj(onp.array(k1))

def test_pauli_error_torch_no_y_s5_3():
    """Covers line 647(False) for non-numpy interface without 'Y' (branch 647->653)."""
    torch = pytest.importorskip('torch')
    p = torch.tensor(0.5, requires_grad=True)
    assert pnp.get_interface(p) == 'torch'
    operators = 'X'
    k0, k1 = PauliError.compute_kraus_matrices(p, operators)
    assert onp.allclose(onp.array(k0), onp.sqrt(0.5) * onp.eye(2))
    assert onp.allclose(onp.array(k1), onp.sqrt(0.5) * onp.array([[0, 1], [1, 0]]))

# === Segment 6 ===
import numpy as np
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_generalized_amplitude_damping_invalid_gamma_s6_1():
    """Test that an invalid gamma raises a ValueError (line 170-171)."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)

def test_generalized_amplitude_damping_invalid_p_s6_2():
    """Test that an invalid p raises a ValueError (line 173-174)."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.1)

def test_generalized_amplitude_damping_kraus_matrices_s6_3():
    """Test the Kraus matrices for valid gamma and p (lines 176-188)."""
    gamma, p = (0.3, 0.6)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    eps = np.finfo(float).eps
    expected_K0 = np.sqrt(1 - p + eps) * np.diag([1, np.sqrt(1 - gamma + eps)])
    expected_K1 = np.sqrt(1 - p + eps) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
    expected_K2 = np.sqrt(p + eps) * np.diag([np.sqrt(1 - gamma + eps), 1])
    expected_K3 = np.sqrt(p + eps) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]])
    assert np.allclose(kraus[0], expected_K0)
    assert np.allclose(kraus[1], expected_K1)
    assert np.allclose(kraus[2], expected_K2)
    assert np.allclose(kraus[3], expected_K3)
    total = sum((k.conj().T @ k for k in kraus))
    assert np.allclose(total, np.eye(2))

def test_generalized_amplitude_damping_boundary_values_s6_4():
    """Test boundary values gamma, p in {0, 1} (lines 176-188)."""
    for gamma in (0.0, 1.0):
        for p in (0.0, 1.0):
            kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
            assert len(kraus) == 4
            total = sum((k.conj().T @ k for k in kraus))
            assert np.allclose(total, np.eye(2))

# === Segment 7 ===
import numpy as onp
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_kraus_matrices_valid_s7_1():
    """Test that compute_kraus_matrices returns the correct Kraus matrices for a valid p."""
    p = 0.5
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    expected_K0 = onp.sqrt(1 - p) * onp.eye(2, dtype=complex)
    expected_K1 = onp.sqrt(p / 3) * onp.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = onp.sqrt(p / 3) * onp.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = onp.sqrt(p / 3) * onp.array([[1, 0], [0, -1]], dtype=complex)
    assert onp.allclose(kraus[0], expected_K0)
    assert onp.allclose(kraus[1], expected_K1)
    assert onp.allclose(kraus[2], expected_K2)
    assert onp.allclose(kraus[3], expected_K3)

def test_depolarizing_channel_kraus_matrices_boundary_s7_2():
    """Test boundary values p=0 and p=1 execute the valid branch."""
    for p in (0.0, 1.0):
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        assert len(kraus) == 4

def test_depolarizing_channel_invalid_p_raises_s7_3():
    """Test that an out-of-range p raises a ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)

# === Segment 8 ===
import numpy as np
import pytest
from pennylane.ops.channel import BitFlip
from pennylane import math as pnp

def test_bitflip_compute_kraus_matrices_valid_s8_1():
    """Test that valid probabilities produce the correct Kraus matrices (lines 416-418)."""
    p = 0.3
    k0, k1 = BitFlip.compute_kraus_matrices(p)
    expected_k0 = np.sqrt(1 - p + pnp.eps) * np.eye(2)
    expected_k1 = np.sqrt(p + pnp.eps) * np.array([[0, 1], [1, 0]])
    assert np.allclose(k0, expected_k0)
    assert np.allclose(k1, expected_k1)

def test_bitflip_compute_kraus_matrices_boundaries_s8_2():
    """Test boundary probabilities p=0 and p=1 execute the valid branch."""
    k0, k1 = BitFlip.compute_kraus_matrices(0.0)
    assert np.allclose(k0, np.sqrt(1.0 + pnp.eps) * np.eye(2))
    assert np.allclose(k1, np.sqrt(0.0 + pnp.eps) * np.array([[0, 1], [1, 0]]))
    k0, k1 = BitFlip.compute_kraus_matrices(1.0)
    assert np.allclose(k0, np.sqrt(0.0 + pnp.eps) * np.eye(2))
    assert np.allclose(k1, np.sqrt(1.0 + pnp.eps) * np.array([[0, 1], [1, 0]]))

def test_bitflip_compute_kraus_matrices_invalid_raises_s8_3():
    """Test that out-of-range probabilities raise ValueError (lines 413-414)."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)

def test_bitflip_compute_kraus_matrices_abstract_s8_4(monkeypatch):
    """Test that abstract parameters skip the range check (branch on line 413)."""
    import pennylane.ops.channel as channel
    monkeypatch.setattr(channel.np, 'is_abstract', lambda x: True)
    k0, k1 = BitFlip.compute_kraus_matrices(2.0)
    assert k0 is not None
    assert k1 is not None

# === Segment 9 ===
import numpy as onp
import pytest
from pennylane.ops.channel import PhaseFlip

def test_phaseflip_compute_kraus_matrices_valid_s9_1():
    """Test that valid probabilities produce the correct Kraus matrices."""
    K0, K1 = PhaseFlip.compute_kraus_matrices(0.5)
    expected_K0 = onp.sqrt(0.5) * onp.eye(2)
    expected_K1 = onp.sqrt(0.5) * onp.diag([1, -1])
    assert onp.allclose(K0, expected_K0)
    assert onp.allclose(K1, expected_K1)

def test_phaseflip_compute_kraus_matrices_boundaries_s9_2():
    """Test the boundary values p=0 and p=1 are accepted."""
    eps = onp.finfo(float).eps
    K0, K1 = PhaseFlip.compute_kraus_matrices(0.0)
    assert onp.allclose(K0, onp.eye(2))
    assert onp.allclose(K1, onp.sqrt(eps) * onp.diag([1, -1]), atol=1e-06)
    K0, K1 = PhaseFlip.compute_kraus_matrices(1.0)
    assert onp.allclose(K0, onp.sqrt(eps) * onp.eye(2), atol=1e-06)
    assert onp.allclose(K1, onp.diag([1, -1]))

def test_phaseflip_compute_kraus_matrices_invalid_raises_s9_3():
    """Test that out-of-range probabilities raise a ValueError (lines 723-724)."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.1)

def test_phaseflip_compute_kraus_matrices_abstract_s9_4(monkeypatch):
    """Test the abstract branch skips the range check (line 723 short-circuit)."""
    from pennylane.ops import channel
    monkeypatch.setattr(channel.np, 'is_abstract', lambda p: True)
    K0, K1 = PhaseFlip.compute_kraus_matrices(2.0)
    assert K0 is not None
    assert K1 is not None

# === Segment 10 ===
import pytest
from pennylane.ops.channel import AmplitudeDamping
from pennylane.wires import Wires

def test_amplitude_damping_init_converts_wires_s10_1():
    """Instantiating AmplitudeDamping executes the __init__ body (lines 66-67),
    converting the given wires into a Wires object and passing it to super().__init__."""
    op = AmplitudeDamping(0.5, wires=0)
    assert isinstance(op.wires, Wires)
    assert op.wires == Wires([0])
    assert op.wires.tolist() == [0]
    assert op.parameters == [0.5]
    assert op.id is None

def test_amplitude_damping_init_single_wire_and_id_s10_2():
    """Instantiating AmplitudeDamping with a single wire and an explicit id
    also exercises the __init__ body and verifies the id is forwarded."""
    op = AmplitudeDamping(0.25, wires=3, id='my_op')
    assert isinstance(op.wires, Wires)
    assert op.wires == Wires([3])
    assert op.parameters == [0.25]
    assert op.id == 'my_op'

def test_amplitude_damping_init_wires_object_passthrough_s10_3():
    """Passing an existing Wires object still goes through the conversion line
    and preserves the wire labels."""
    wires = Wires(['a'])
    op = AmplitudeDamping(0.0, wires=wires)
    assert isinstance(op.wires, Wires)
    assert op.wires == wires
    assert op.parameters == [0.0]

# === Segment 11 ===
import numpy as np
import pytest
from pennylane.ops.channel import GeneralizedAmplitudeDamping

def test_generalized_amplitude_damping_init_executes_super_s11_1():
    """Instantiating GeneralizedAmplitudeDamping executes the super().__init__ call (line 149)."""
    gamma = 0.3
    p = 0.6
    wires = 0
    op = GeneralizedAmplitudeDamping(gamma, p, wires=wires)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert list(op.wires) == [0]
    assert len(op.parameters) == 2
    assert np.allclose(op.parameters[0], gamma)
    assert np.allclose(op.parameters[1], p)
    assert op.id is None

def test_generalized_amplitude_damping_init_with_id_s11_2():
    """Instantiating with an explicit id passes it through super().__init__ (line 149)."""
    op = GeneralizedAmplitudeDamping(0.1, 0.9, wires=2, id='my_channel')
    assert list(op.wires) == [2]
    assert op.id == 'my_channel'
    assert np.allclose(op.parameters[0], 0.1)
    assert np.allclose(op.parameters[1], 0.9)

def test_generalized_amplitude_damping_init_positional_wires_s11_3():
    """Instantiating with wires passed positionally still executes super().__init__ (line 149)."""
    op = GeneralizedAmplitudeDamping(0.5, 0.5, 1)
    assert list(op.wires) == [1]
    assert np.allclose(op.parameters[0], 0.5)
    assert np.allclose(op.parameters[1], 0.5)

# === Segment 12 ===
import numpy as np
import pytest
from pennylane.ops.channel import PhaseDamping

def test_phase_damping_init_executes_super_s12_1():
    """Instantiating PhaseDamping executes the super().__init__ call (line 228)."""
    op = PhaseDamping(0.3, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.parameters == [0.3]
    assert op.wires == op.wires.__class__([0])

def test_phase_damping_init_with_id_s12_2():
    """Instantiating PhaseDamping with an explicit id passes it through to super().__init__."""
    op = PhaseDamping(0.5, wires=1, id='my_id')
    assert op.id == 'my_id'
    assert op.parameters == [0.5]
    assert op.wires == op.wires.__class__([1])

def test_phase_damping_init_grad_recipe_s12_3():
    """The super().__init__ call sets up the grad_recipe based on num_params."""
    op = PhaseDamping(0.7, wires=2)
    assert op.grad_recipe == [None] * op.num_params

def test_phase_damping_kraus_matrices_s12_4():
    """Kraus matrices are computed correctly for a valid gamma."""
    op = PhaseDamping(0.5, wires=0)
    k0, k1 = op.kraus_matrices()
    assert np.allclose(k0, np.diag([1, np.sqrt(0.5)]))
    assert np.allclose(k1, np.diag([0, np.sqrt(0.5)]))

def test_phase_damping_invalid_gamma_raises_s12_5():
    """An out-of-range gamma raises a ValueError."""
    op = PhaseDamping(1.5, wires=0)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        op.kraus_matrices()

# === Segment 13 ===
import numpy as np
import pytest
from pennylane.ops.channel import DepolarizingChannel

def test_depolarizing_channel_init_executes_super_s13_1():
    """Instantiating DepolarizingChannel executes the super().__init__ call (line 315)."""
    p = 0.3
    op = DepolarizingChannel(p, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.wires == pytest.approx([0]) or list(op.wires) == [0]
    assert op.id is None
    assert len(op.parameters) == 1
    assert np.allclose(op.parameters[0], p)

def test_depolarizing_channel_init_with_id_and_wire_list_s13_2():
    """Instantiating with an explicit id and wire list also executes line 315."""
    p = 0.75
    op = DepolarizingChannel(p, wires=[2], id='my_depol')
    assert op.id == 'my_depol'
    assert list(op.wires) == [2]
    assert len(op.parameters) == 1
    assert np.allclose(op.parameters[0], p)

# === Segment 14 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.channel import BitFlip

def test_bitflip_init_executes_super_init_s14_1():
    """Instantiating BitFlip must execute the super().__init__ call (line 395)
    and correctly set up the operator's parameters, wires and id."""
    p = 0.3
    op = BitFlip(p, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.wires == qml.wires.Wires([0])
    assert len(op.parameters) == 1
    assert np.allclose(op.parameters[0], p)
    assert op.id is None

def test_bitflip_init_with_id_and_wire_label_s14_2():
    """Instantiating BitFlip with an explicit id and non-integer wire label
    must also execute the super().__init__ call and preserve those values."""
    p = 0.7
    op = BitFlip(p, wires='a', id='my_bitflip')
    assert op.wires == qml.wires.Wires(['a'])
    assert op.id == 'my_bitflip'
    assert np.allclose(op.parameters[0], p)
    kraus = op.kraus_matrices()
    assert len(kraus) == 2
    assert np.allclose(kraus[0], np.sqrt(1 - p) * np.eye(2))
    assert np.allclose(kraus[1], np.sqrt(p) * np.array([[0, 1], [1, 0]]))

# === Segment 15 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import ResetError

def test_reset_error_init_executes_super_s15_1():
    """Instantiating ResetError executes the super().__init__ call (line 477)."""
    op = ResetError(0.1, 0.2, wires=0)
    assert op.num_params == 2
    assert op.num_wires == 1
    assert op.grad_method == 'F'
    assert list(op.wires) == [0]
    assert op.id is None
    assert len(op.data) == 2
    assert op.data[0] == 0.1
    assert op.data[1] == 0.2

def test_reset_error_init_with_id_s15_2():
    """Instantiating ResetError with an explicit id executes super().__init__ and stores id."""
    with pytest.warns(qml.exceptions.PennyLaneDeprecationWarning):
        op = ResetError(0.3, 0.4, wires=1, id='my_reset_error')
    assert op.id == 'my_reset_error'
    assert list(op.wires) == [1]
    assert op.data[0] == 0.3
    assert op.data[1] == 0.4

def test_reset_error_init_wrong_num_wires_s15_3():
    """Passing the wrong number of wires raises a ValueError."""
    with pytest.raises(ValueError, match='wrong number of wires'):
        ResetError(0.1, 0.2, wires=[0, 1])

def test_reset_error_kraus_matrices_after_init_s15_4():
    """Kraus matrices are consistent after constructing via __init__."""
    op = ResetError(0.2, 0.3, wires=0)
    kraus = op.kraus_matrices()
    assert len(kraus) == 5
    for k in kraus:
        assert k.shape == (2, 2)

# === Segment 16 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import PauliError

def test_pauli_error_resource_params_s16_1():
    """Test that resource_params returns the operators hyperparameter."""
    op = PauliError('X', 0.5, wires=0)
    assert op.resource_params == {'operators': 'X'}

def test_pauli_error_resource_params_multi_wire_s16_2():
    """Test resource_params for a multi-wire PauliError."""
    op = PauliError('XY', 0.3, wires=[0, 1])
    assert op.resource_params == {'operators': 'XY'}

def test_pauli_error_resource_params_after_construction_s16_3():
    """Test resource_params reflects the stored hyperparameter."""
    op = PauliError('IZ', 0.7, wires=[0, 1])
    assert op.hyperparameters['operators'] == 'IZ'
    assert op.resource_params == {'operators': 'IZ'}

# === Segment 17 ===
import numpy as np
import pytest
from pennylane.ops.channel import PhaseFlip

def test_phaseflip_init_executes_super_s17_1():
    """Instantiating PhaseFlip executes the super().__init__ call (line 705)."""
    op = PhaseFlip(0.3, wires=0)
    assert op.num_params == 1
    assert op.num_wires == 1
    assert op.parameters == [0.3]
    assert op.wires == pytest.approx([0]) or list(op.wires) == [0]

def test_phaseflip_init_with_id_s17_2():
    """Instantiating PhaseFlip with an explicit id executes super().__init__ and stores id."""
    op = PhaseFlip(0.5, wires=1, id='my_phaseflip')
    assert op.id == 'my_phaseflip'
    assert op.parameters == [0.5]
    assert list(op.wires) == [1]

def test_phaseflip_init_kraus_matrices_s17_3():
    """A freshly constructed PhaseFlip produces the expected Kraus matrices."""
    p = 0.25
    op = PhaseFlip(p, wires=0)
    kraus = op.kraus_matrices()
    assert len(kraus) == 2
    expected_k0 = np.sqrt(1 - p) * np.eye(2)
    expected_k1 = np.sqrt(p) * np.diag([1, -1])
    assert np.allclose(kraus[0], expected_k0)
    assert np.allclose(kraus[1], expected_k1)

# === Segment 18 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.channel import QubitChannel

def test_qubit_channel_compute_kraus_matrices_returns_list_s18_1():
    """Test that QubitChannel.compute_kraus_matrices returns a list of the
    provided Kraus matrices (executes the return statement)."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    result = QubitChannel.compute_kraus_matrices(K0, K1)
    assert isinstance(result, list)
    assert len(result) == 2
    assert np.allclose(result[0], K0)
    assert np.allclose(result[1], K1)

def test_qubit_channel_compute_kraus_matrices_single_s18_2():
    """Test compute_kraus_matrices with a single Kraus matrix."""
    K0 = np.eye(2, dtype=complex)
    result = QubitChannel.compute_kraus_matrices(K0)
    assert isinstance(result, list)
    assert len(result) == 1
    assert np.allclose(result[0], K0)

def test_qubit_channel_compute_kraus_matrices_empty_s18_3():
    """Test compute_kraus_matrices with no Kraus matrices returns empty list."""
    result = QubitChannel.compute_kraus_matrices()
    assert isinstance(result, list)
    assert result == []

def test_qubit_channel_compute_kraus_matrices_from_phaseflip_s18_4():
    """Test compute_kraus_matrices using Kraus matrices from a PhaseFlip channel."""
    K_list = qp.PhaseFlip(0.5, wires=0).kraus_matrices()
    res = QubitChannel.compute_kraus_matrices(*K_list)
    assert isinstance(res, list)
    assert len(res) == len(K_list)
    assert all((np.allclose(r, k) for r, k in zip(res, K_list)))

# === Segment 19 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.channel import ThermalRelaxationError

def test_thermal_relaxation_error_init_executes_super_s19_1():
    """Constructing ThermalRelaxationError executes the super().__init__ call (line 904)."""
    pe, t1, t2, tg = (0.1, 1.2, 1.3, 0.1)
    op = ThermalRelaxationError(pe, t1, t2, tg, wires=0)
    assert op.num_params == 4
    assert op.num_wires == 1
    assert op.wires == qml.wires.Wires(0)
    assert len(op.parameters) == 4
    assert np.allclose(op.parameters, [pe, t1, t2, tg])
    assert op.id is None
    kraus = op.kraus_matrices()
    assert len(kraus) == 6
    for k in kraus:
        assert k.shape == (2, 2)

def test_thermal_relaxation_error_init_with_id_s19_2():
    """Constructing ThermalRelaxationError with an explicit id executes super().__init__."""
    op = ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=1, id='my_op')
    assert op.id == 'my_op'
    assert op.wires == qml.wires.Wires(1)
    assert np.allclose(op.parameters, [0.1, 1.2, 1.3, 0.1])

def test_thermal_relaxation_error_init_invalid_pe_raises_s19_3():
    """Invalid parameters are validated when kraus matrices are computed."""
    op = ThermalRelaxationError(1.5, 1.2, 1.3, 0.1, wires=0)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        op.kraus_matrices()

# === Segment 20 ===
import pytest
import pennylane as qml
from pennylane.ops.channel import PauliError

def test_pauli_error_unflatten_roundtrip_s20_1():
    """Test that PauliError._unflatten reconstructs the operator from flattened data."""
    op = PauliError('XY', 0.3, wires=[0, 1])
    data, metadata = op._flatten()
    assert metadata[0] == op.wires
    assert dict(metadata[1])['operators'] == 'XY'
    reconstructed = PauliError._unflatten(data, metadata)
    assert isinstance(reconstructed, PauliError)
    assert reconstructed.hyperparameters['operators'] == 'XY'
    assert reconstructed.wires == op.wires
    assert qml.math.allclose(reconstructed.data[0], op.data[0])

def test_pauli_error_unflatten_direct_metadata_s20_2():
    """Test _unflatten with explicitly constructed data and metadata."""
    data = (0.7,)
    metadata = (qml.wires.Wires([0, 1, 2]), (('operators', 'XYZ'),))
    reconstructed = PauliError._unflatten(data, metadata)
    assert isinstance(reconstructed, PauliError)
    assert reconstructed.hyperparameters['operators'] == 'XYZ'
    assert reconstructed.wires == qml.wires.Wires([0, 1, 2])
    assert qml.math.allclose(reconstructed.data[0], 0.7)

def test_pauli_error_unflatten_invalid_operators_s20_3():
    """Test that _unflatten propagates validation errors from the constructor."""
    data = (0.5,)
    metadata = (qml.wires.Wires([0]), (('operators', 'A'),))
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError._unflatten(data, metadata)
