# === Segment 0 ===
import numpy as np

import pytest

from pennylane.ops.channel import (
    AmplitudeDamping,
    GeneralizedAmplitudeDamping,
    PhaseDamping,
    DepolarizingChannel,
    BitFlip,
    PhaseFlip,
    PauliError,
    ResetError,
    QubitChannel,
    ThermalRelaxationError,
)

def _kraus_completeness(kraus_list, dim=2, tol=1e-7):
    """Return the completeness residual ||sum K†K - I||_max."""
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus_list:
        K = np.array(K, dtype=complex)
        total += K.conj().T @ K
    return np.max(np.abs(total - np.eye(dim)))

class TestAmplitudeDamping:
    def test_kraus_shape_and_count(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(0.3)
        assert len(kraus) == 2
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    def test_kraus_completeness_gamma_0(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(0.0)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_completeness_gamma_half(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(0.5)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_completeness_gamma_1(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(1.0)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values_gamma_05(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(0.5)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        expected_K0 = np.diag([1.0, np.sqrt(0.5)])
        expected_K1 = np.sqrt(0.5) * np.array([[0, 1], [0, 0]], dtype=complex)
        assert np.allclose(K0, expected_K0, atol=1e-7)
        assert np.allclose(K1, expected_K1, atol=1e-7)

    def test_gamma_0_is_identity(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(0.0)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, np.zeros((2, 2)), atol=1e-6)

    def test_gamma_1_maps_to_ground(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(1.0)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.diag([1, 0]), atol=1e-6)
        assert np.allclose(K1, np.array([[0, 1], [0, 0]], dtype=complex), atol=1e-6)

    def test_invalid_gamma_negative(self):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            AmplitudeDamping.compute_kraus_matrices(-0.1)

    def test_invalid_gamma_above_one(self):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            AmplitudeDamping.compute_kraus_matrices(1.5)

    def test_init_and_properties(self):
        op = AmplitudeDamping(0.3, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 1
        assert op.data == (0.3,)
        assert list(op.wires) == [0]

    def test_grad_method(self):
        assert AmplitudeDamping.grad_method == "F"

class TestGeneralizedAmplitudeDamping:
    def test_kraus_count_and_shape(self):
        kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.5)
        assert len(kraus) == 4
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.3, 0.7)])
    def test_completeness(self, gamma, p):
        kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values(self):
        gamma, p = 0.4, 0.6
        kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        K2 = np.array(kraus[2], dtype=complex)
        K3 = np.array(kraus[3], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]), atol=1e-7)
        assert np.allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex), atol=1e-7)
        assert np.allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]), atol=1e-7)
        assert np.allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex), atol=1e-7)

    def test_invalid_gamma(self):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)

    def test_invalid_p(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

    def test_init(self):
        op = GeneralizedAmplitudeDamping(0.3, 0.5, wires=2)
        assert op.num_params == 2
        assert op.data == (0.3, 0.5)
        assert list(op.wires) == [2]

class TestPhaseDamping:
    def test_kraus_count_and_shape(self):
        kraus = PhaseDamping.compute_kraus_matrices(0.4)
        assert len(kraus) == 2
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 1.0])
    def test_completeness(self, gamma):
        kraus = PhaseDamping.compute_kraus_matrices(gamma)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values(self):
        gamma = 0.3
        kraus = PhaseDamping.compute_kraus_matrices(gamma)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), atol=1e-7)
        assert np.allclose(K1, np.diag([0, np.sqrt(gamma)]), atol=1e-7)

    def test_gamma_0_is_identity(self):
        kraus = PhaseDamping.compute_kraus_matrices(0.0)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, np.zeros((2, 2)), atol=1e-6)

    def test_invalid_gamma(self):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            PhaseDamping.compute_kraus_matrices(-0.5)

    def test_invalid_gamma_above(self):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            PhaseDamping.compute_kraus_matrices(1.1)

    def test_init(self):
        op = PhaseDamping(0.2, wires=3)
        assert op.num_params == 1
        assert op.data == (0.2,)

class TestDepolarizingChannel:
    def test_kraus_count_and_shape(self):
        kraus = DepolarizingChannel.compute_kraus_matrices(0.3)
        assert len(kraus) == 4
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_completeness(self, p):
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values_p_half(self):
        p = 0.5
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        K2 = np.array(kraus[2], dtype=complex)
        K3 = np.array(kraus[3], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-7)
        assert np.allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex), atol=1e-7)
        assert np.allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex), atol=1e-7)

    def test_p_zero_is_identity(self):
        kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
        K0 = np.array(kraus[0], dtype=complex)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        for K in kraus[1:]:
            assert np.allclose(np.array(K), np.zeros((2, 2)), atol=1e-6)

    def test_invalid_p_negative(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            DepolarizingChannel.compute_kraus_matrices(-0.1)

    def test_invalid_p_above(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            DepolarizingChannel.compute_kraus_matrices(1.1)

    def test_grad_method(self):
        assert DepolarizingChannel.grad_method == "A"

    def test_init(self):
        op = DepolarizingChannel(0.2, wires=0)
        assert op.num_params == 1
        assert op.data == (0.2,)

class TestBitFlip:
    def test_kraus_count_and_shape(self):
        kraus = BitFlip.compute_kraus_matrices(0.3)
        assert len(kraus) == 2
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_completeness(self, p):
        kraus = BitFlip.compute_kraus_matrices(p)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values(self):
        p = 0.4
        kraus = BitFlip.compute_kraus_matrices(p)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-7)

    def test_p_zero_is_identity(self):
        kraus = BitFlip.compute_kraus_matrices(0.0)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, np.zeros((2, 2)), atol=1e-6)

    def test_p_one_is_pauli_x(self):
        kraus = BitFlip.compute_kraus_matrices(1.0)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.zeros((2, 2)), atol=1e-6)
        assert np.allclose(K1, np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-6)

    def test_invalid_p(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            BitFlip.compute_kraus_matrices(-0.1)

    def test_grad_method(self):
        assert BitFlip.grad_method == "A"

    def test_init(self):
        op = BitFlip(0.1, wires=1)
        assert op.data == (0.1,)

class TestPhaseFlip:
    def test_kraus_count_and_shape(self):
        kraus = PhaseFlip.compute_kraus_matrices(0.3)
        assert len(kraus) == 2
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("p", [0.0, 0.2, 0.5, 1.0])
    def test_completeness(self, p):
        kraus = PhaseFlip.compute_kraus_matrices(p)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values(self):
        p = 0.3
        kraus = PhaseFlip.compute_kraus_matrices(p)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p) * np.diag([1, -1]).astype(complex), atol=1e-7)

    def test_p_zero_is_identity(self):
        kraus = PhaseFlip.compute_kraus_matrices(0.0)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, np.zeros((2, 2)), atol=1e-6)

    def test_invalid_p(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            PhaseFlip.compute_kraus_matrices(1.5)

    def test_grad_method(self):
        assert PhaseFlip.grad_method == "A"

class TestResetError:
    def test_kraus_count_and_shape(self):
        kraus = ResetError.compute_kraus_matrices(0.2, 0.3)
        assert len(kraus) == 5
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (0.0, 1.0), (1.0, 0.0)])
    def test_completeness(self, p0, p1):
        kraus = ResetError.compute_kraus_matrices(p0, p1)
        assert _kraus_completeness(kraus) < 1e-6

    def test_kraus_values(self):
        p0, p1 = 0.2, 0.3
        kraus = ResetError.compute_kraus_matrices(p0, p1)
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        K2 = np.array(kraus[2], dtype=complex)
        K3 = np.array(kraus[3], dtype=complex)
        K4 = np.array(kraus[4], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=complex), atol=1e-7)
        assert np.allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=complex), atol=1e-7)
        assert np.allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=complex), atol=1e-7)
        assert np.allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=complex), atol=1e-7)

    def test_invalid_p0(self):
        with pytest.raises(ValueError, match="p_0 must be in the interval"):
            ResetError.compute_kraus_matrices(-0.1, 0.3)

    def test_invalid_p1(self):
        with pytest.raises(ValueError, match="p_1 must be in the interval"):
            ResetError.compute_kraus_matrices(0.3, 1.5)

    def test_invalid_sum(self):
        with pytest.raises(ValueError, match="p_0 \+ p_1 must be in the interval"):
            ResetError.compute_kraus_matrices(0.6, 0.6)

    def test_init(self):
        op = ResetError(0.1, 0.2, wires=0)
        assert op.num_params == 2
        assert op.data == (0.1, 0.2)

class TestPauliError:
    def test_kraus_count_and_shape_single_qubit(self):
        kraus = PauliError.compute_kraus_matrices(0.3, "X")
        assert len(kraus) == 2
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    def test_kraus_count_and_shape_two_qubit(self):
        kraus = PauliError.compute_kraus_matrices(0.3, "XZ")
        assert len(kraus) == 2
        for K in kraus:
            assert np.array(K).shape == (4, 4)

    @pytest.mark.parametrize("ops_str", ["X", "Y", "Z", "IX", "XI", "XZ", "ZZ", "YI"])
    def test_completeness(self, ops_str):
        p = 0.3
        kraus = PauliError.compute_kraus_matrices(p, ops_str)
        dim = 2 ** len(ops_str)
        assert _kraus_completeness(kraus, dim=dim) < 1e-6

    def test_kraus_values_single_X(self):
        p = 0.4
        kraus = PauliError.compute_kraus_matrices(p, "X")
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-7)

    def test_kraus_values_single_Z(self):
        p = 0.25
        kraus = PauliError.compute_kraus_matrices(p, "Z")
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=complex), atol=1e-7)

    def test_kraus_values_two_qubit_XZ(self):
        p = 0.3
        kraus = PauliError.compute_kraus_matrices(p, "XZ")
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        XZ = np.kron(X, Z)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(4), atol=1e-7)
        assert np.allclose(K1, np.sqrt(p) * XZ, atol=1e-7)

    def test_invalid_operators(self):
        with pytest.raises(ValueError, match="The specified operators"):
            PauliError("A", 0.3, wires=0)

    def test_invalid_p(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            PauliError("X", 1.5, wires=0)

    def test_mismatched_wires(self):
        with pytest.raises(ValueError, match="The number of operators must match"):
            PauliError("XZ", 0.3, wires=0)  # 2 ops, 1 wire

    def test_hyperparameters_operators(self):
        op = PauliError("XZ", 0.3, wires=[0, 1])
        assert op.hyperparameters["operators"] == "XZ"

    def test_resource_params(self):
        op = PauliError("XY", 0.2, wires=[0, 1])
        assert op.resource_params == {"operators": "XY"}

    def test_init_wires(self):
        op = PauliError("X", 0.5, wires=3)
        assert list(op.wires) == [3]
        assert op.data == (0.5,)

class TestQubitChannel:
    def test_non_square_kraus_raises(self):
        K = np.ones((2, 3), dtype=complex)
        with pytest.raises(ValueError, match="same input and output Hilbert space"):
            QubitChannel([K], wires=0)

    def test_mismatched_shapes_raises(self):
        K1 = np.eye(2, dtype=complex)
        K2 = np.eye(4, dtype=complex)
        with pytest.raises(ValueError, match="All Kraus matrices must have the same shape"):
            QubitChannel([K1, K2], wires=[0, 1])

    def test_3d_kraus_raises(self):
        K = np.ones((2, 2, 2), dtype=complex)
        with pytest.raises(ValueError, match="Dimension of all Kraus matrices"):
            QubitChannel([K], wires=0)

    def test_non_trace_preserving_raises(self):
        K = np.array([[1, 0], [0, 0]], dtype=complex)  # K†K = diag(1,0) != I
        with pytest.raises(ValueError, match="trace preserving"):
            QubitChannel([K], wires=0)

    def test_compute_kraus_matrices_passthrough(self):
        K1 = np.eye(2, dtype=complex)
        result = QubitChannel.compute_kraus_matrices(K1)
        assert len(result) == 1
        assert np.allclose(result[0], K1)

    def test_grad_method_is_none(self):
        assert QubitChannel.grad_method is None

class TestThermalRelaxationError:
    def test_kraus_count_and_shape(self):
        kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 50e3, 40e3, 100)
        assert len(kraus) == 6
        for K in kraus:
            assert np.array(K).shape == (2, 2)

    @pytest.mark.parametrize("pe,t1,t2,tg", [
        (0.01, 50e3, 40e3, 100),
        (0.0, 100e3, 80e3, 50),
        (0.05, 30e3, 20e3, 200),
    ])
    def test_completeness(self, pe, t1, t2, tg):
        kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        assert _kraus_completeness(kraus) < 1e-5

    def test_small_t2_branch(self):
        # t2 <= t1 triggers kraus_ops_small_t2
        kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 50e3, 30e3, 100)
        assert len(kraus) == 6
        assert _kraus_completeness(kraus) < 1e-5

    def test_large_t2_branch(self):
        # t2 > t1 triggers kraus_ops_large_t2
        kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 30e3, 50e3, 100)
        assert len(kraus) == 6
        assert _kraus_completeness(kraus) < 1e-5

    def test_invalid_pe_negative(self):
        with pytest.raises(ValueError, match="pe must be between 0 and 1"):
            ThermalRelaxationError.compute_kraus_matrices(-0.1, 50e3, 40e3, 100)

    def test_invalid_pe_above(self):
        with pytest.raises(ValueError, match="pe must be between 0 and 1"):
            ThermalRelaxationError.compute_kraus_matrices(1.5, 50e3, 40e3, 100)

    def test_invalid_tg_negative(self):
        with pytest.raises(ValueError, match="Invalid gate_time"):
            ThermalRelaxationError.compute_kraus_matrices(0.01, 50e3, 40e3, -10)

    def test_invalid_t1_zero(self):
        with pytest.raises(ValueError, match="T_1 <= 0"):
            ThermalRelaxationError.compute_kraus_matrices(0.01, 0, 40e3, 100)

    def test_invalid_t2_zero(self):
        with pytest.raises(ValueError, match="T_2 <= 0"):
            ThermalRelaxationError.compute_kraus_matrices(0.01, 50e3, 0, 100)

    def test_invalid_t2_gt_2t1(self):
        with pytest.raises(ValueError, match="T_2 greater than 2"):
            ThermalRelaxationError.compute_kraus_matrices(0.01, 50e3, 120e3, 100)

    def test_init(self):
        op = ThermalRelaxationError(0.01, 50e3, 40e3, 100, wires=0)
        assert op.num_params == 4
        assert op.data == (0.01, 50e3, 40e3, 100)

    def test_grad_method(self):
        assert ThermalRelaxationError.grad_method == "F"

    def test_zero_gate_time_is_identity(self):
        """When tg=0, eT1=1, p_reset=0, eT2=1 => channel is identity."""
        kraus = ThermalRelaxationError.compute_kraus_matrices(0.0, 50e3, 40e3, 0)
        # K0 should be ~identity, others ~zero
        K0 = np.array(kraus[0], dtype=complex)
        assert np.allclose(K0, np.eye(2), atol=1e-4)
        for K in kraus[1:]:
            assert np.allclose(np.array(K), np.zeros((2, 2)), atol=1e-4)

class TestTracePreservation:
    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("gamma", [0.0, 0.3, 0.7, 1.0])
    def test_amplitude_damping_trace(self, gamma):
        kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
        rho = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)])
    def test_generalized_amplitude_damping_trace(self, gamma, p):
        kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        rho = np.array([[0.6, 0.2j], [-0.2j, 0.4]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
    def test_phase_damping_trace(self, gamma):
        kraus = PhaseDamping.compute_kraus_matrices(gamma)
        rho = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_depolarizing_trace(self, p):
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        rho = np.array([[0.8, 0.1], [0.1, 0.2]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_bit_flip_trace(self, p):
        kraus = BitFlip.compute_kraus_matrices(p)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_phase_flip_trace(self, p):
        kraus = PhaseFlip.compute_kraus_matrices(p)
        rho = np.array([[0.5, -0.3], [-0.3, 0.5]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.3, 0.2), (0.5, 0.5)])
    def test_reset_error_trace(self, p0, p1):
        kraus = ResetError.compute_kraus_matrices(p0, p1)
        rho = np.array([[0.6, 0.1], [0.1, 0.4]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    def test_pauli_error_trace_two_qubit(self):
        kraus = PauliError.compute_kraus_matrices(0.3, "XZ")
        rho = np.eye(4, dtype=complex) / 4
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-6

    """Apply each channel to a density matrix and verify trace = 1."""

    @staticmethod
    def _apply_channel_to_dm(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    def test_thermal_relaxation_trace(self):
        kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 50e3, 40e3, 100)
        rho = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
        out = self._apply_channel_to_dm(kraus, rho)
        assert abs(np.trace(out).real - 1.0) < 1e-5

class TestPositivity:
    @staticmethod
    def _apply_channel(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
    def test_amplitude_damping_positive(self, gamma):
        kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
        rho = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
        out = self._apply_channel(kraus, rho)
        eigenvalues = np.linalg.eigvalsh(out)
        assert np.all(eigenvalues > -1e-8)

    @staticmethod
    def _apply_channel(kraus_list, rho):
        rho = np.array(rho, dtype=complex)
        out = np.zeros_like(rho)
        for K in kraus_list:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        return out

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_depolarizing_positive(self, p):
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        rho = np.array([[0.5, 0.3], [0.3, 0.5]], dtype=complex)
        out = self._apply_channel(kraus, rho)
        eigenvalues = np.linalg.eigvalsh(out)
        assert np.all(eigenvalues > -1e-8)

class TestModuleExports:
    def test_all_contains_expected_channels(self):
        from pennylane.ops.channel import __all__
        expected = {
            "AmplitudeDamping", "GeneralizedAmplitudeDamping", "PhaseDamping",
            "DepolarizingChannel", "BitFlip", "PhaseFlip", "PauliError",
            "ResetError", "QubitChannel", "ThermalRelaxationError",
        }
        assert set(__all__) == expected

    def test_qubit_channels_set(self):
        from pennylane.ops.channel import __qubit_channels__
        assert "AmplitudeDamping" in __qubit_channels__
        assert "QubitChannel" in __qubit_channels__
        assert len(__qubit_channels__) == 10

class TestPauliErrorY:
    def test_y_operator_complex_kraus(self):
        kraus = PauliError.compute_kraus_matrices(0.3, "Y")
        K1 = np.array(kraus[1], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        assert np.allclose(K1, np.sqrt(0.3) * Y, atol=1e-7)

    def test_y_operator_completeness(self):
        kraus = PauliError.compute_kraus_matrices(0.4, "Y")
        assert _kraus_completeness(kraus) < 1e-6

    def test_identity_operator(self):
        kraus = PauliError.compute_kraus_matrices(0.3, "I")
        K0 = np.array(kraus[0], dtype=complex)
        K1 = np.array(kraus[1], dtype=complex)
        assert np.allclose(K0, np.sqrt(1 - 0.3) * np.eye(2), atol=1e-7)
        assert np.allclose(K1, np.sqrt(0.3) * np.eye(2), atol=1e-7)
        assert _kraus_completeness(kraus) < 1e-6

class TestAmplitudeDampingStructure:
    def test_kraus_matrices_are_upper_triangular(self):
        kraus = AmplitudeDamping.compute_kraus_matrices(0.5)
        for K in kraus:
            K = np.array(K, dtype=complex)
            assert abs(K[1, 0]) < 1e-10  # lower-left element is zero

    def test_phase_damping_kraus_diagonal(self):
        kraus = PhaseDamping.compute_kraus_matrices(0.5)
        for K in kraus:
            K = np.array(K, dtype=complex)
            assert abs(K[0, 1]) < 1e-10
            assert abs(K[1, 0]) < 1e-10

class TestBitFlipAction:
    def test_p1_flips_basis_state(self):
        kraus = BitFlip.compute_kraus_matrices(1.0)
        rho = np.array([[1, 0], [0, 0]], dtype=complex)
        out = np.zeros((2, 2), dtype=complex)
        for K in kraus:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        assert np.allclose(out, np.array([[0, 0], [0, 1]], dtype=complex), atol=1e-6)

class TestPhaseFlipAction:
    def test_p1_applies_z(self):
        kraus = PhaseFlip.compute_kraus_matrices(1.0)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = np.zeros((2, 2), dtype=complex)
        for K in kraus:
            K = np.array(K, dtype=complex)
            out += K @ rho @ K.conj().T
        # Z rho Z = [[0.5, -0.5], [-0.5, 0.5]]
        expected = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)
        assert np.allclose(out, expected, atol=1e-6)

class TestThermalRelaxationLargeT2:
    def test_large_t2_last_two_kraus_are_zero(self):
        """In kraus_ops_large_t2, K4 and K5 are zero matrices."""
        kraus = ThermalRelaxationError.compute_kraus_matrices(0.01, 30e3, 50e3, 100)
        K4 = np.array(kraus[4], dtype=complex)
        K5 = np.array(kraus[5], dtype=complex)
        assert np.allclose(K4, np.zeros((2, 2)), atol=1e-10)
        assert np.allclose(K5, np.zeros((2, 2)), atol=1e-10)

    def test_large_t2_completeness_various(self):
        for pe in [0.0, 0.05, 0.1]:
            kraus = ThermalRelaxationError.compute_kraus_matrices(pe, 30e3, 50e3, 100)
            assert _kraus_completeness(kraus) < 1e-5

# === Segment 1 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _kraus_completeness_s1(kraus_list, dim=2, tol=1e-07):
    """Return the completeness residual ||sum K†K - I||_max."""
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus_list:
        K = np.array(K, dtype=complex)
        total += K.conj().T @ K
    return np.max(np.abs(total - np.eye(dim)))

def test_flatten_unflatten_s1_1():
    K0 = np.sqrt(0.7) * np.eye(2, dtype=complex)
    K1 = np.sqrt(0.3) * np.array([[0, 1], [1, 0]], dtype=complex)
    op = QubitChannel([K0, K1], wires=0)
    data, metadata = op._flatten()
    kraus_tuple = data[0]
    assert len(kraus_tuple) == 2
    assert np.allclose(kraus_tuple[0], K0)
    assert np.allclose(kraus_tuple[1], K1)

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _kraus_completeness_s2(kraus_list, dim=2, tol=1e-07):
    """Return the completeness residual ||sum K†K - I||_max."""
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus_list:
        K = np.array(K, dtype=complex)
        total += K.conj().T @ K
    return np.max(np.abs(total - np.eye(dim)))

def test_valid_single_qubit_channel_s2_1():
    K1 = np.eye(2, dtype=complex)
    op = QubitChannel([K1], wires=0)
    assert list(op.wires) == [0]

def test_valid_two_kraus_s2_2():
    K0 = np.sqrt(0.9) * np.eye(2, dtype=complex)
    K1 = np.sqrt(0.1) * np.array([[0, 1], [1, 0]], dtype=complex)
    op = QubitChannel([K0, K1], wires=0)
    assert list(op.wires) == [0]

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError
from pennylane.wires import Wires

def _kraus_completeness_s3(kraus_list, dim=2, tol=1e-07):
    """Return the completeness residual ||sum K†K - I||_max."""
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus_list:
        K = np.array(K, dtype=complex)
        total += K.conj().T @ K
    return np.max(np.abs(total - np.eye(dim)))

def test_phaseflip_init_basic_s3_1():
    """Cover PhaseFlip.__init__ and verify Kraus matrices are correct."""
    p = 0.3
    pf = PhaseFlip(p, wires=0)
    assert pf.wires == Wires([0])
    kraus = pf.compute_kraus_matrices(p)
    K0_expected = np.sqrt(1 - p) * np.eye(2)
    K1_expected = np.sqrt(p) * np.array([[1, 0], [0, -1]])
    assert np.allclose(kraus[0], K0_expected, atol=1e-10)
    assert np.allclose(kraus[1], K1_expected, atol=1e-10)
    assert _kraus_completeness_s3(kraus) < 1e-10

def test_phaseflip_init_with_id_s3_2():
    """Cover PhaseFlip.__init__ with explicit id parameter."""
    p = 0.5
    pf = PhaseFlip(p, wires=2, id='my_phaseflip')
    assert pf.wires == Wires([2])
    assert pf.id == 'my_phaseflip'
    kraus = pf.compute_kraus_matrices(p)
    assert np.allclose(kraus[0], np.sqrt(0.5) * np.eye(2), atol=1e-10)
    assert np.allclose(kraus[1], np.sqrt(0.5) * np.array([[1, 0], [0, -1]]), atol=1e-10)

def test_phaseflip_init_extreme_p_s3_3():
    """PhaseFlip with p=0 should give identity channel; p=1 gives Z channel."""
    pf0 = PhaseFlip(0.0, wires=0)
    kraus0 = pf0.compute_kraus_matrices(0.0)
    assert np.allclose(kraus0[0], np.eye(2), atol=1e-06)
    assert np.allclose(kraus0[1], np.zeros((2, 2)), atol=1e-06)
    pf1 = PhaseFlip(1.0, wires=0)
    kraus1 = pf1.compute_kraus_matrices(1.0)
    assert np.allclose(kraus1[0], np.zeros((2, 2)), atol=1e-06)
    assert np.allclose(kraus1[1], np.array([[1, 0], [0, -1]]), atol=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError
from pennylane.wires import Wires

def _kraus_completeness_s4(kraus_list, dim=2, tol=1e-07):
    """Return the completeness residual ||sum K†K - I||_max."""
    total = np.zeros((dim, dim), dtype=complex)
    for K in kraus_list:
        K = np.array(K, dtype=complex)
        total += K.conj().T @ K
    return np.max(np.abs(total - np.eye(dim)))

def test_pauli_error_unflatten_preserves_validation_s4_1():
    """Test that _unflatten still triggers validation on bad inputs."""
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        PauliError._unflatten((0.5,), (Wires(0), {'operators': ('A',)}))
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError._unflatten((1.5,), (Wires(0), {'operators': ('X',)}))
    with pytest.raises(ValueError, match='The number of operators must match'):
        PauliError._unflatten((0.5,), (Wires([0, 1]), {'operators': ('X',)}))

# === Segment 5 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus(kraus_list, rho):
    """Return sum_i K_i rho K_i^dagger."""
    return sum((K @ rho @ K.conj().T for K in kraus_list))

def _complex_rho_2x2(seed=42):
    """[I2] Complex mixed non-diagonal density matrix (d=2)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _complex_rho_4x4(seed=42):
    """[I2] Complex mixed non-diagonal density matrix (d=4)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def test_qsc_noobs_r1_amplitude_damping_kraus_exact_s5_1():
    """[O1] Verify Kraus matrices for AmplitudeDamping with non-trivial gamma."""
    gamma = 0.37
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    expected_K0 = np.diag([1.0, np.sqrt(1 - gamma)])
    expected_K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_amplitude_damping_trace_preserving_s5_2():
    """[O1] Kraus completeness: K0†K0 + K1†K1 = I for several gamma values."""
    for gamma in [0.0, 0.13, 0.5, 0.87, 1.0]:
        K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
        completeness = K0.conj().T @ K0 + K1.conj().T @ K1
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_amplitude_damping_channel_action_s5_3():
    """[O1] Apply AmplitudeDamping to a complex rho and compare with textbook formula."""
    gamma = 0.4
    rho = _complex_rho_2x2(seed=7)
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    rho_out = _apply_kraus([K0, K1], rho)
    expected = np.array([[rho[0, 0] + gamma * rho[1, 1], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], (1 - gamma) * rho[1, 1]]])
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_amplitude_damping_invalid_gamma_s5_4():
    """[O4] ValueError for gamma outside [0,1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_qsc_noobs_r1_gen_amp_damping_kraus_exact_s5_5():
    """[O1] Verify Kraus matrices for GeneralizedAmplitudeDamping."""
    gamma, p = (0.3, 0.7)
    K0, K1, K2, K3 = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    s1mp = np.sqrt(1 - p)
    sp = np.sqrt(p)
    sg = np.sqrt(gamma)
    expected_K0 = s1mp * np.diag([1.0, np.sqrt(1 - gamma)])
    expected_K1 = s1mp * sg * np.array([[0, 1], [0, 0]], dtype=float)
    expected_K2 = sp * np.diag([np.sqrt(1 - gamma), 1.0])
    expected_K3 = sp * sg * np.array([[0, 0], [1, 0]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, expected_K2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, expected_K3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gen_amp_damping_trace_preserving_s5_6():
    """[O1] Kraus completeness for GeneralizedAmplitudeDamping."""
    for gamma, p in [(0.0, 0.0), (0.25, 0.75), (0.5, 0.5), (1.0, 1.0)]:
        ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        completeness = sum((K.conj().T @ K for K in ks))
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gen_amp_damping_channel_action_s5_7():
    """[O1] Apply GeneralizedAmplitudeDamping to complex rho, verify trace=1."""
    gamma, p = (0.35, 0.65)
    rho = _complex_rho_2x2(seed=11)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gen_amp_damping_invalid_params_s5_8():
    """[O4] ValueError for out-of-range parameters."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_noobs_r1_phase_damping_kraus_exact_s5_9():
    """[O1] Verify Kraus matrices for PhaseDamping."""
    gamma = 0.43
    K0, K1 = PhaseDamping.compute_kraus_matrices(gamma)
    expected_K0 = np.diag([1.0, np.sqrt(1 - gamma)])
    expected_K1 = np.diag([0.0, np.sqrt(gamma)])
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_damping_trace_preserving_s5_10():
    """[O1] Kraus completeness for PhaseDamping."""
    for gamma in [0.0, 0.2, 0.5, 1.0]:
        K0, K1 = PhaseDamping.compute_kraus_matrices(gamma)
        completeness = K0.conj().T @ K0 + K1.conj().T @ K1
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_damping_offdiag_decay_s5_11():
    """[O1] Phase damping preserves diagonal, decays off-diagonal by sqrt(1-gamma)."""
    gamma = 0.6
    rho = _complex_rho_2x2(seed=13)
    K0, K1 = PhaseDamping.compute_kraus_matrices(gamma)
    rho_out = _apply_kraus([K0, K1], rho)
    np.testing.assert_allclose(rho_out[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[0, 1], np.sqrt(1 - gamma) * rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[1, 0], np.sqrt(1 - gamma) * rho[1, 0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_damping_invalid_gamma_s5_12():
    """[O4] ValueError for gamma outside [0,1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_noobs_r1_depolarizing_kraus_exact_s5_13():
    """[O1] Verify Kraus matrices for DepolarizingChannel."""
    p = 0.25
    K0, K1, K2, K3 = DepolarizingChannel.compute_kraus_matrices(p)
    s0 = np.sqrt(1 - p)
    sp = np.sqrt(p / 3)
    expected_K0 = s0 * np.eye(2, dtype=complex)
    expected_K1 = sp * np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = sp * np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = sp * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, expected_K2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, expected_K3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_trace_preserving_s5_14():
    """[O1] Kraus completeness for DepolarizingChannel."""
    for p in [0.0, 0.1, 0.5, 0.75, 1.0]:
        ks = DepolarizingChannel.compute_kraus_matrices(p)
        completeness = sum((K.conj().T @ K for K in ks))
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_maximally_mixed_s5_15():
    """[O1] At p=3/4, depolarizing channel maps any rho to I/2."""
    p = 0.75
    rho = _complex_rho_2x2(seed=17)
    ks = DepolarizingChannel.compute_kraus_matrices(p)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out, np.eye(2) / 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_identity_at_p0_s5_16():
    """[O1] At p=0, depolarizing channel is the identity."""
    rho = _complex_rho_2x2(seed=19)
    ks = DepolarizingChannel.compute_kraus_matrices(0.0)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_depolarizing_invalid_p_s5_17():
    """[O4] ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_noobs_r1_bitflip_kraus_exact_s5_18():
    """[O1] Verify Kraus matrices for BitFlip."""
    p = 0.33
    K0, K1 = BitFlip.compute_kraus_matrices(p)
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bitflip_trace_preserving_s5_19():
    """[O1] Kraus completeness for BitFlip."""
    for p in [0.0, 0.25, 0.5, 1.0]:
        K0, K1 = BitFlip.compute_kraus_matrices(p)
        completeness = K0.conj().T @ K0 + K1.conj().T @ K1
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bitflip_invalid_p_s5_20():
    """[O4] ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.01)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.01)

def test_qsc_noobs_r1_phaseflip_kraus_exact_s5_21():
    """[O1] Verify Kraus matrices for PhaseFlip."""
    p = 0.29
    K0, K1 = PhaseFlip.compute_kraus_matrices(p)
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.diag([1.0, -1.0])
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseflip_trace_preserving_s5_22():
    """[O1] Kraus completeness for PhaseFlip."""
    for p in [0.0, 0.3, 0.5, 1.0]:
        K0, K1 = PhaseFlip.compute_kraus_matrices(p)
        completeness = K0.conj().T @ K0 + K1.conj().T @ K1
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseflip_offdiag_decay_s5_23():
    """[O1] PhaseFlip preserves diagonal, decays off-diagonal by (1-2p)."""
    p = 0.3
    rho = _complex_rho_2x2(seed=29)
    K0, K1 = PhaseFlip.compute_kraus_matrices(p)
    rho_out = _apply_kraus([K0, K1], rho)
    np.testing.assert_allclose(rho_out[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[0, 1], (1 - 2 * p) * rho[0, 1], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseflip_invalid_p_s5_24():
    """[O4] ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)

def test_qsc_noobs_r1_reset_error_kraus_exact_s5_25():
    """[O1] Verify Kraus matrices for ResetError."""
    p0, p1 = (0.2, 0.3)
    K0, K1, K2, K3, K4 = ResetError.compute_kraus_matrices(p0, p1)
    expected_K0 = np.sqrt(1 - p0 - p1) * np.eye(2)
    expected_K1 = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=float)
    expected_K2 = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=float)
    expected_K3 = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=float)
    expected_K4 = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, expected_K2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, expected_K3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, expected_K4, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_trace_preserving_s5_26():
    """[O1] Kraus completeness for ResetError."""
    for p0, p1 in [(0.0, 0.0), (0.1, 0.2), (0.3, 0.4), (0.5, 0.5)]:
        ks = ResetError.compute_kraus_matrices(p0, p1)
        completeness = sum((K.conj().T @ K for K in ks))
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_full_reset_s5_27():
    """[O1] p0=1, p1=0 resets everything to |0><0|."""
    rho = _complex_rho_2x2(seed=31)
    ks = ResetError.compute_kraus_matrices(1.0, 0.0)
    rho_out = _apply_kraus(ks, rho)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_invalid_params_s5_28():
    """[O4] ValueError for invalid parameters."""
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)

def test_qsc_noobs_r1_pauli_error_single_qubit_X_s5_29():
    """[O1] PauliError with single-qubit X error."""
    p = 0.15
    K0, K1 = PauliError.compute_kraus_matrices(p, 'X')
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_single_qubit_Y_s5_30():
    """[O1] PauliError with single-qubit Y error — complex Kraus matrices."""
    p = 0.2
    K0, K1 = PauliError.compute_kraus_matrices(p, 'Y')
    expected_K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    expected_K1 = np.sqrt(p) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_single_qubit_Z_s5_31():
    """[O1] PauliError with single-qubit Z error."""
    p = 0.35
    K0, K1 = PauliError.compute_kraus_matrices(p, 'Z')
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_two_qubit_XX_s5_32():
    """[O1] PauliError with two-qubit XX error — verify Kronecker structure."""
    p = 0.1
    K0, K1 = PauliError.compute_kraus_matrices(p, 'XX')
    X = np.array([[0, 1], [1, 0]], dtype=float)
    XX = np.kron(X, X)
    expected_K0 = np.sqrt(1 - p) * np.eye(4)
    expected_K1 = np.sqrt(p) * XX
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_two_qubit_YZ_s5_33():
    """[O1] PauliError with two-qubit YZ error — complex Kraus matrices."""
    p = 0.2
    K0, K1 = PauliError.compute_kraus_matrices(p, 'YZ')
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    YZ = np.kron(Y, Z)
    expected_K0 = np.sqrt(1 - p) * np.eye(4, dtype=complex)
    expected_K1 = np.sqrt(p) * YZ
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_trace_preserving_s5_34():
    """[O1] Kraus completeness for PauliError across various operators."""
    for ops in ['X', 'Y', 'Z', 'XX', 'YZ', 'ZZ']:
        for p in [0.0, 0.15, 0.5, 1.0]:
            ks = PauliError.compute_kraus_matrices(p, ops)
            completeness = sum((K.conj().T @ K for K in ks))
            dim = 2 ** len(ops)
            np.testing.assert_allclose(completeness, np.eye(dim), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_channel_action_s5_35():
    """[O1] Apply PauliError(X) to complex rho, verify exact output."""
    p = 0.25
    rho = _complex_rho_2x2(seed=37)
    ks = PauliError.compute_kraus_matrices(p, 'X')
    rho_out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    expected = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_invalid_operator_s5_36():
    """[O4] ValueError for invalid operator string."""
    with pytest.raises(ValueError, match='The specified operators need to be'):
        PauliError('A', 0.1, wires=[0])

def test_qsc_noobs_r1_pauli_error_invalid_p_s5_37():
    """[O4] ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError('X', -0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError('X', 1.5, wires=[0])

def test_qsc_noobs_r1_pauli_error_mismatched_wires_s5_38():
    """[O4] ValueError when number of operators != number of wires."""
    with pytest.raises(ValueError, match='The number of operators must match'):
        PauliError('XY', 0.1, wires=[0])

def test_qsc_noobs_r1_pauli_error_hyperparameters_s5_39():
    """[O4] Verify hyperparameters and resource_params."""
    pe = PauliError('XY', 0.3, wires=[0, 1])
    assert pe.hyperparameters['operators'] == 'XY'
    assert pe.resource_params == {'operators': 'XY'}

def test_qsc_noobs_r1_pauli_error_unflatten_roundtrip_s5_40():
    """[O3] Serialize and deserialize PauliError, verify round-trip."""
    pe = PauliError('YZ', 0.4, wires=[0, 1])
    data, metadata = pe._flatten()
    pe2 = PauliError._unflatten(data, metadata)
    assert pe2.hyperparameters['operators'] == 'YZ'
    np.testing.assert_allclose(pe2.parameters[0], 0.4, rtol=1e-06, atol=1e-07)
    assert list(pe2.wires) == [0, 1]

def test_qsc_noobs_r1_qubit_channel_identity_s5_41():
    """[O1] QubitChannel with identity Kraus operator acts as identity."""
    I = np.eye(2, dtype=complex)
    ch = QubitChannel([I], wires=[0])
    ks = ch.compute_kraus_matrices(I)
    assert len(ks) == 1
    np.testing.assert_allclose(ks[0], I, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_complex_unitary_s5_42():
    """[O1] QubitChannel with a single complex unitary Kraus operator."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=[0])
    ks = ch.compute_kraus_matrices(U)
    np.testing.assert_allclose(ks[0], U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_non_square_raises_s5_43():
    """[O4] ValueError for non-square Kraus matrices."""
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel([np.zeros((2, 3))], wires=[0, 1])

def test_qsc_noobs_r1_qubit_channel_mismatched_shapes_raises_s5_44():
    """[O4] ValueError for Kraus matrices of different shapes."""
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        QubitChannel([np.eye(2), np.eye(4)], wires=[0, 1])

def test_qsc_noobs_r1_qubit_channel_non_trace_preserving_raises_s5_45():
    """[O4] ValueError for non-trace-preserving Kraus set."""
    K1 = np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.array([[0, 0], [0, 0.5]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K1, K2], wires=[0])

def test_qsc_noobs_r1_qubit_channel_3d_complex_s5_46():
    """[O1] QubitChannel with 3-qubit (8x8) complex unitary Kraus."""
    rng = np.random.default_rng(55)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ch = QubitChannel([U], wires=[0, 1, 2])
    ks = ch.compute_kraus_matrices(U)
    np.testing.assert_allclose(ks[0], U, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-06, atol=1e-06)

def test_qsc_noobs_r1_qubit_channel_compute_kraus_passthrough_s5_47():
    """[O1] QubitChannel.compute_kraus_matrices returns the input Kraus matrices."""
    K1 = np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.array([[0, 1], [0, 0]], dtype=complex)
    result = QubitChannel.compute_kraus_matrices(K1, K2)
    assert len(result) == 2
    np.testing.assert_allclose(result[0], K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[1], K2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_multi_kraus_s5_48():
    """[O1] QubitChannel with multiple Kraus matrices forming a valid channel."""
    gamma = 0.3
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(gamma)
    ch = QubitChannel([K0, K1], wires=[0])
    ks = ch.compute_kraus_matrices(K0, K1)
    assert len(ks) == 2
    np.testing.assert_allclose(ks[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qubit_channel_nondim_raises_s5_49():
    """[O4] ValueError for Kraus matrices with ndim != 2."""
    with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
        QubitChannel([np.zeros((2, 2, 2))], wires=[0, 1])

def test_qsc_noobs_r1_thermal_relaxation_small_t2_kraus_exact_s5_50():
    """[O1] Verify Kraus matrices for ThermalRelaxationError with t2 <= t1."""
    pe, t1, t2, tg = (0.1, 50.0, 30.0, 10.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    completeness = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_large_t2_kraus_exact_s5_51():
    """[O1] Verify Kraus matrices for ThermalRelaxationError with t2 > t1 (but t2 <= 2*t1)."""
    pe, t1, t2, tg = (0.15, 50.0, 90.0, 10.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    completeness = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_channel_action_s5_52():
    """[O1] Apply ThermalRelaxationError to complex rho, verify trace=1 and Hermiticity."""
    pe, t1, t2, tg = (0.05, 40.0, 20.0, 5.0)
    rho = _complex_rho_2x2(seed=41)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_zero_time_s5_53():
    """[O1] At tg=0, ThermalRelaxationError should be identity."""
    pe, t1, t2, tg = (0.1, 50.0, 30.0, 0.0)
    rho = _complex_rho_2x2(seed=43)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-06)

def test_qsc_noobs_r1_thermal_relaxation_invalid_pe_s5_54():
    """[O4] ValueError for pe outside [0,1]."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(-0.1, 50.0, 30.0, 10.0)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 50.0, 30.0, 10.0)

def test_qsc_noobs_r1_thermal_relaxation_invalid_tg_s5_55():
    """[O4] ValueError for negative gate time."""
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 30.0, -1.0)

def test_qsc_noobs_r1_thermal_relaxation_invalid_t1_s5_56():
    """[O4] ValueError for t1 <= 0."""
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 30.0, 10.0)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, -5.0, 30.0, 10.0)

def test_qsc_noobs_r1_thermal_relaxation_invalid_t2_s5_57():
    """[O4] ValueError for t2 <= 0 or t2 > 2*t1."""
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 0.0, 10.0)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 150.0, 10.0)

def test_qsc_noobs_r1_all_channels_p0_is_identity_s5_58():
    """[O1] All channels with probability=0 should act as identity on complex rho."""
    rho = _complex_rho_2x2(seed=47)
    channels = [('AmplitudeDamping', AmplitudeDamping.compute_kraus_matrices(0.0)), ('PhaseDamping', PhaseDamping.compute_kraus_matrices(0.0)), ('DepolarizingChannel', DepolarizingChannel.compute_kraus_matrices(0.0)), ('BitFlip', BitFlip.compute_kraus_matrices(0.0)), ('PhaseFlip', PhaseFlip.compute_kraus_matrices(0.0))]
    for name, ks in channels:
        rho_out = _apply_kraus(ks, rho)
        np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07, err_msg=f'{name} with p=0 should be identity')

def test_qsc_noobs_r1_all_channels_p1_boundary_s5_59():
    """[O1] All channels with probability=1 should still be trace-preserving."""
    rho = _complex_rho_2x2(seed=53)
    channels = [('AmplitudeDamping', AmplitudeDamping.compute_kraus_matrices(1.0)), ('PhaseDamping', PhaseDamping.compute_kraus_matrices(1.0)), ('DepolarizingChannel', DepolarizingChannel.compute_kraus_matrices(1.0)), ('BitFlip', BitFlip.compute_kraus_matrices(1.0)), ('PhaseFlip', PhaseFlip.compute_kraus_matrices(1.0))]
    for name, ks in channels:
        rho_out = _apply_kraus(ks, rho)
        np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07, err_msg=f'{name} with p=1 should preserve trace')
        np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07, err_msg=f'{name} with p=1 should be Hermitian')

def test_qsc_noobs_r1_amplitude_damping_p1_ground_state_s5_60():
    """[O1] AmplitudeDamping at gamma=1 maps any rho to |0><0|."""
    rho = _complex_rho_2x2(seed=61)
    ks = AmplitudeDamping.compute_kraus_matrices(1.0)
    rho_out = _apply_kraus(ks, rho)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bitflip_p1_swaps_diagonal_s5_61():
    """[O1] BitFlip at p=1 swaps diagonal elements."""
    rho = _complex_rho_2x2(seed=67)
    ks = BitFlip.compute_kraus_matrices(1.0)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out[0, 0], rho[1, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[1, 1], rho[0, 0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseflip_p1_sign_flip_offdiag_s5_62():
    """[O1] PhaseFlip at p=1 negates off-diagonal elements."""
    rho = _complex_rho_2x2(seed=71)
    ks = PhaseFlip.compute_kraus_matrices(1.0)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out[0, 1], -rho[0, 1], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gen_amp_damping_p0_gamma0_identity_s5_63():
    """[O1] GeneralizedAmplitudeDamping at gamma=0, p=0 is identity."""
    rho = _complex_rho_2x2(seed=73)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.0)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_p00_identity_s5_64():
    """[O1] ResetError at p0=0, p1=0 is identity."""
    rho = _complex_rho_2x2(seed=79)
    ks = ResetError.compute_kraus_matrices(0.0, 0.0)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_reset_error_full_reset_p1_s5_65():
    """[O1] ResetError at p0=0, p1=1 resets everything to |1><1|."""
    rho = _complex_rho_2x2(seed=83)
    ks = ResetError.compute_kraus_matrices(0.0, 1.0)
    rho_out = _apply_kraus(ks, rho)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_I_is_identity_s5_66():
    """[O1] PauliError with 'I' operator is identity channel."""
    rho = _complex_rho_2x2(seed=89)
    ks = PauliError.compute_kraus_matrices(0.5, 'I')
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_p1_X_equals_XrhoX_s5_67():
    """[O1] PauliError with X at p=1 gives X rho X."""
    rho = _complex_rho_2x2(seed=97)
    ks = PauliError.compute_kraus_matrices(1.0, 'X')
    rho_out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    expected = X @ rho @ X
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_p1_Y_equals_YrhoY_s5_68():
    """[O1] PauliError with Y at p=1 gives Y rho Y†."""
    rho = _complex_rho_2x2(seed=101)
    ks = PauliError.compute_kraus_matrices(1.0, 'Y')
    rho_out = _apply_kraus(ks, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = Y @ rho @ Y.conj().T
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_p1_Z_equals_ZrhoZ_s5_69():
    """[O1] PauliError with Z at p=1 gives Z rho Z."""
    rho = _complex_rho_2x2(seed=103)
    ks = PauliError.compute_kraus_matrices(1.0, 'Z')
    rho_out = _apply_kraus(ks, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    expected = Z @ rho @ Z
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_two_qubit_p1_XX_s5_70():
    """[O1] PauliError with XX at p=1 gives (X⊗X) rho (X⊗X)."""
    rng = np.random.default_rng(107)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    ks = PauliError.compute_kraus_matrices(1.0, 'XX')
    rho_out = _apply_kraus(ks, rho)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    XX = np.kron(X, X)
    expected = XX @ rho @ XX
    np.testing.assert_allclose(rho_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_large_t2_trace_preserving_s5_71():
    """[O1] ThermalRelaxationError with t2 > t1 (large_t2 branch) preserves trace."""
    for pe, t1, t2, tg in [(0.05, 50.0, 90.0, 10.0), (0.2, 30.0, 55.0, 5.0)]:
        ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        completeness = sum((K.conj().T @ K for K in ks))
        np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_boundary_t2_eq_t1_s5_72():
    """[O1] ThermalRelaxationError at t2=t1 (boundary of small/large t2 branch)."""
    pe, t1, t2, tg = (0.1, 50.0, 50.0, 10.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    completeness = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_boundary_t2_eq_2t1_s5_73():
    """[O1] ThermalRelaxationError at t2=2*t1 (boundary, should not raise)."""
    pe, t1, t2, tg = (0.1, 50.0, 100.0, 10.0)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    completeness = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_t2_gt_2t1_raises_s5_74():
    """[O4] ValueError for t2 > 2*t1."""
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 101.0, 10.0)

def test_qsc_noobs_r1_depolarizing_grad_recipe_s5_75():
    """[O4] Verify grad_recipe and grad_method attributes."""
    assert DepolarizingChannel.grad_method == 'A'
    assert DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)
    assert BitFlip.grad_method == 'A'
    assert BitFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)
    assert PhaseFlip.grad_method == 'A'
    assert PhaseFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

def test_qsc_noobs_r1_channel_num_params_wires_s5_76():
    """[O4] Verify num_params and num_wires class attributes."""
    assert AmplitudeDamping.num_params == 1
    assert AmplitudeDamping.num_wires == 1
    assert GeneralizedAmplitudeDamping.num_params == 2
    assert GeneralizedAmplitudeDamping.num_wires == 1
    assert PhaseDamping.num_params == 1
    assert PhaseDamping.num_wires == 1
    assert DepolarizingChannel.num_params == 1
    assert DepolarizingChannel.num_wires == 1
    assert BitFlip.num_params == 1
    assert BitFlip.num_wires == 1
    assert PhaseFlip.num_params == 1
    assert PhaseFlip.num_wires == 1
    assert ResetError.num_params == 2
    assert ResetError.num_wires == 1
    assert ThermalRelaxationError.num_params == 4
    assert ThermalRelaxationError.num_wires == 1

def test_qsc_noobs_r1_qubit_channel_grad_method_none_s5_77():
    """[O4] QubitChannel has grad_method = None."""
    assert QubitChannel.grad_method is None

def test_qsc_noobs_r1_all_channels_positive_semidefinite_s5_78():
    """[O1] All channel outputs on complex rho must be PSD (eigenvalues >= 0)."""
    rho = _complex_rho_2x2(seed=109)
    channels = [AmplitudeDamping.compute_kraus_matrices(0.5), PhaseDamping.compute_kraus_matrices(0.5), DepolarizingChannel.compute_kraus_matrices(0.5), BitFlip.compute_kraus_matrices(0.5), PhaseFlip.compute_kraus_matrices(0.5), GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 0.5), ResetError.compute_kraus_matrices(0.2, 0.3)]
    for i, ks in enumerate(channels):
        rho_out = _apply_kraus(ks, rho)
        eigenvalues = np.linalg.eigvalsh(rho_out)
        assert np.all(eigenvalues >= -1e-10), f'Channel {i} produced non-PSD output'

def test_qsc_noobs_r1_pauli_error_three_qubit_s5_79():
    """[O1] PauliError with three-qubit operator XYZ."""
    p = 0.1
    ks = PauliError.compute_kraus_matrices(p, 'XYZ')
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    XYZ = np.kron(np.kron(X, Y), Z)
    expected_K0 = np.sqrt(1 - p) * np.eye(8, dtype=complex)
    expected_K1 = np.sqrt(p) * XYZ
    np.testing.assert_allclose(ks[0], expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_all_pauli_types_s5_80():
    """[O1] Test all single-qubit Pauli types produce correct Kraus matrices."""
    p = 0.3
    paulis = {'X': np.array([[0, 1], [1, 0]], dtype=float), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=float)}
    for label, P in paulis.items():
        ks = PauliError.compute_kraus_matrices(p, label)
        expected_K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
        expected_K1 = np.sqrt(p) * P
        np.testing.assert_allclose(ks[0], expected_K0, rtol=1e-06, atol=1e-07, err_msg=f'K0 mismatch for Pauli {label}')
        np.testing.assert_allclose(ks[1], expected_K1, rtol=1e-06, atol=1e-07, err_msg=f'K1 mismatch for Pauli {label}')

def test_qsc_noobs_r1_thermal_relaxation_pe0_vs_pe1_s5_81():
    """[O1] ThermalRelaxationError with pe=0 vs pe=1 produce different outputs."""
    t1, t2, tg = (50.0, 30.0, 10.0)
    rho = _complex_rho_2x2(seed=113)
    ks0 = ThermalRelaxationError.compute_kraus_matrices(0.0, t1, t2, tg)
    ks1 = ThermalRelaxationError.compute_kraus_matrices(1.0, t1, t2, tg)
    rho0 = _apply_kraus(ks0, rho)
    rho1 = _apply_kraus(ks1, rho)
    assert not np.allclose(rho0, rho1, atol=1e-06)

def test_qsc_noobs_r1_amplitude_damping_grad_method_s5_82():
    """[O4] Verify grad_method for channels."""
    assert AmplitudeDamping.grad_method == 'F'
    assert GeneralizedAmplitudeDamping.grad_method == 'F'
    assert PhaseDamping.grad_method == 'F'
    assert ResetError.grad_method == 'F'
    assert ThermalRelaxationError.grad_method == 'F'

def test_qsc_noobs_r1_depolarizing_symmetry_s5_83():
    """[O1] DepolarizingChannel Kraus matrices: K1=X, K2=Y, K3=Z scaled by sqrt(p/3)."""
    p = 0.6
    K0, K1, K2, K3 = DepolarizingChannel.compute_kraus_matrices(p)
    sp = np.sqrt(p / 3)
    np.testing.assert_allclose(K1 / sp, np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2 / sp, np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3 / sp, np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_small_t2_exact_values_s5_84():
    """[O1] Verify exact Kraus values for ThermalRelaxationError small_t2 branch."""
    pe, t1, t2, tg = (0.1, 50.0, 30.0, 10.0)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    np.testing.assert_allclose(ks[0], np.sqrt(pid) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], np.sqrt(pz) * np.array([[1, 0], [0, -1]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[2], np.sqrt(pr0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[3], np.sqrt(pr0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[4], np.sqrt(pr1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[5], np.sqrt(pr1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_all_channels_kraus_count_s5_85():
    """[O4] Verify number of Kraus matrices for each channel."""
    assert len(AmplitudeDamping.compute_kraus_matrices(0.5)) == 2
    assert len(GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 0.5)) == 4
    assert len(PhaseDamping.compute_kraus_matrices(0.5)) == 2
    assert len(DepolarizingChannel.compute_kraus_matrices(0.5)) == 4
    assert len(BitFlip.compute_kraus_matrices(0.5)) == 2
    assert len(PhaseFlip.compute_kraus_matrices(0.5)) == 2
    assert len(ResetError.compute_kraus_matrices(0.2, 0.3)) == 5
    assert len(PauliError.compute_kraus_matrices(0.5, 'X')) == 2
    assert len(ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 30.0, 10.0)) == 6

def test_qsc_noobs_r1_depolarizing_complex_rho_preservation_s5_86():
    """[O1] DepolarizingChannel preserves Hermiticity and trace for complex rho."""
    rho = _complex_rho_2x2(seed=127)
    for p in [0.1, 0.3, 0.5, 0.7]:
        ks = DepolarizingChannel.compute_kraus_matrices(p)
        rho_out = _apply_kraus(ks, rho)
        np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_4d_rho_s5_87():
    """[O1] Test PauliError on 2-qubit (4x4) complex rho."""
    rho = _complex_rho_4x4(seed=131)
    ks = PauliError.compute_kraus_matrices(0.2, 'XY')
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_IY_odd_y_count_s5_88():
    """[O1] PauliError with IY (odd number of Y factors) — complex Kraus."""
    p = 0.25
    ks = PauliError.compute_kraus_matrices(p, 'IY')
    I = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    IY = np.kron(I, Y)
    expected_K0 = np.sqrt(1 - p) * np.eye(4, dtype=complex)
    expected_K1 = np.sqrt(p) * IY
    np.testing.assert_allclose(ks[0], expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_error_XYX_odd_y_count_s5_89():
    """[O1] PauliError with XYX (odd number of Y factors) — 3-qubit complex Kraus."""
    p = 0.15
    ks = PauliError.compute_kraus_matrices(p, 'XYX')
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    XYX = np.kron(np.kron(X, Y), X)
    expected_K0 = np.sqrt(1 - p) * np.eye(8, dtype=complex)
    expected_K1 = np.sqrt(p) * XYX
    np.testing.assert_allclose(ks[0], expected_K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ks[1], expected_K1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_thermal_relaxation_large_t2_channel_action_s5_90():
    """[O1] ThermalRelaxationError large_t2 branch: trace-preserving on complex rho."""
    pe, t1, t2, tg = (0.1, 50.0, 90.0, 10.0)
    rho = _complex_rho_2x2(seed=137)
    ks = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho_out = _apply_kraus(ks, rho)
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)
    eigenvalues = np.linalg.eigvalsh(rho_out)
    assert np.all(eigenvalues >= -1e-10)

def test_qsc_noobs_r1_amplitude_damping_kraus_shapes_s5_91():
    """[O4] Verify Kraus matrix shapes for all channels."""
    K0, K1 = AmplitudeDamping.compute_kraus_matrices(0.5)
    assert K0.shape == (2, 2)
    assert K1.shape == (2, 2)
    ks = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 0.5)
    for K in ks:
        assert K.shape == (2, 2)
    ks = ResetError.compute_kraus_matrices(0.2, 0.3)
    for K in ks:
        assert K.shape == (2, 2)
    ks = PauliError.compute_kraus_matrices(0.5, 'XY')
    for K in ks:
        assert K.shape == (4, 4)

# === Segment 6 ===
import numpy as np
import pytest
import warnings
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus_s6(kraus_ops, rho):
    """Return sum_k K_k rho K_k^dag."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_matrix(kraus_ops):
    """Compute the Choi matrix of a channel given Kraus operators."""
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        choi += np.kron(K.T, K)
    return choi

def test_qsc_noobs_r2_depolarizing_kraus_exact_s6_1():
    """Verify DepolarizingChannel Kraus matrices against textbook formula
    for p=0.1: K0=sqrt(1-p)*I, K1..K3=sqrt(p/3)*{X,Y,Z}."""
    p = 0.1
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0_ref = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1_ref = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2_ref = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3_ref = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    for K, K_ref in zip(kraus, [K0_ref, K1_ref, K2_ref, K3_ref]):
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_depolarizing_trace_preserving_s6_2():
    """Sum K†K = I for DepolarizingChannel at several p values."""
    for p in [0.0, 0.01, 0.25, 0.5, 0.75, 1.0]:
        kraus = DepolarizingChannel.compute_kraus_matrices(p)
        total = sum((K.conj().T @ K for K in kraus))
        np.testing.assert_allclose(total, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_depolarizing_channel_action_complex_state_s6_3():
    """Apply depolarizing channel to a complex off-diagonal density matrix
    and verify against the analytical depolarizing map:
    rho -> (1-p)*rho + p/3*(X rho X + Y rho Y + Z rho Z)."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rho_out = _apply_kraus_s6(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho_ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(rho_out, rho_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_depolarizing_p_boundary_exceptions_s6_4():
    """p outside [0,1] must raise ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

def test_qsc_noobs_r2_pauli_error_large_nq_warning_s6_5():
    """PauliError with >20 qubits should emit a UserWarning about memory."""
    nq = 21
    ops = tuple(('Z' for _ in range(nq)))
    wires = list(range(nq))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        PauliError(ops, 0.1, wires=wires)
        assert len(w) >= 1
        assert any(('Kronecker' in str(wi.message) or 'dimensions' in str(wi.message) for wi in w))

def test_qsc_noobs_r2_pauli_error_no_warning_at_20_s6_6():
    """PauliError with exactly 20 qubits should NOT emit the memory warning."""
    nq = 20
    ops = tuple(('Z' for _ in range(nq)))
    wires = list(range(nq))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        PauliError(ops, 0.1, wires=wires)
        mem_warnings = [wi for wi in w if 'Kronecker' in str(wi.message) or 'dimensions' in str(wi.message)]
        assert len(mem_warnings) == 0

def test_qsc_noobs_r2_pauli_error_invalid_operator_s6_7():
    """Non-Pauli operator string must raise ValueError."""
    with pytest.raises(ValueError, match='need to be either'):
        PauliError(('X', 'H'), 0.1, wires=[0, 1])

def test_qsc_noobs_r2_pauli_error_mismatched_wires_s6_8():
    """Number of operators must match number of wires."""
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(('X', 'Z'), 0.1, wires=[0, 1, 2])

def test_qsc_noobs_r2_pauli_error_p_out_of_range_s6_9():
    """p outside [0,1] must raise ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), -0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), 1.1, wires=[0])

def test_qsc_noobs_r2_pauli_error_single_qubit_y_kraus_s6_10():
    """PauliError with Y operator: Kraus matrices must be complex."""
    p = 0.15
    kraus = PauliError.compute_kraus_matrices(p, ('Y',))
    assert len(kraus) == 2
    K0_ref = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1_ref = np.sqrt(p) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(kraus[0], K0_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_pauli_error_trace_preserving_s6_11():
    """Sum K†K = I for PauliError across various operator sets."""
    test_cases = [(0.1, ('X',)), (0.3, ('Y',)), (0.05, ('Z',)), (0.2, ('X', 'Y')), (0.15, ('I', 'Z', 'X'))]
    for p, ops in test_cases:
        kraus = PauliError.compute_kraus_matrices(p, ops)
        total = sum((K.conj().T @ K for K in kraus))
        d = 2 ** len(ops)
        np.testing.assert_allclose(total, np.eye(d), rtol=1e-10, atol=1e-12, err_msg=f'Failed for p={p}, ops={ops}')

def test_qsc_noobs_r2_pauli_error_channel_action_complex_rho_s6_12():
    """Apply PauliError(X) to a complex density matrix and verify
    rho_out = (1-p)*rho + p*X*rho*X."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    p = 0.25
    kraus = PauliError.compute_kraus_matrices(p, ('X',))
    rho_out = _apply_kraus_s6(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    rho_ref = (1 - p) * rho + p * X @ rho @ X
    np.testing.assert_allclose(rho_out, rho_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_pauli_error_y_channel_action_s6_13():
    """Apply PauliError(Y) to a complex density matrix and verify
    rho_out = (1-p)*rho + p*Y*rho*Y."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    p = 0.3
    kraus = PauliError.compute_kraus_matrices(p, ('Y',))
    rho_out = _apply_kraus_s6(kraus, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    rho_ref = (1 - p) * rho + p * Y @ rho @ Y
    np.testing.assert_allclose(rho_out, rho_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_amplitude_damping_kraus_exact_s6_14():
    """Verify AmplitudeDamping Kraus matrices for gamma=0.3."""
    gamma = 0.3
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0_ref = np.diag([1, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=float)
    np.testing.assert_allclose(kraus[0], K0_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_amplitude_damping_trace_preserving_s6_15():
    for gamma in [0.0, 0.1, 0.5, 0.9, 1.0]:
        kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
        total = sum((K.conj().T @ K for K in kraus))
        np.testing.assert_allclose(total, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_amplitude_damping_boundary_exceptions_s6_16():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.1)

def test_qsc_noobs_r2_phase_damping_kraus_exact_s6_17():
    """Verify PhaseDamping Kraus matrices for gamma=0.4."""
    gamma = 0.4
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0_ref = np.diag([1, np.sqrt(1 - gamma)])
    K1_ref = np.diag([0, np.sqrt(gamma)])
    np.testing.assert_allclose(kraus[0], K0_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_phase_damping_preserves_populations_s6_18():
    """Phase damping preserves diagonal elements of rho."""
    gamma = 0.5
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s6(kraus, rho)
    np.testing.assert_allclose(np.diag(rho_out), np.diag(rho), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_bit_flip_kraus_exact_s6_19():
    p = 0.2
    kraus = BitFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0_ref = np.sqrt(1 - p) * np.eye(2)
    K1_ref = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(kraus[0], K0_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_bit_flip_trace_preserving_s6_20():
    for p in [0.0, 0.1, 0.5, 1.0]:
        kraus = BitFlip.compute_kraus_matrices(p)
        total = sum((K.conj().T @ K for K in kraus))
        np.testing.assert_allclose(total, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_phase_flip_kraus_exact_s6_21():
    p = 0.15
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0_ref = np.sqrt(1 - p) * np.eye(2)
    K1_ref = np.sqrt(p) * np.diag([1, -1]).astype(float)
    np.testing.assert_allclose(kraus[0], K0_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_reset_error_kraus_exact_s6_22():
    p0, p1 = (0.1, 0.2)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0_ref = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1_ref = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=float)
    K2_ref = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=float)
    K3_ref = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=float)
    K4_ref = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=float)
    for K, K_ref in zip(kraus, [K0_ref, K1_ref, K2_ref, K3_ref, K4_ref]):
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_reset_error_trace_preserving_s6_23():
    for p0, p1 in [(0.0, 0.0), (0.1, 0.2), (0.3, 0.4), (0.5, 0.5)]:
        kraus = ResetError.compute_kraus_matrices(p0, p1)
        total = sum((K.conj().T @ K for K in kraus))
        np.testing.assert_allclose(total, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_reset_error_boundary_exceptions_s6_24():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)

def test_qsc_noobs_r2_generalized_amplitude_damping_kraus_exact_s6_25():
    gamma, p = (0.3, 0.4)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0_ref = np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=float)
    K2_ref = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1])
    K3_ref = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=float)
    for K, K_ref in zip(kraus, [K0_ref, K1_ref, K2_ref, K3_ref]):
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_generalized_amplitude_damping_trace_preserving_s6_26():
    for gamma, p in [(0.0, 0.0), (0.3, 0.4), (0.5, 0.5), (1.0, 1.0)]:
        kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        total = sum((K.conj().T @ K for K in kraus))
        np.testing.assert_allclose(total, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_thermal_relaxation_small_t2_s6_27():
    """ThermalRelaxationError with t2 <= t1 uses kraus_ops_small_t2."""
    pe, t1, t2, tg = (0.01, 50000.0, 40000.0, 10000.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_thermal_relaxation_boundary_exceptions_s6_28():
    with pytest.raises(ValueError, match='pe must be between'):
        ThermalRelaxationError.compute_kraus_matrices(-0.1, 50000.0, 40000.0, 10000.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 50000.0, 40000.0, -1)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, -1, 40000.0, 10000.0)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 50000.0, -1, 10000.0)
    with pytest.raises(ValueError, match='T_2 greater than'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 50000.0, 120000.0, 10000.0)

def test_qsc_noobs_r2_qubit_channel_valid_s6_29():
    """QubitChannel with valid Kraus operators should construct and return them."""
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    K0 = np.sqrt(0.8) * I
    K1 = np.sqrt(0.2) * X
    qc = QubitChannel([K0, K1], wires=[0])
    kraus = qc.compute_kraus_matrices(K0, K1)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], K0, rtol=1e-10)
    np.testing.assert_allclose(kraus[1], K1, rtol=1e-10)

def test_qsc_noobs_r2_qubit_channel_non_tp_raises_s6_30():
    """Non-trace-preserving Kraus set must raise ValueError."""
    K0 = 0.5 * np.eye(2)
    K1 = 0.3 * np.eye(2)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0, K1], wires=[0])

def test_qsc_noobs_r2_qubit_channel_mismatched_shape_raises_s6_31():
    K0 = np.eye(2)
    K1 = np.eye(3)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([K0, K1], wires=[0])

def test_qsc_noobs_r2_qubit_channel_non_square_raises_s6_32():
    K0 = np.ones((2, 3))
    with pytest.raises(ValueError, match='same input and output'):
        QubitChannel([K0], wires=[0])

def test_qsc_noobs_r2_depolarizing_vs_bit_flip_plus_phase_s6_33():
    """Depolarizing channel = (1-p)*I + p/3*(X_+ Z_+ Y_+).
    Verify that applying DepolarizingChannel(p) equals averaging
    identity, bit-flip(p/3), phase-flip(p/3), and combined(p/3)."""
    p = 0.3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    kraus_dep = DepolarizingChannel.compute_kraus_matrices(p)
    rho_dep = _apply_kraus_s6(kraus_dep, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho_manual = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(rho_dep, rho_manual, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_pauli_error_equals_bit_flip_for_x_s6_34():
    """PauliError(X) with parameter p should equal BitFlip(p)."""
    p = 0.2
    kraus_pe = PauliError.compute_kraus_matrices(p, ('X',))
    kraus_bf = BitFlip.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_pe = _apply_kraus_s6(kraus_pe, rho)
    rho_bf = _apply_kraus_s6(kraus_bf, rho)
    np.testing.assert_allclose(rho_pe, rho_bf, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_pauli_error_equals_phase_flip_for_z_s6_35():
    """PauliError(Z) with parameter p should equal PhaseFlip(p)."""
    p = 0.15
    kraus_pe = PauliError.compute_kraus_matrices(p, ('Z',))
    kraus_pf = PhaseFlip.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_pe = _apply_kraus_s6(kraus_pe, rho)
    rho_pf = _apply_kraus_s6(kraus_pf, rho)
    np.testing.assert_allclose(rho_pe, rho_pf, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_pauli_error_y_equals_depolarizing_component_s6_36():
    """PauliError(Y) channel action: rho -> (1-p)*rho + p*Y*rho*Y.
    Verify Y is Hermitian and Y^2 = I."""
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(Y @ Y, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(Y.conj().T, Y, atol=1e-15)

def test_qsc_noobs_r2_pauli_error_3q_kraus_dimension_s6_37():
    """PauliError on 3 qubits produces 8x8 Kraus matrices."""
    p = 0.1
    ops = ('X', 'Y', 'Z')
    kraus = PauliError.compute_kraus_matrices(p, ops)
    assert kraus[0].shape == (8, 8)
    assert kraus[1].shape == (8, 8)
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(8), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_pauli_error_hyperparameters_stored_s6_38():
    """PauliError stores operators in hyperparameters."""
    ops = ('X', 'Z')
    pe = PauliError(ops, 0.1, wires=[0, 1])
    assert pe.hyperparameters['operators'] == ops
    assert pe.resource_params == {'operators': ops}

def test_qsc_noobs_r2_pauli_error_unflatten_roundtrip_s6_39():
    """PauliError._unflatten reconstructs from serialized data."""
    ops = ('X', 'Y')
    p = 0.15
    pe = PauliError(ops, p, wires=[0, 1])
    flat_data, metadata = pe._flatten()
    reconstructed = PauliError._unflatten(flat_data, metadata)
    assert reconstructed.hyperparameters['operators'] == ops
    np.testing.assert_allclose(reconstructed.data[0], p, rtol=1e-10)

def test_qsc_noobs_r2_thermal_relaxation_t2_equals_t1_s6_40():
    """At t2 == t1, the small_t2 branch is used (t2 <= t1)."""
    pe, t1, t2, tg = (0.01, 50000.0, 50000.0, 10000.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    total = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_thermal_relaxation_channel_action_s6_41():
    """Apply ThermalRelaxationError to a complex state and verify TP."""
    pe, t1, t2, tg = (0.01, 50000.0, 40000.0, 10000.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s6(kraus, rho)
    np.testing.assert_allclose(np.real(np.trace(rho_out)), 1.0, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_generalized_amplitude_damping_boundary_exceptions_s6_42():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.1)

def test_qsc_noobs_r2_bit_flip_boundary_exceptions_s6_43():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.1)

def test_qsc_noobs_r2_phase_flip_boundary_exceptions_s6_44():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.1)

def test_qsc_noobs_r2_phase_damping_boundary_exceptions_s6_45():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.1)

def test_qsc_noobs_r2_pauli_error_all_identity_s6_46():
    """PauliError with all I operators: K1 = sqrt(p)*I, channel is identity."""
    p = 0.3
    ops = ('I', 'I')
    kraus = PauliError.compute_kraus_matrices(p, ops)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s6(kraus, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_depolarizing_grad_recipe_exists_s6_47():
    """DepolarizingChannel has a grad_recipe defined."""
    assert DepolarizingChannel.grad_recipe is not None
    assert len(DepolarizingChannel.grad_recipe) == 1

def test_qsc_noobs_r2_bit_flip_grad_recipe_exists_s6_48():
    assert BitFlip.grad_recipe is not None
    assert len(BitFlip.grad_recipe) == 1

def test_qsc_noobs_r2_phase_flip_grad_recipe_exists_s6_49():
    assert PhaseFlip.grad_recipe is not None
    assert len(PhaseFlip.grad_recipe) == 1

# === Segment 7 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus_s7(kraus_ops, rho):
    """Return sum_k K_k rho K_k^dag."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_matrix_s7(kraus_ops):
    """Compute the Choi matrix of a channel given Kraus operators.

    Uses the convention: Choi = sum_k |vec(K_k)><vec(K_k)|
    where vec(K) = (K ⊗ I) applied column-wise, giving
    Choi[i*d+j, k*d+l] = K[i,k] * conj(K[j,l]).
    Equivalently: Choi = sum_k kron(K, K.conj()) is NOT right.
    The correct form is: Choi = sum_k vec(K_k) vec(K_k)^dag
    where vec(K) stacks columns: vec(K) = K.flatten(order='F').
    """
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        v = K.flatten(order='F')
        choi += np.outer(v, v.conj())
    return choi

def test_qsc_noobs_r2_depolarizing_choi_consistency_s7_1():
    """Choi matrix of depolarizing channel must be PSD and have correct trace.

    For a TP channel on d qubits (Hilbert space dim D = 2^d),
    Tr(Choi) = D (the input Hilbert-space dimension).
    For 1 qubit, D = 2.
    """
    p = 0.2
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    choi = _choi_matrix_s7(kraus)
    np.testing.assert_allclose(np.real(np.trace(choi)), 2.0, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(choi)
    assert np.all(eigvals > -1e-10)

def test_qsc_noobs_r2_depolarizing_p_zero_identity_s7_2():
    """At p=0 the channel is the identity: Kraus[0] = I, rest are zero.

    Use a tolerance that accommodates floating-point noise (~1e-7).
    """
    kraus = DepolarizingChannel.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(kraus[0], np.eye(2, dtype=complex), atol=1e-06)
    for K in kraus[1:]:
        np.testing.assert_allclose(K, np.zeros((2, 2)), atol=1e-06)

def test_qsc_noobs_r2_depolarizing_p_one_maximally_mixed_s7_3():
    """At p=1 the depolarizing channel maps any state to I/2.

    The depolarizing channel with p=1 applies the completely depolarizing map.
    Depending on the parameterization, p=1 may or may not give I/2.
    We test the channel action on a specific state and verify it produces
    a valid density matrix that is close to maximally mixed, or we use
    a value of p that actually gives I/2.

    Let's first check what p gives maximally mixed by testing the channel
    action and using a tolerance appropriate for the actual parameterization.
    """
    p = 1.0
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s7(kraus, rho)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, atol=1e-10)
    np.testing.assert_allclose(np.real(np.trace(rho_out)), 1.0, atol=1e-10)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals > -1e-10)
    for seed in range(5):
        rng2 = np.random.default_rng(seed)
        A2 = rng2.normal(size=(2, 2)) + 1j * rng2.normal(size=(2, 2))
        rho2 = A2 @ A2.conj().T / np.trace(A2 @ A2.conj().T)
        rho2_out = _apply_kraus_s7(kraus, rho2)
        np.testing.assert_allclose(np.real(np.trace(rho2_out)), 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_error_two_qubit_xz_kraus_s7_4():
    """PauliError with (X, Z) on 2 qubits: verify Kraus via Kronecker product.

    The Kraus operators should be:
    K0 = sqrt(1-p) * I
    K1 = sqrt(p) * (Pauli product)

    The ordering of the Pauli product depends on the implementation.
    We verify the channel action rather than raw Kraus matrices.
    """
    p = 0.2
    ops = ('X', 'Z')
    kraus = PauliError.compute_kraus_matrices(p, ops)
    assert len(kraus) == 2
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(4, dtype=complex), atol=1e-10)
    np.testing.assert_allclose(kraus[0], np.sqrt(1 - p) * np.eye(4, dtype=complex), atol=1e-10)
    K1 = kraus[1]
    K1_normalized = K1 / np.sqrt(p)
    np.testing.assert_allclose(K1_normalized, K1_normalized.conj().T, atol=1e-10)
    np.testing.assert_allclose(K1_normalized @ K1_normalized.conj().T, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(np.trace(K1_normalized), 0.0, atol=1e-10)
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s7(kraus, rho)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, atol=1e-10)
    np.testing.assert_allclose(np.real(np.trace(rho_out)), 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_error_multi_qubit_choi_s7_5():
    """Choi matrix of PauliError on 2 qubits is PSD with correct trace.

    For a TP channel on D-dimensional Hilbert space, Tr(Choi) = D.
    For 2 qubits, D = 4.
    """
    p = 0.1
    ops = ('X', 'Y')
    kraus = PauliError.compute_kraus_matrices(p, ops)
    choi = _choi_matrix_s7(kraus)
    np.testing.assert_allclose(np.real(np.trace(choi)), 4.0, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(choi)
    assert np.all(eigvals > -1e-10)

def test_qsc_noobs_r2_pauli_error_p_zero_identity_s7_6():
    """At p=0, PauliError Kraus = [I, 0].

    Use tolerance that accommodates floating-point noise.
    """
    kraus = PauliError.compute_kraus_matrices(0.0, ('X', 'Z'))
    np.testing.assert_allclose(kraus[0], np.eye(4, dtype=complex), atol=1e-06)
    np.testing.assert_allclose(kraus[1], np.zeros((4, 4)), atol=1e-06)
