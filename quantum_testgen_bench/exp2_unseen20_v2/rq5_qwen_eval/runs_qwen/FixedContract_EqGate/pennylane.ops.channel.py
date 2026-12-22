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
    """Apply Kraus operators to density matrix: sum_i K_i rho K_i^dagger."""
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

def test_fceg_r1_amplitude_damping_action_s5_1():
    """[I2]+[O1] AmplitudeDamping Kraus action on complex rho matches textbook formula."""
    gamma = 0.3
    rho = _complex_rho_2x2(seed=42)
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    out = _apply_kraus(kraus, rho)
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    ref = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)

def test_fceg_r1_depolarizing_channel_action_s5_2():
    """[I2]+[O1] DepolarizingChannel on complex rho: verify exact matrix output."""
    p = 0.25
    rho = _complex_rho_2x2(seed=42)
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)

def test_fceg_r1_phase_damping_preserves_populations_s5_3():
    """[I2]+[O1] PhaseDamping preserves diagonal elements, damps off-diagonal."""
    gamma = 0.4
    rho = _complex_rho_2x2(seed=42)
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.diag(out), np.diag(rho), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 1], rho[0, 1] * np.sqrt(1 - gamma), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 0], rho[1, 0] * np.sqrt(1 - gamma), rtol=1e-06, atol=1e-07)

def test_fceg_r1_bitflip_phaseflip_action_s5_4():
    """[I2]+[O1] BitFlip and PhaseFlip on complex rho match textbook formulas."""
    p = 0.15
    rho = _complex_rho_2x2(seed=42)
    kraus_bf = BitFlip.compute_kraus_matrices(p)
    out_bf = _apply_kraus(kraus_bf, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    ref_bf = (1 - p) * rho + p * X @ rho @ X
    np.testing.assert_allclose(out_bf, ref_bf, rtol=1e-06, atol=1e-07)
    kraus_pf = PhaseFlip.compute_kraus_matrices(p)
    out_pf = _apply_kraus(kraus_pf, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref_pf = (1 - p) * rho + p * Z @ rho @ Z
    np.testing.assert_allclose(out_pf, ref_pf, rtol=1e-06, atol=1e-07)

def test_fceg_r1_pauli_error_multiqubit_s5_5():
    """[I2]+[O1] PauliError on 2-qubit complex rho with 'XY' operators."""
    p = 0.1
    rho = _complex_rho_4x4(seed=42)
    kraus = PauliError.compute_kraus_matrices(p, 'XY')
    out = _apply_kraus(kraus, rho)
    I4 = np.eye(4, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    K1_ref = np.sqrt(p) * np.kron(X, Y)
    K0_ref = np.sqrt(1 - p) * I4
    ref = K0_ref @ rho @ K0_ref.conj().T + K1_ref @ rho @ K1_ref.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)

def test_fceg_r1_generalized_amplitude_damping_trace_preservation_s5_6():
    """[I2]+[O1] GeneralizedAmplitudeDamping preserves trace on complex rho."""
    gamma, p = (0.3, 0.7)
    rho = _complex_rho_2x2(seed=42)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)
    K0 = np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]).astype(complex)
    K1 = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=complex)
    K2 = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]).astype(complex)
    K3 = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=complex)
    ref = sum((K @ rho @ K.conj().T for K in [K0, K1, K2, K3]))
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_reset_error_action_s5_7():
    """[I2]+[O1] ResetError on complex rho matches explicit Kraus sum."""
    p0, p1 = (0.2, 0.3)
    rho = _complex_rho_2x2(seed=42)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    out = _apply_kraus(kraus, rho)
    K0 = np.sqrt(1 - p0 - p1) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=complex)
    K3 = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=complex)
    K4 = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=complex)
    ref = sum((K @ rho @ K.conj().T for K in [K0, K1, K2, K3, K4]))
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)

def test_fceg_r1_thermal_relaxation_small_t2_s5_8():
    """[I2]+[O1] ThermalRelaxationError (t2 <= t1 branch) preserves trace."""
    pe, t1, t2, tg = (0.05, 50000.0, 30000.0, 1000.0)
    rho = _complex_rho_2x2(seed=42)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_fceg_r1_thermal_relaxation_large_t2_s5_9():
    """[I2]+[O1] ThermalRelaxationError (t2 > t1 branch) preserves trace and completeness."""
    pe, t1, t2, tg = (0.05, 30000.0, 80000.0, 1000.0)
    pe, t1, t2, tg = (0.05, 30000.0, 50000.0, 1000.0)
    rho = _complex_rho_2x2(seed=42)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_fceg_r1_qubit_channel_custom_kraus_s5_10():
    """[I2]+[O1] QubitChannel with custom Kraus operators applies correctly."""
    p = 0.2
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    rho = _complex_rho_2x2(seed=42)
    kraus = QubitChannel.compute_kraus_matrices(K0, K1)
    out = _apply_kraus(kraus, rho)
    ref = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)

def test_fceg_r1_validation_errors_s5_11():
    """[O4] Verify documented exception contracts for invalid parameters."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(2.0)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.05, -1, 30000.0, 1000.0)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.05, 30000.0, 80000.0, 1000.0)
    with pytest.raises(ValueError, match='need to be either'):
        PauliError(('A', 'B'), 0.1, wires=[0, 1])
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(('X', 'Y'), 0.1, wires=[0])

# === Segment 6 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus_s6(kraus_list, rho):
    """Apply a quantum channel defined by Kraus operators to a density matrix."""
    return sum((K @ rho @ K.conj().T for K in kraus_list))

def test_fceg_r2_amplitude_damping_gamma_boundaries_s6_1():
    """gamma=0 (identity), gamma=1 (reset to |0>), and invalid gamma raises ValueError."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    K0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    out0 = _apply_kraus_s6(K0, rho)
    np.testing.assert_allclose(out0, rho, rtol=1e-06, atol=1e-07)
    K1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    out1 = _apply_kraus_s6(K1, rho)
    target = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(out1, target, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_fceg_r2_phase_damping_preserves_populations_s6_2():
    """PhaseDamping preserves diagonal elements (populations) and damps off-diagonal."""
    gamma = 0.6
    K = PhaseDamping.compute_kraus_matrices(gamma)
    rho = np.array([[0.7, 0.3 * np.exp(1j * np.pi / 4)], [0.3 * np.exp(-1j * np.pi / 4), 0.3]], dtype=complex)
    out = _apply_kraus_s6(K, rho)
    np.testing.assert_allclose(np.diag(out).real, np.diag(rho).real, rtol=1e-06, atol=1e-07)
    expected_off = rho[0, 1] * np.sqrt(1 - gamma)
    np.testing.assert_allclose(out[0, 1], expected_off, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 0], expected_off.conj(), rtol=1e-06, atol=1e-07)

def test_fceg_r2_pauli_error_multiqubit_kraus_completeness_s6_3():
    """PauliError on 2 qubits: verify Kraus completeness and action on product state."""
    ops = ('X', 'Y')
    p = 0.25
    K = PauliError.compute_kraus_matrices(p, ops)
    kraus_sum = sum((K_k.conj().T @ K_k for K_k in K))
    np.testing.assert_allclose(kraus_sum, np.eye(4), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    rho_2q = np.kron(rho, rho)
    out = _apply_kraus_s6(K, rho_2q)
    np.testing.assert_allclose(np.trace(out).real, 1.0, atol=1e-10)
    np.testing.assert_allclose(out, out.conj().T, atol=1e-10)

def test_fceg_r2_reset_error_sum_constraint_s6_4():
    """ResetError enforces p0+p1<=1 and verifies Kraus completeness."""
    p0, p1 = (0.3, 0.4)
    K = ResetError.compute_kraus_matrices(p0, p1)
    kraus_sum = sum((K_k.conj().T @ K_k for K_k in K))
    np.testing.assert_allclose(kraus_sum, np.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.7, 0.5)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.3)

def test_fceg_r2_qubit_channel_non_trace_preserving_raises_s6_5():
    """QubitChannel raises ValueError for non-trace-preserving Kraus set."""
    K_bad = [np.array([[0.5, 0], [0, 0.5]], dtype=complex)]
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel(K_bad, wires=0)
    K_rect = [np.ones((2, 3), dtype=complex)]
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        QubitChannel(K_rect, wires=0)
    K_mismatch = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel(K_mismatch, wires=0)

def test_fceg_r2_thermal_relaxation_error_constraints_s6_6():
    """ThermalRelaxationError validates t1>0, t2>0, t2<=2*t1, pe in [0,1], tg>=0."""
    with pytest.raises(ValueError, match='T_1'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, -1.0, 0.5, 10.0)
    with pytest.raises(ValueError, match='T_2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, -0.5, 10.0)
    with pytest.raises(ValueError, match='T_2 greater than'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 3.0, 10.0)
    with pytest.raises(ValueError, match='pe must be between'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 0.5, 10.0)
    with pytest.raises(ValueError, match='gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, -5.0)
    K = ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, 40000.0, 20000.0)
    kraus_sum = sum((K_k.conj().T @ K_k for K_k in K))
    np.testing.assert_allclose(kraus_sum, np.eye(2), rtol=1e-05, atol=1e-06)

def test_fceg_r2_generalized_amplitude_damping_boundary_s6_7():
    """GeneralizedAmplitudeDamping: gamma=0,p=0 gives identity; gamma=1,p=1 gives |1><1|."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    K = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.0)
    out = _apply_kraus_s6(K, rho)
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)
    K = GeneralizedAmplitudeDamping.compute_kraus_matrices(1.0, 1.0)
    out = _apply_kraus_s6(K, rho)
    target = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(out, target, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)
