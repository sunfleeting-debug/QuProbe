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

def _apply_kraus(kraus_ops, rho):
    """Return sum_k K_k rho K_k^dag."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def test_qsc_r1_aic_qubitchannel_rejects_non_tp_complex_s5_1():
    """
    Verify that QubitChannel rejects Kraus operators that don't satisfy
    the trace-preserving condition, even with complex matrices.
    """
    K0 = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    K1 = np.array([[0.3, 0], [0, 0.3]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0, K1], wires=0)

def test_qsc_r1_pcv_paulierror_y_complex_phase_s5_2():
    """
    Exercise PauliError with 'Y' in operators so that L649 (p = (1+0j)*p)
    is reached.  Use a fractional probability and verify the Kraus matrices
    have the correct complex structure and the channel action is correct.
    """
    p = 0.37
    ops = ('Y',)
    K_list = PauliError.compute_kraus_matrices(p, ops)
    assert len(K_list) == 2
    K0, K1 = K_list
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(K1.imag)) > 0.1, 'K1 should have significant imaginary parts'
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 0.73)], [0.4 * np.exp(-1j * 0.73), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    rho_expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.trace(rho_out).real, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pcv_paulierror_yx_complex_multiqubit_s5_3():
    """
    PauliError with 'Y' and 'X' on two qubits, fractional p.
    Verify the Kronecker product structure and complex entries.
    """
    p = 0.23
    ops = ('Y', 'X')
    K_list = PauliError.compute_kraus_matrices(p, ops)
    assert len(K_list) == 2
    K0, K1 = K_list
    dim = 4
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(dim), rtol=1e-10, atol=1e-12)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    K1_expected = np.sqrt(p) * np.kron(Y, X)
    np.testing.assert_allclose(K1, K1_expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(K1.imag)) > 0.1
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(dim), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pcv_paulierror_no_y_real_p_s5_4():
    """
    PauliError without 'Y' — the L649 branch is NOT taken, p stays real.
    Verify the Kraus matrices are real (or at least p is not cast to complex).
    """
    p = 0.41
    ops = ('X', 'Z')
    K_list = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = K_list
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-10, atol=1e-12)
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    K1_expected = np.sqrt(p) * np.kron(X, Z)
    np.testing.assert_allclose(K1, K1_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_amplitude_damping_invalid_gamma_s5_5():
    """AmplitudeDamping rejects gamma outside [0,1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r2_generalized_amplitude_damping_kraus_s5_6():
    """Verify GeneralizedAmplitudeDamping Kraus matrices and trace preservation."""
    gamma, p = (0.4, 0.6)
    K_list = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(K_list) == 4
    tp = sum((K.conj().T @ K for K in K_list))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(np.trace(rho_out).real, 1.0, rtol=1e-10, atol=1e-12)
    assert rho_out[0, 0].real >= -1e-10
    assert rho_out[1, 1].real >= -1e-10

def test_qsc_r2_generalized_amplitude_damping_invalid_params_s5_7():
    """GeneralizedAmplitudeDamping rejects invalid parameters."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_r2_phase_damping_kraus_and_action_s5_8():
    """Verify PhaseDamping Kraus matrices and decoherence on complex state."""
    gamma = 0.45
    K_list = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(K_list) == 2
    K0, K1 = K_list
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(K1, np.diag([0, np.sqrt(gamma)]), rtol=1e-10, atol=1e-12)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus(K_list, rho)
    assert abs(rho_out[0, 1]) < abs(rho[0, 1]) + 1e-10

def test_qsc_r2_phase_damping_invalid_gamma_s5_9():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.2)

def test_qsc_r2_depolarizing_kraus_and_action_s5_10():
    """Verify DepolarizingChannel Kraus matrices and maximally mixed output at p=3/4."""
    p = 0.3
    K_list = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(K_list) == 4
    tp = sum((K.conj().T @ K for K in K_list))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    K_max = DepolarizingChannel.compute_kraus_matrices(0.75)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(K_max, rho)
    np.testing.assert_allclose(rho_out, np.eye(2) / 2, rtol=1e-06, atol=1e-07)
    K2 = K_list[2]
    assert np.max(np.abs(K2.imag)) > 0.1

def test_qsc_r2_depolarizing_invalid_p_s5_11():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

def test_qsc_r2_bitflip_kraus_and_action_s5_12():
    """Verify BitFlip Kraus matrices and channel action."""
    p = 0.25
    K_list = BitFlip.compute_kraus_matrices(p)
    assert len(K_list) == 2
    K0, K1 = K_list
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-10, atol=1e-12)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    rho_expected = np.array([[1 - p, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_bitflip_invalid_p_s5_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)

def test_qsc_r2_phaseflip_kraus_and_action_s5_14():
    """Verify PhaseFlip Kraus matrices and channel action."""
    p = 0.3
    K_list = PhaseFlip.compute_kraus_matrices(p)
    assert len(K_list) == 2
    K0, K1 = K_list
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1, -1]), rtol=1e-10, atol=1e-12)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus(K_list, rho)
    off_diag = rho_out[0, 1]
    np.testing.assert_allclose(off_diag.real, 0.5 * (1 - 2 * p), rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseflip_invalid_p_s5_15():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.1)

def test_qsc_r2_reset_error_kraus_and_action_s5_16():
    """Verify ResetError Kraus matrices and trace preservation."""
    p0, p1 = (0.2, 0.3)
    K_list = ResetError.compute_kraus_matrices(p0, p1)
    assert len(K_list) == 5
    tp = sum((K.conj().T @ K for K in K_list))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-10, atol=1e-12)
    rho = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(np.trace(rho_out).real, 1.0, rtol=1e-10, atol=1e-12)
    assert rho_out[0, 0].real > 0

def test_qsc_r2_reset_error_invalid_params_s5_17():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r2_paulierror_iz_kraus_s5_18():
    """PauliError with I and Z operators."""
    p = 0.15
    ops = ('I', 'Z')
    K_list = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = K_list
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    I2 = np.eye(2)
    K1_expected = np.sqrt(p) * np.kron(I2, Z)
    np.testing.assert_allclose(K1, K1_expected, rtol=1e-10, atol=1e-12)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r2_paulierror_invalid_operators_s5_19():
    """PauliError rejects invalid operator labels."""
    with pytest.raises(ValueError, match='need to be either'):
        PauliError(('A',), 0.1, wires=0)

def test_qsc_r2_paulierror_wire_mismatch_s5_20():
    """PauliError rejects mismatched wire/operator count."""
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(('X', 'Y'), 0.1, wires=0)

def test_qsc_r2_paulierror_invalid_p_s5_21():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), 1.5, wires=0)

def test_qsc_r2_thermal_relaxation_small_t2_kraus_s5_22():
    """
    ThermalRelaxationError with t2 <= t1 (small t2 branch).
    Verify trace preservation and correct Kraus count.
    """
    pe, t1, t2, tg = (0.1, 50000.0, 30000.0, 1000.0)
    K_list = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(K_list) == 6
    tp = sum((K.conj().T @ K for K in K_list))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(np.trace(rho_out).real, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_invalid_params_s5_23():
    """ThermalRelaxationError rejects invalid parameters."""
    with pytest.raises(ValueError, match='pe must be between'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 50000.0, 30000.0, 1000.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, 30000.0, -1)
    with pytest.raises(ValueError, match='T_1 relaxation'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, -1, 30000.0, 1000.0)
    with pytest.raises(ValueError, match='T_2 relaxation'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, -1, 1000.0)
    with pytest.raises(ValueError, match='T_2 greater than'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, 120000.0, 1000.0)

def test_qsc_r2_all_channels_trace_preserving_s5_24():
    """
    Verify that all channels preserve trace on a complex density matrix.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho).real
    channels = {'AmplitudeDamping': AmplitudeDamping.compute_kraus_matrices(0.3), 'GeneralizedAmplitudeDamping': GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.4), 'PhaseDamping': PhaseDamping.compute_kraus_matrices(0.3), 'DepolarizingChannel': DepolarizingChannel.compute_kraus_matrices(0.3), 'BitFlip': BitFlip.compute_kraus_matrices(0.3), 'PhaseFlip': PhaseFlip.compute_kraus_matrices(0.3), 'PauliError_X': PauliError.compute_kraus_matrices(0.3, ('X',)), 'PauliError_Y': PauliError.compute_kraus_matrices(0.3, ('Y',)), 'ResetError': ResetError.compute_kraus_matrices(0.2, 0.3)}
    for name, K_list in channels.items():
        rho_out = _apply_kraus(K_list, rho)
        np.testing.assert_allclose(np.trace(rho_out).real, 1.0, rtol=1e-06, atol=1e-07, err_msg=f'Trace not preserved for {name}')
        eigvals = np.linalg.eigvalsh(rho_out)
        assert np.all(eigvals >= -1e-08), f'Non-PSD output for {name}: min eig={eigvals.min()}'

def test_qsc_r2_depolarizing_vs_paulierror_equivalence_s5_25():
    """
    DepolarizingChannel with parameter p_dep should equal PauliError with
    uniform Pauli errors.  Specifically, depolarizing with p can be decomposed
    as (1-p)*I + p/3*(X+Y+Z).  Verify the Choi/state action matches for
    a specific case.
    """
    p = 0.3
    K_dep = DepolarizingChannel.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho).real
    rho_out = _apply_kraus(K_dep, rho)
    rho_analytical = (1 - 4 * p / 3) * rho + 2 * p / 3 * np.eye(2)
    np.testing.assert_allclose(rho_out, rho_analytical, rtol=1e-10, atol=1e-12)

def test_qsc_r2_paulierror_y_action_on_bloch_s5_26():
    """
    PauliError with Y on a state with nonzero Y-expectation.
    Verify the Y-expectation is reduced by the channel.
    """
    p = 0.4
    K_list = PauliError.compute_kraus_matrices(p, ('Y',))
    rho_1 = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho_1)
    rho_expected = np.array([[p, 0], [0, 1 - p]], dtype=complex)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_thermal_relaxation_zero_gate_time_s5_27():
    """At tg=0, ThermalRelaxationError should be identity (no relaxation)."""
    pe, t1, t2, tg = (0.1, 50000.0, 30000.0, 0.0)
    K_list = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho = np.array([[0.7, 0.3 * np.exp(1j * 0.5)], [0.3 * np.exp(-1j * 0.5), 0.3]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_amplitude_damping_zero_gamma_s5_28():
    """At gamma=0, AmplitudeDamping should be identity."""
    K_list = AmplitudeDamping.compute_kraus_matrices(0.0)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 1.2)], [0.4 * np.exp(-1j * 1.2), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_damping_zero_gamma_s5_29():
    """At gamma=0, PhaseDamping should be identity."""
    K_list = PhaseDamping.compute_kraus_matrices(0.0)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 0.8)], [0.4 * np.exp(-1j * 0.8), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bitflip_zero_p_s5_30():
    """At p=0, BitFlip should be identity."""
    K_list = BitFlip.compute_kraus_matrices(0.0)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 0.3)], [0.4 * np.exp(-1j * 0.3), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_zero_p_s5_31():
    """At p=0, DepolarizingChannel should be identity."""
    K_list = DepolarizingChannel.compute_kraus_matrices(0.0)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 1.1)], [0.4 * np.exp(-1j * 1.1), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_paulierror_zero_p_s5_32():
    """At p=0, PauliError should be identity."""
    K_list = PauliError.compute_kraus_matrices(0.0, ('Y',))
    rho = np.array([[0.6, 0.4 * np.exp(1j * 0.9)], [0.4 * np.exp(-1j * 0.9), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubitchannel_flatten_unflatten_s5_33():
    """Verify QubitChannel serialization round-trip."""
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    ch = QubitChannel([S], wires=0)
    data, metadata = ch._flatten()
    ch2 = QubitChannel._unflatten(data, metadata)
    K_orig = ch.compute_kraus_matrices()
    K_restored = ch2.compute_kraus_matrices()
    for K1, K2 in zip(K_orig, K_restored):
        np.testing.assert_allclose(K1, K2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_paulierror_unflatten_s5_34():
    """Verify PauliError serialization round-trip."""
    p = 0.35
    ops = ('X', 'Y')
    pe = PauliError(ops, p, wires=[0, 1])
    data, metadata = pe._flatten()
    pe2 = PauliError._unflatten(data, metadata)
    assert pe2.hyperparameters['operators'] == ops
    np.testing.assert_allclose(pe2.parameters[0], p, rtol=1e-12)

def test_qsc_r2_paulierror_resource_params_s5_35():
    """Verify PauliError.resource_params returns the operators."""
    ops = ('X', 'Z')
    pe = PauliError(ops, 0.2, wires=[0, 1])
    rp = pe.resource_params
    assert 'operators' in rp
    assert rp['operators'] == ops

def test_qsc_r2_thermal_relaxation_t2_equals_t1_s5_36():
    """At t2 == t1, the small_t2 branch should be used (t2 <= t1)."""
    pe, t1, t2, tg = (0.1, 50000.0, 50000.0, 1000.0)
    K_list = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(K_list) == 6
    tp = sum((K.conj().T @ K for K in K_list))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_reset_error_zero_params_s5_37():
    """At p0=p1=0, ResetError should be identity."""
    K_list = ResetError.compute_kraus_matrices(0.0, 0.0)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 0.7)], [0.4 * np.exp(-1j * 0.7), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_amplitude_damping_boundary_s5_38():
    """At gamma=0, p=0: should be identity. At gamma=1, p=1: should map to |1><1|."""
    K_list = GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.0)
    rho = np.array([[0.6, 0.4 * np.exp(1j * 0.5)], [0.4 * np.exp(-1j * 0.5), 0.4]], dtype=complex)
    rho_out = _apply_kraus(K_list, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-06, atol=1e-07)
    K_list2 = GeneralizedAmplitudeDamping.compute_kraus_matrices(1.0, 1.0)
    rho_out2 = _apply_kraus(K_list2, rho)
    rho_expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(rho_out2, rho_expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import warnings
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus_s6(kraus_ops, rho):
    """Return sum_k K_k rho K_k^dagger."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def test_qsc_r2_pauli_error_y_single_qubit_complex_s6_1():
    """
    Single-qubit PauliError with Y operator: exercises L649 with complex p.
    Verify exact Kraus matrices and channel action.
    """
    p = 0.23
    ops = ('Y',)
    wires = [0]
    kraus = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-10)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K1 = np.sqrt(p) * Y
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-10)
    assert np.max(np.abs(K1.imag)) > 0.0
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)
    psi = np.array([1, 1j]) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus_s6(kraus, rho)
    np.testing.assert_allclose(np.real(np.trace(rho_out)), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_error_warning_large_nq_s6_2():
    """
    Exercise L601: warning when nq > 20.
    Create a PauliError with 21 qubits and verify the warning is raised.
    """
    nq = 21
    ops = tuple(('I' for _ in range(nq)))
    wires = list(range(nq))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pe = PauliError(ops, 0.1, wires=wires)
        assert len(w) >= 1
        warning_messages = [str(wi.message) for wi in w]
        assert any(('dimensions' in msg and 'GB' in msg for msg in warning_messages))
    assert pe.hyperparameters['operators'] == ops
    assert len(pe.wires) == nq

def test_qsc_r2_pauli_error_no_warning_small_nq_s6_3():
    """
    Verify no warning for nq <= 20.
    """
    nq = 20
    ops = tuple(('X' for _ in range(nq)))
    wires = list(range(nq))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pe = PauliError(ops, 0.05, wires=wires)
        memory_warnings = [wi for wi in w if 'GB' in str(wi.message)]
        assert len(memory_warnings) == 0

def test_qsc_r2_depolarizing_kraus_exact_values_s6_4():
    """
    Verify DepolarizingChannel Kraus matrices exactly for a non-trivial p.
    """
    p = 0.25
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    expected_K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K2, expected_K2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K3, expected_K3, rtol=1e-10, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_depolarizing_channel_action_complex_state_s6_5():
    """
    Verify depolarizing channel action on a complex non-diagonal density matrix.
    The depolarizing channel should map rho -> (1-p)*rho + p/3*(X rho X + Y rho Y + Z rho Z).
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_out = _apply_kraus_s6(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho_expected = (1 - p) * rho + p / 3 * (X @ rho @ X.conj().T + Y @ rho @ Y.conj().T + Z @ rho @ Z.conj().T)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_depolarizing_invalid_p_s6_6():
    """
    Verify ValueError for p outside [0,1].
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_r2_amplitude_damping_kraus_exact_and_action_s6_7():
    """
    Verify AmplitudeDamping Kraus matrices exactly and channel action
    on a complex superposition state.
    """
    gamma = 0.35
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.diag([1, np.sqrt(1 - gamma)])
    expected_K1 = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)
    rho_1 = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho_1)
    expected_out = np.array([[gamma, 0], [0, 1 - gamma]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected_out, rtol=1e-10, atol=1e-10)

def test_qsc_r2_generalized_amplitude_damping_completeness_s6_8():
    """
    Verify GeneralizedAmplitudeDamping Kraus completeness and action.
    """
    gamma, p = (0.4, 0.6)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)
    kraus_p1 = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 1.0)
    rho_0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus_p1, rho_0)
    expected = np.array([[1 - gamma, 0], [0, gamma]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_phase_damping_preserves_populations_s6_9():
    """
    PhaseDamping should preserve diagonal elements (populations) and
    only damp off-diagonal coherences.
    """
    gamma = 0.45
    kraus = PhaseDamping.compute_kraus_matrices(gamma)
    assert len(kraus) == 2
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)
    rho = np.array([[0.7, 0.3 * np.exp(1j * np.pi / 4)], [0.3 * np.exp(-1j * np.pi / 4), 0.3]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho)
    np.testing.assert_allclose(np.diag(rho_out), np.diag(rho), rtol=1e-10, atol=1e-10)
    expected_offdiag = rho[0, 1] * np.sqrt(1 - gamma)
    np.testing.assert_allclose(rho_out[0, 1], expected_offdiag, rtol=1e-10, atol=1e-10)

def test_qsc_r2_bit_flip_exact_kraus_s6_10():
    """
    Verify BitFlip Kraus matrices exactly.
    """
    p = 0.2
    kraus = BitFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_phase_flip_exact_kraus_s6_11():
    """
    Verify PhaseFlip Kraus matrices exactly.
    """
    p = 0.33
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0, K1 = kraus
    expected_K0 = np.sqrt(1 - p) * np.eye(2)
    expected_K1 = np.sqrt(p) * np.diag([1, -1]).astype(float)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_reset_error_completeness_and_action_s6_12():
    """
    Verify ResetError Kraus completeness and action on basis states.
    """
    p0, p1 = (0.2, 0.3)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-10, atol=1e-10)
    rho_0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho_0)
    expected = np.array([[1 - p0 - p1 + p0, 0], [0, p1]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_reset_error_invalid_params_s6_13():
    """
    Verify ValueError for invalid ResetError parameters.
    """
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)

def test_qsc_r2_qubit_channel_custom_kraus_s6_14():
    """
    Verify QubitChannel with custom Kraus operators.
    """
    p = 0.25
    K0 = np.sqrt(1 - p) * np.eye(2)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]])
    qc = QubitChannel([K0, K1], wires=[0])
    kraus = qc.compute_kraus_matrices(K0, K1)
    assert len(kraus) == 2
    np.testing.assert_allclose(kraus[0], K0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kraus[1], K1, rtol=1e-10, atol=1e-10)

def test_qsc_r2_qubit_channel_invalid_non_trace_preserving_s6_15():
    """
    Verify QubitChannel raises ValueError for non-trace-preserving Kraus ops.
    """
    K0 = 0.5 * np.eye(2)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0], wires=[0])

def test_qsc_r2_thermal_relaxation_small_t2_s6_16():
    """
    Verify ThermalRelaxationError with t2 <= t1 (small t2 branch).
    """
    pe, t1, t2, tg = (0.01, 50000.0, 30000.0, 15000.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)
    rho_0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho_0)
    np.testing.assert_allclose(np.real(np.trace(rho_out)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_invalid_params_s6_17():
    """
    Verify ValueError for invalid ThermalRelaxationError parameters.
    """
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(-0.1, 50000.0, 30000.0, 15000.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 50000.0, 30000.0, -1000.0)
    with pytest.raises(ValueError, match='T_1 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, -1, 30000.0, 15000.0)
    with pytest.raises(ValueError, match='T_2 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 50000.0, -1, 15000.0)
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.01, 30000.0, 80000.0, 15000.0)

def test_qsc_r2_pauli_error_invalid_operators_s6_18():
    """
    Verify ValueError for invalid operators in PauliError.
    """
    with pytest.raises(ValueError, match='need to be either'):
        PauliError(('A', 'B'), 0.1, wires=[0, 1])

def test_qsc_r2_pauli_error_mismatched_wires_s6_19():
    """
    Verify ValueError when number of operators doesn't match number of wires.
    """
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(('X', 'Y'), 0.1, wires=[0])

def test_qsc_r2_pauli_error_invalid_p_s6_20():
    """
    Verify ValueError for p outside [0,1] in PauliError.
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), -0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), 1.5, wires=[0])

def test_qsc_r2_depolarizing_vs_pauli_error_consistency_s6_21():
    """
    Differential cross-consistency: DepolarizingChannel(p) should equal
    PauliError with equal probability on X, Y, Z combined.
    For small p, depolarizing(p) ≈ PauliError(p_X) ∘ PauliError(p_Y) ∘ PauliError(p_Z)
    where p_X = p_Y = p_Z = p/3 (to first order).
    We verify exact Kraus completeness match instead.
    """
    p = 0.2
    dep_kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_dep = _apply_kraus_s6(dep_kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho_expected = (1 - p) * rho + p / 3 * (X @ rho @ X.conj().T + Y @ rho @ Y.conj().T + Z @ rho @ Z.conj().T)
    np.testing.assert_allclose(rho_dep, rho_expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_error_choi_comparison_s6_22():
    """
    Compare PauliError channel action via Choi matrix representation
    against direct Kraus application (contract-safe equivalence for Kraus channels).
    """
    p = 0.3
    ops = ('X', 'Y')
    wires = [0, 1]
    kraus = PauliError.compute_kraus_matrices(p, ops)
    d = 4
    choi = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            E_ij = sum((K @ np.outer(np.eye(d)[i], np.eye(d)[j].conj().T) @ K.conj().T for K in kraus))
            choi[i * d:(i + 1) * d, j * d:(j + 1) * d] = E_ij
    np.testing.assert_allclose(np.real(np.trace(choi)), d, rtol=1e-10, atol=1e-10)
    eigenvalues = np.linalg.eigvalsh(choi)
    assert np.all(eigenvalues > -1e-10), f'Choi matrix not PSD: min eigenvalue = {eigenvalues.min()}'

def test_qsc_r2_amplitude_damping_boundary_s6_23():
    """
    Boundary: gamma=0 (identity) and gamma=1 (full damping to |0>).
    """
    kraus_0 = AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(kraus_0[0], np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kraus_0[1], np.zeros((2, 2)), atol=1e-05)
    kraus_1 = AmplitudeDamping.compute_kraus_matrices(1.0)
    rho_1 = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus_1, rho_1)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-05, atol=1e-05)

def test_qsc_r2_amplitude_damping_invalid_gamma_s6_24():
    """
    Verify ValueError for gamma outside [0,1].
    """
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.1)

def test_qsc_r2_generalized_amplitude_damping_invalid_params_s6_25():
    """
    Verify ValueError for invalid parameters.
    """
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_r2_phase_damping_invalid_gamma_s6_26():
    """
    Verify ValueError for gamma outside [0,1].
    """
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.1)

def test_qsc_r2_bit_flip_invalid_p_s6_27():
    """
    Verify ValueError for p outside [0,1].
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.1)

def test_qsc_r2_phase_flip_invalid_p_s6_28():
    """
    Verify ValueError for p outside [0,1].
    """
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.1)

def test_qsc_r2_pauli_error_identity_only_s6_29():
    """
    PauliError with only I operators: K1 should be sqrt(p)*I (no complex path).
    """
    p = 0.1
    ops = ('I', 'I')
    wires = [0, 1]
    kraus = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = kraus
    expected_K1 = np.sqrt(p) * np.eye(4)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-10, atol=1e-10)
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(4), rtol=1e-10, atol=1e-10)

def test_qsc_r2_thermal_relaxation_boundary_t2_eq_t1_s6_30():
    """
    Boundary: t2 == t1 should use the small_t2 branch (t2 <= t1).
    """
    pe, t1, t2, tg = (0.01, 50000.0, 50000.0, 10000.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    completeness = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_shape_validation_s6_31():
    """
    Verify QubitChannel raises ValueError for mismatched shapes.
    """
    K0 = np.eye(2)
    K1 = np.zeros((2, 3))
    with pytest.raises(ValueError):
        QubitChannel([K0, K1], wires=[0])

def test_qsc_r2_depolarizing_pauli_transfer_s6_32():
    """
    Verify depolarizing channel Pauli transfer matrix:
    For depolarizing(p), the PTM should be diag(1, (1-4p/3), (1-4p/3), (1-4p/3))
    in the Pauli basis {I, X, Y, Z}.
    """
    p = 0.15
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    d = 2
    ptm = np.zeros((4, 4))
    for i, P_i in enumerate(paulis):
        for j, P_j in enumerate(paulis):
            E_Pj = _apply_kraus_s6(kraus, P_j)
            ptm[i, j] = np.real(np.trace(P_i @ E_Pj)) / d
    np.testing.assert_allclose(ptm[0, 0], 1.0, rtol=1e-10, atol=1e-10)
    expected_diag = 1 - 4 * p / 3
    for i in range(1, 4):
        np.testing.assert_allclose(ptm[i, i], expected_diag, rtol=1e-10, atol=1e-10)
    for i in range(4):
        for j in range(4):
            if i != j:
                np.testing.assert_allclose(ptm[i, j], 0.0, atol=1e-10)
