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
    Verify that QubitChannel rejects Kraus operators that are not trace-preserving,
    even when they are complex.
    """
    K0 = np.array([[0.5 + 0.3j, 0.1], [0.2, 0.4 - 0.1j]])
    K1 = np.array([[0.3, 0.1 - 0.2j], [0.1 + 0.1j, 0.5]])
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K0, K1], wires=0)

def test_qsc_r1_pcv_paulierror_y_operator_complex_p_s5_2():
    """
    Exercise PauliError with 'Y' in operators so that the code path
    `p = (1 + 0j) * p` is taken.  Use a fractional probability and verify
    the Kraus matrices have the correct complex structure (Y is imaginary).
    """
    p = 0.37
    ops = ('Y',)
    kraus = PauliError.compute_kraus_matrices(p, ops)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-10, atol=1e-12)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    K1_expected = np.sqrt(p) * Y
    np.testing.assert_allclose(K1, K1_expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(K1.imag)) > 0, 'K1 must have nonzero imaginary part'
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pcv_paulierror_x_no_imaginary_s5_3():
    """
    PauliError with X operator (no Y) — the code path does NOT multiply by (1+0j).
    Verify K1 is real (no imaginary part) to contrast with the Y case.
    """
    p = 0.41
    ops = ('X',)
    kraus = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = kraus
    X = np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(K1, np.sqrt(p) * X, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(K1.imag, np.zeros_like(K1.imag), atol=1e-12)

def test_qsc_r1_pcv_paulierror_mixed_xyz_s5_4():
    """
    Three-qubit PauliError with XYZ operators.  Y is present so the complex
    path is taken.  Verify the full 8x8 Kraus matrices.
    """
    p = 0.19
    ops = ('X', 'Y', 'Z')
    kraus = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = kraus
    d = 8
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    XYZ = np.kron(X, np.kron(Y, Z))
    K1_expected = np.sqrt(p) * XYZ
    np.testing.assert_allclose(K1, K1_expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(K1.imag)) > 0
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_amplitude_damping_invalid_gamma_s5_5():
    """AmplitudeDamping rejects gamma outside [0,1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r2_generalized_amplitude_damping_invalid_params_s5_6():
    """GeneralizedAmplitudeDamping rejects invalid parameters."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_r2_phase_damping_invalid_gamma_s5_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(1.2)

def test_qsc_r2_depolarizing_kraus_and_action_s5_8():
    """Verify DepolarizingChannel Kraus matrices and action on complex density matrix."""
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2 = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3 = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    for i, K_exp in enumerate([K0, K1, K2, K3]):
        np.testing.assert_allclose(kraus[i], K_exp, rtol=1e-10, atol=1e-12)
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-10, atol=1e-12)
    rho_mixed = np.eye(2) / 2
    rho_out = _apply_kraus(kraus, rho_mixed)
    np.testing.assert_allclose(rho_out, rho_mixed, rtol=1e-10, atol=1e-12)
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out0 = _apply_kraus(kraus, rho0)
    rho_expected = np.array([[1 - 2 * p / 3, 0], [0, 2 * p / 3]], dtype=complex)
    np.testing.assert_allclose(rho_out0, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_depolarizing_invalid_p_s5_9():
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.5)

def test_qsc_r2_bitflip_kraus_and_action_s5_10():
    """Verify BitFlip Kraus matrices and channel action."""
    p = 0.25
    kraus = BitFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0 = np.sqrt(1 - p) * np.eye(2)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(kraus[0], K0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1, rtol=1e-10, atol=1e-12)
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-10, atol=1e-12)
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(kraus, rho0)
    rho_expected = np.array([[1 - p, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_bitflip_invalid_p_s5_11():
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)

def test_qsc_r2_phaseflip_kraus_and_action_s5_12():
    """Verify PhaseFlip Kraus matrices and channel action on complex state."""
    p = 0.33
    kraus = PhaseFlip.compute_kraus_matrices(p)
    assert len(kraus) == 2
    K0 = np.sqrt(1 - p) * np.eye(2)
    K1 = np.sqrt(p) * np.diag([1, -1]).astype(float)
    np.testing.assert_allclose(kraus[0], K0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(kraus[1], K1, rtol=1e-10, atol=1e-12)
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-10, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(rho_out[0, 0].real, rho[0, 0].real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rho_out[1, 1].real, rho[1, 1].real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rho_out[0, 1], (1 - 2 * p) * rho[0, 1], rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseflip_invalid_p_s5_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.1)

def test_qsc_r2_reset_error_invalid_params_s5_14():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(1.5, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.1, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)

def test_qsc_r2_paulierror_invalid_operators_s5_15():
    """PauliError rejects invalid operator labels."""
    with pytest.raises(ValueError, match='need to be either of'):
        PauliError(('A',), 0.5, wires=0)

def test_qsc_r2_paulierror_wire_mismatch_s5_16():
    """PauliError rejects mismatched wire/operator count."""
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(('X', 'Y'), 0.5, wires=0)

def test_qsc_r2_paulierror_invalid_p_s5_17():
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), 1.5, wires=0)

def test_qsc_r2_paulierror_channel_action_x_s5_18():
    """Verify PauliError with X operator acts as bit-flip channel."""
    p = 0.3
    kraus = PauliError.compute_kraus_matrices(p, ('X',))
    K0, K1 = kraus
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(kraus, rho0)
    rho_expected = np.array([[1 - p, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_paulierror_channel_action_z_s5_19():
    """Verify PauliError with Z operator acts as phase-flip channel."""
    p = 0.4
    kraus = PauliError.compute_kraus_matrices(p, ('Z',))
    K0, K1 = kraus
    psi = np.array([0.7, 0.3 * np.exp(1j * 0.5)])
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(rho_out[0, 1], (1 - 2 * p) * rho[0, 1], rtol=1e-10, atol=1e-12)

def test_qsc_r2_qubitchannel_shape_mismatch_s5_20():
    """QubitChannel rejects Kraus ops with different shapes."""
    K0 = np.eye(2)
    K1 = np.eye(3)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([K0, K1], wires=0)

def test_qsc_r2_qubitchannel_nonsquare_s5_21():
    """QubitChannel rejects non-square Kraus matrices."""
    K0 = np.ones((2, 3))
    with pytest.raises(ValueError, match='same input and output'):
        QubitChannel([K0], wires=0)

def test_qsc_r2_qubitchannel_3d_array_s5_22():
    """QubitChannel rejects 3D Kraus arrays."""
    K0 = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match='Dimension of all Kraus'):
        QubitChannel([K0], wires=0)

def test_qsc_r2_thermal_relaxation_small_t2_kraus_s5_23():
    """
    Verify ThermalRelaxationError Kraus matrices in the small-t2 regime
    (t2 <= t1).
    """
    pe, t1, t2, tg = (0.1, 50000.0, 40000.0, 1e-07)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-06, atol=1e-08)
    for K in kraus:
        assert K.shape == (2, 2)

def test_qsc_r2_thermal_relaxation_large_t2_kraus_s5_24():
    """
    Verify ThermalRelaxationError Kraus matrices in the large-t2 regime
    (t2 > t1, but t2 <= 2*t1).
    """
    pe, t1, t2, tg = (0.15, 50000.0, 90000.0, 1e-07)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    Kraus_sum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Kraus_sum, np.eye(2), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(kraus[4], np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(kraus[5], np.zeros((2, 2)), atol=1e-12)

def test_qsc_r2_thermal_relaxation_invalid_params_s5_25():
    """ThermalRelaxationError rejects invalid parameters."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 50000.0, 40000.0, 1e-07)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, 40000.0, -1)
    with pytest.raises(ValueError, match='T_1 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, -1, 40000.0, 1e-07)
    with pytest.raises(ValueError, match='T_2 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, -1, 1e-07)
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50000.0, 120000.0, 1e-07)

def test_qsc_r2_thermal_relaxation_channel_action_s5_26():
    """
    Verify ThermalRelaxationError channel action on |0><0| produces
    a valid density matrix (PSD, trace=1).
    """
    pe, t1, t2, tg = (0.1, 50000.0, 40000.0, 1e-07)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(kraus, rho0)
    np.testing.assert_allclose(np.trace(rho_out).real, 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-10, atol=1e-12)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals >= -1e-10)

def test_qsc_r2_depolarizing_complex_density_matrix_oracle_s5_27():
    """
    [O1] Verify DepolarizingChannel action on a complex non-diagonal density
    matrix against the textbook formula:
    rho -> (1 - 4p/3)*rho + (2p/3)*Tr(rho)*I/2 ... actually:
    rho -> (1-p)*rho + (p/3)*(X rho X + Y rho Y + Z rho Z)
    """
    p = 0.27
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho_expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    rho_actual = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(rho_actual, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_paulierror_yy_channel_action_complex_s5_28():
    """
    Verify PauliError with YY on a complex 2-qubit density matrix.
    """
    p = 0.15
    kraus = PauliError.compute_kraus_matrices(p, ('Y', 'Y'))
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_actual = _apply_kraus(kraus, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    YY = np.kron(Y, Y)
    rho_expected = (1 - p) * rho + p * (YY @ rho @ YY)
    np.testing.assert_allclose(rho_actual, rho_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.trace(rho_actual).real, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_reset_error_full_reset_s5_29():
    """p0=1, p1=0 should reset to |0> with certainty."""
    kraus = ResetError.compute_kraus_matrices(1.0, 0.0)
    rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus(kraus, rho1)
    rho_expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_thermal_relaxation_tg_zero_s5_30():
    """tg=0 should be identity (no time evolution)."""
    pe, t1, t2, tg = (0.1, 50000.0, 40000.0, 0.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_out = _apply_kraus(kraus, rho0)
    np.testing.assert_allclose(rho_out, rho0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_paulierror_resource_params_s5_31():
    """Verify resource_params property returns correct operators."""
    ops = ('X', 'Y')
    pe = PauliError(ops, 0.5, wires=[0, 1])
    rp = pe.resource_params
    assert 'operators' in rp
    assert rp['operators'] == ops

def test_qsc_r2_paulierror_unflatten_s5_32():
    """Verify PauliError._unflatten round-trip."""
    ops = ('X', 'Z')
    p = 0.35
    pe = PauliError(ops, p, wires=[0, 1])
    data, metadata = pe._flatten()
    restored = PauliError._unflatten(data, metadata)
    assert restored.hyperparameters['operators'] == ops
    np.testing.assert_allclose(restored.parameters[0], p)

def test_qsc_r2_generalized_amplitude_damping_thermal_state_s5_33():
    """
    For GeneralizedAmplitudeDamping, the thermal state |1><1| with p=1
    should be a fixed point.
    """
    gamma = 0.5
    p = 1.0
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus(kraus, rho1)
    rho_expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(rho_out, rho_expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseflip_boundary_p_one_s5_34():
    """p=1 phase flip should flip sign of off-diagonal completely."""
    kraus = PhaseFlip.compute_kraus_matrices(1.0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(rho_out[0, 0].real, rho[0, 0].real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rho_out[1, 1].real, rho[1, 1].real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rho_out[0, 1], -rho[0, 1], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rho_out[1, 0], -rho[1, 0], rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import warnings
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus_s6(kraus_ops, rho):
    """Return sum_i K_i rho K_i^dagger."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def test_qsc_r2_pauli_error_Y_imaginary_phase_verified_s6_1():
    """
    For PauliError with 'Y', the Kraus operator K1 = sqrt(p) * (⊗ Pauli matrices).
    Verify that the imaginary entries match the expected Pauli-Y structure exactly.
    """
    p = 0.618
    ops = ('Y',)
    kraus = PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = kraus
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    K1_ref = np.sqrt(p) * Y
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)
    assert abs(K1[0, 1].imag - -np.sqrt(p)) < 1e-12
    assert abs(K1[1, 0].imag - np.sqrt(p)) < 1e-12
    assert abs(K1[0, 1].real) < 1e-14
    assert abs(K1[1, 0].real) < 1e-14

def test_qsc_r2_pauli_error_multi_Y_channel_action_s6_2():
    """
    Two-qubit PauliError with both Y factors: verify channel action on a
    complex statevector matches the independent Kraus-sum computation.
    """
    p = 0.4
    ops = ('Y', 'Y')
    kraus = PauliError.compute_kraus_matrices(p, ops)
    psi = np.array([0.5 + 0.3j, 0.2 - 0.1j, 0.4 + 0.6j, 0.1 + 0.2j])
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    rho_out = _apply_kraus_s6(kraus, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    YY = np.kron(Y, Y)
    K0_ref = np.sqrt(1 - p) * np.eye(4, dtype=complex)
    K1_ref = np.sqrt(p) * YY
    rho_ref = K0_ref @ rho @ K0_ref.conj().T + K1_ref @ rho @ K1_ref.conj().T
    np.testing.assert_allclose(rho_out, rho_ref, rtol=1e-10, atol=1e-12)
    assert abs(np.trace(rho_out).real - 1.0) < 1e-10
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_error_large_nq_warning_s6_3():
    """
    PauliError with > 20 qubits should emit a warning about large Kronecker
    matrices (L601).
    """
    nq = 21
    ops = tuple(('Z' for _ in range(nq)))
    wires = list(range(nq))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pe = PauliError(ops, 0.1, wires=wires)
        assert len(w) >= 1, 'Expected a warning for nq > 20'
        warning_messages = [str(x.message) for x in w]
        assert any(('2**' in msg or 'GB' in msg or 'dimensions' in msg.lower() for msg in warning_messages)), f'Expected memory warning, got: {warning_messages}'

def test_qsc_r2_pauli_error_nq_20_no_warning_s6_4():
    """
    PauliError with exactly 20 qubits should NOT emit the large-matrix warning.
    """
    nq = 20
    ops = tuple(('I' for _ in range(nq)))
    wires = list(range(nq))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pe = PauliError(ops, 0.1, wires=wires)
        memory_warnings = [x for x in w if 'GB' in str(x.message) or 'dimensions' in str(x.message).lower()]
        assert len(memory_warnings) == 0, 'No memory warning expected for nq=20'

def test_qsc_r2_depolarizing_kraus_exact_complex_s6_5():
    """
    Verify DepolarizingChannel Kraus matrices exactly for a non-trivial p,
    checking all four matrices including complex entries in K2 (Y-like).
    """
    p = 0.3
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    K0_ref = np.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1_ref = np.sqrt(p / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2_ref = np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3_ref = np.sqrt(p / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K2, K2_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K3, K3_ref, rtol=1e-12, atol=1e-14)
    assert abs(K2[0, 1].imag - -np.sqrt(p / 3)) < 1e-12
    assert abs(K2[1, 0].imag - np.sqrt(p / 3)) < 1e-12

def test_qsc_r2_depolarizing_invalid_p_s6_6():
    """DepolarizingChannel should raise ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_r2_amplitude_damping_kraus_exact_and_channel_action_s6_7():
    """
    Verify AmplitudeDamping Kraus matrices exactly and channel action on
    a complex superposition state.
    """
    gamma = 0.35
    kraus = AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = kraus
    K0_ref = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=float)
    K1_ref = np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=float)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)
    rho = np.array([[0, 0], [0, 1]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho)
    expected = np.array([[gamma, 0], [0, 1 - gamma]], dtype=float)
    np.testing.assert_allclose(rho_out, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_bit_flip_kraus_exact_s6_8():
    """BitFlip Kraus matrices exact verification."""
    p = 0.2
    kraus = BitFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    K0_ref = np.sqrt(1 - p) * np.eye(2)
    K1_ref = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)
    comp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_phase_flip_kraus_exact_s6_9():
    """PhaseFlip Kraus matrices exact verification."""
    p = 0.15
    kraus = PhaseFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    K0_ref = np.sqrt(1 - p) * np.eye(2)
    K1_ref = np.sqrt(p) * np.diag([1, -1]).astype(float)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_generalized_amplitude_damping_kraus_exact_s6_10():
    """GeneralizedAmplitudeDamping Kraus matrices exact verification."""
    gamma, p = (0.3, 0.7)
    kraus = GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    K0_ref = np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)])
    K1_ref = np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]], dtype=float)
    K2_ref = np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1])
    K3_ref = np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]], dtype=float)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K2, K2_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K3, K3_ref, rtol=1e-12, atol=1e-14)
    comp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_reset_error_kraus_exact_s6_11():
    """ResetError Kraus matrices exact verification."""
    p0, p1 = (0.2, 0.3)
    kraus = ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0, K1, K2, K3, K4 = kraus
    K0_ref = np.sqrt(1 - p0 - p1) * np.eye(2)
    K1_ref = np.sqrt(p0) * np.array([[1, 0], [0, 0]], dtype=float)
    K2_ref = np.sqrt(p0) * np.array([[0, 1], [0, 0]], dtype=float)
    K3_ref = np.sqrt(p1) * np.array([[0, 0], [1, 0]], dtype=float)
    K4_ref = np.sqrt(p1) * np.array([[0, 0], [0, 1]], dtype=float)
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K2, K2_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K3, K3_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K4, K4_ref, rtol=1e-12, atol=1e-14)
    comp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_reset_error_invalid_params_s6_12():
    """ResetError should raise ValueError for invalid parameters."""
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ResetError.compute_kraus_matrices(-0.1, 0.2)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.2, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ResetError.compute_kraus_matrices(0.6, 0.5)

def test_qsc_r2_thermal_relaxation_small_t2_kraus_s6_13():
    """
    ThermalRelaxationError with t2 <= t1 (small T2 branch) produces 6 Kraus ops.
    Verify completeness and trace preservation on a complex state.
    """
    pe, t1, t2, tg = (0.1, 50.0, 30.0, 10.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    comp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-08, atol=1e-10)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s6(kraus, rho)
    assert abs(np.trace(rho_out).real - 1.0) < 1e-08

def test_qsc_r2_thermal_relaxation_large_t2_kraus_s6_14():
    """
    ThermalRelaxationError with t2 > 2*t1 is invalid, but t2 > t1 (and t2 <= 2*t1)
    triggers the large-T2 branch.
    """
    pe, t1, t2, tg = (0.05, 50.0, 80.0, 10.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    comp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-08, atol=1e-10)
    rho = np.array([[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho)
    assert abs(np.trace(rho_out).real - 1.0) < 1e-08

def test_qsc_r2_thermal_relaxation_invalid_params_s6_15():
    """ThermalRelaxationError should raise ValueError for invalid parameters."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ThermalRelaxationError.compute_kraus_matrices(1.5, 50.0, 30.0, 10.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 30.0, -5.0)
    with pytest.raises(ValueError, match='T_1 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, -1.0, 30.0, 10.0)
    with pytest.raises(ValueError, match='T_2 relaxation time'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, -1.0, 10.0)
    with pytest.raises(ValueError, match='T_2 greater than 2'):
        ThermalRelaxationError.compute_kraus_matrices(0.1, 50.0, 150.0, 10.0)

def test_qsc_r2_pauli_error_init_invalid_p_s6_16():
    """PauliError.__init__ should raise ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), -0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        PauliError(('X',), 1.5, wires=[0])

def test_qsc_r2_pauli_error_init_mismatched_wires_s6_17():
    """PauliError should raise ValueError when len(operators) != len(wires)."""
    with pytest.raises(ValueError, match='number of operators must match'):
        PauliError(('X', 'Y'), 0.1, wires=[0])

def test_qsc_r2_qubit_channel_trace_preservation_s6_18():
    """
    QubitChannel with valid Kraus operators should preserve trace.
    """
    p = 0.2
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    qc = QubitChannel(kraus, wires=[0])
    rho = np.array([[0.6, 0.2 + 0.3j], [0.2 - 0.3j, 0.4]], dtype=complex)
    K_list = QubitChannel.compute_kraus_matrices(*kraus)
    rho_out = _apply_kraus_s6(K_list, rho)
    assert abs(np.trace(rho_out).real - 1.0) < 1e-10

def test_qsc_r2_qubit_channel_invalid_non_square_s6_19():
    """QubitChannel should raise ValueError for non-square Kraus matrices."""
    K_bad = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    with pytest.raises(ValueError, match='same input and output'):
        QubitChannel([K_bad], wires=[0])

def test_qsc_r2_qubit_channel_invalid_shape_mismatch_s6_20():
    """QubitChannel should raise ValueError for mismatched Kraus shapes."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match='same shape'):
        QubitChannel([K1, K2], wires=[0, 1])

def test_qsc_r2_qubit_channel_not_trace_preserving_s6_21():
    """QubitChannel should raise ValueError for non-trace-preserving Kraus."""
    K1 = 0.5 * np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        QubitChannel([K1], wires=[0])

def test_qsc_r2_amplitude_damping_invalid_gamma_s6_22():
    """AmplitudeDamping should raise ValueError for gamma outside [0,1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        AmplitudeDamping.compute_kraus_matrices(1.5)

def test_qsc_r2_phase_damping_invalid_gamma_s6_23():
    """PhaseDamping should raise ValueError for gamma outside [0,1]."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(-0.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r2_generalized_amplitude_damping_invalid_params_s6_24():
    """GeneralizedAmplitudeDamping should raise ValueError for invalid params."""
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(-0.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.5)

def test_qsc_r2_bit_flip_invalid_p_s6_25():
    """BitFlip should raise ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        BitFlip.compute_kraus_matrices(1.5)

def test_qsc_r2_phase_flip_invalid_p_s6_26():
    """PhaseFlip should raise ValueError for p outside [0,1]."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(-0.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        PhaseFlip.compute_kraus_matrices(1.5)

def test_qsc_r2_depolarizing_vs_pauli_error_consistency_s6_27():
    """
    Differential cross-check: DepolarizingChannel with parameter p_dep
    should equal the average of identity and Pauli errors.
    Specifically, dep(p) = (1-p)*I + (p/3)*(X + Y + Z error channels).
    We verify the Choi matrix equivalence.
    """
    p = 0.25
    kraus_dep = DepolarizingChannel.compute_kraus_matrices(p)

    def choi_matrix(kraus_ops, d=2):
        """Choi matrix = sum_{ij} |i><j| ⊗ E(|i><j|)"""
        choi = np.zeros((d * d, d * d), dtype=complex)
        for i in range(d):
            for j in range(d):
                E_ij = sum((K @ np.outer(np.eye(d)[i], np.eye(d)[j].conj()) @ K.conj().T for K in kraus_ops))
                choi[np.ix_([i * d + k for k in range(d)], [j * d + k for k in range(d)])] = E_ij
        return choi
    choi_dep = choi_matrix(kraus_dep)
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    choi_id = sum((np.kron(np.outer(I2[i], I2[j].conj()), np.outer(I2[i], I2[j].conj())) for i in range(2) for j in range(2)))

    def pauli_choi(P):
        c = np.zeros((4, 4), dtype=complex)
        for i in range(2):
            for j in range(2):
                basis_ij = np.outer(I2[i], I2[j].conj())
                c += np.kron(basis_ij, P @ basis_ij @ P.conj().T)
        return c
    choi_ref = (1 - p) * choi_id + p / 3 * (pauli_choi(X) + pauli_choi(Y) + pauli_choi(Z))
    np.testing.assert_allclose(choi_dep, choi_ref, rtol=1e-08, atol=1e-10)

def test_qsc_r2_pauli_error_all_pauli_types_s6_28():
    """
    Test PauliError with each single-qubit Pauli type and verify
    the channel action matches the Pauli conjugation formula.
    """
    paulis = {'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    for label, P in paulis.items():
        p = 0.3
        kraus = PauliError.compute_kraus_matrices(p, (label,))
        rho_out = _apply_kraus_s6(kraus, rho)
        rho_ref = (1 - p) * rho + p * (P @ rho @ P.conj().T)
        np.testing.assert_allclose(rho_out, rho_ref, rtol=1e-10, atol=1e-12, err_msg=f'Failed for Pauli {label}')

def test_qsc_r2_pauli_error_identity_operator_s6_29():
    """
    PauliError with 'I' operator: the channel should be identity
    (since I*rho*I = rho, so (1-p)*rho + p*rho = rho).
    """
    p = 0.5
    kraus = PauliError.compute_kraus_matrices(p, ('I',))
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2, dtype=complex), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.eye(2, dtype=complex), rtol=1e-12, atol=1e-14)
    rho = np.array([[0.7, 0.3 + 0.1j], [0.3 - 0.1j, 0.3]], dtype=complex)
    rho_out = _apply_kraus_s6(kraus, rho)
    np.testing.assert_allclose(rho_out, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r2_thermal_relaxation_t2_equals_t1_s6_30():
    """
    Boundary: t2 == t1 should use the small-T2 branch (t2 <= t1).
    Verify completeness and trace preservation.
    """
    pe, t1, t2, tg = (0.1, 50.0, 50.0, 10.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    comp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-08, atol=1e-10)

def test_qsc_r2_thermal_relaxation_t2_equals_2t1_s6_31():
    """
    Boundary: t2 == 2*t1 should be valid (not > 2*t1).
    """
    pe, t1, t2, tg = (0.1, 50.0, 100.0, 10.0)
    kraus = ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    comp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(comp, np.eye(2), rtol=1e-08, atol=1e-10)

def test_qsc_r2_pauli_error_resource_params_s6_32():
    """Verify PauliError.resource_params returns the operators."""
    ops = ('X', 'Y')
    pe = PauliError(ops, 0.1, wires=[0, 1])
    rp = pe.resource_params
    assert 'operators' in rp
    assert rp['operators'] == ops

def test_qsc_r2_pauli_error_unflatten_roundtrip_s6_33():
    """
    PauliError._flatten / _unflatten round-trip should reconstruct
    an equivalent operator.
    """
    ops = ('X', 'Z')
    p = 0.2
    pe = PauliError(ops, p, wires=[0, 1])
    flat_data, flat_meta = pe._flatten()
    pe_restored = PauliError._unflatten(flat_data, flat_meta)
    assert pe_restored.hyperparameters['operators'] == ops
    np.testing.assert_allclose(pe_restored.data[0], p, rtol=1e-12)
    assert list(pe_restored.wires) == [0, 1]

def test_qsc_r2_depolarizing_grad_recipe_s6_34():
    """Verify DepolarizingChannel has the expected grad_recipe."""
    assert DepolarizingChannel.grad_method == 'A'
    assert DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

def test_qsc_r2_all_channels_completeness_s6_35():
    """
    Verify trace-preservation (completeness relation) for all channels
    at a non-trivial parameter value.
    """
    test_cases = [('AmplitudeDamping', AmplitudeDamping.compute_kraus_matrices(0.3)), ('GeneralizedAmplitudeDamping', GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.7)), ('PhaseDamping', PhaseDamping.compute_kraus_matrices(0.4)), ('DepolarizingChannel', DepolarizingChannel.compute_kraus_matrices(0.25)), ('BitFlip', BitFlip.compute_kraus_matrices(0.2)), ('PhaseFlip', PhaseFlip.compute_kraus_matrices(0.15)), ('PauliError_X', PauliError.compute_kraus_matrices(0.3, ('X',))), ('PauliError_YZ', PauliError.compute_kraus_matrices(0.2, ('Y', 'Z'))), ('ResetError', ResetError.compute_kraus_matrices(0.2, 0.3))]
    for name, kraus in test_cases:
        comp = sum((K.conj().T @ K for K in kraus))
        d = comp.shape[0]
        np.testing.assert_allclose(comp, np.eye(d), rtol=1e-08, atol=1e-10, err_msg=f'Completeness failed for {name}')

def test_qsc_r2_pauli_error_Y_vs_no_Y_dtype_s6_36():
    """
    Verify that PauliError with Y produces complex dtype Kraus matrices
    while without Y produces real dtype (when p is real).
    This confirms the L649 branch (p = (1+0j)*p) is actually changing dtype.
    """
    p = 0.3
    kraus_Y = PauliError.compute_kraus_matrices(p, ('Y',))
    K1_Y = kraus_Y[1]
    assert np.iscomplexobj(K1_Y) or np.max(np.abs(K1_Y.imag)) > 0
    kraus_X = PauliError.compute_kraus_matrices(p, ('X',))
    K1_X = kraus_X[1]
    assert np.max(np.abs(K1_X.imag)) < 1e-14

# === Segment 7 ===
import numpy as np
import pytest
from pennylane.ops.channel import AmplitudeDamping, GeneralizedAmplitudeDamping, PhaseDamping, DepolarizingChannel, BitFlip, PhaseFlip, PauliError, ResetError, QubitChannel, ThermalRelaxationError

def _apply_kraus_s7(kraus_ops, rho):
    """Return sum_i K_i rho K_i^dagger."""
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def test_qsc_r2_depolarizing_channel_action_complex_state_s7_1():
    """
    Apply DepolarizingChannel to a complex density matrix and verify
    the output matches the analytical depolarizing formula:
    rho_out = (1 - 4p/3) * rho + (4p/3) * I/2
    """
    p = 0.25
    kraus = DepolarizingChannel.compute_kraus_matrices(p)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = _apply_kraus_s7(kraus, rho)
    rho_ref = (1 - 4 * p / 3) * rho + 4 * p / 3 * np.eye(2) / 2
    np.testing.assert_allclose(rho_out, rho_ref, rtol=1e-10, atol=1e-12)
    assert abs(np.trace(rho_out).real - 1.0) < 1e-10

def test_qsc_r2_pauli_error_invalid_operators_s7_2():
    """PauliError should raise an error for invalid operator labels."""
    with pytest.raises((ValueError, KeyError)):
        PauliError.compute_kraus_matrices(0.1, ('A', 'B'))
