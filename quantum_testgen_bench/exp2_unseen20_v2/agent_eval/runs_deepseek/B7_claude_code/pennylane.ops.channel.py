"""Deterministic pytest unit tests for pennylane.ops.channel."""

import warnings

import numpy as np
import pytest

import pennylane as qp
from pennylane.ops import channel as ch

# The channel module (via autoray) emits ComplexWarning when casting complex
# intermediate arrays; this is benign for the numerical checks below.
pytestmark = pytest.mark.filterwarnings("ignore::numpy.exceptions.ComplexWarning")

ATOL = 1e-6

CHANNEL_CLASSES = [
    ch.AmplitudeDamping,
    ch.GeneralizedAmplitudeDamping,
    ch.PhaseDamping,
    ch.DepolarizingChannel,
    ch.BitFlip,
    ch.PhaseFlip,
    ch.ResetError,
    ch.PauliError,
    ch.QubitChannel,
    ch.ThermalRelaxationError,
]


def kraus_sum(K):
    """Return sum K_i^dagger K_i."""
    return sum(k.conj().T @ k for k in K)


# ---------------------------------------------------------------------------
# Module level
# ---------------------------------------------------------------------------
class TestModule:
    def test_all_matches_qubit_channels(self):
        assert set(ch.__all__) == ch.__qubit_channels__

    def test_all_symbols_are_classes(self):
        for name in ch.__all__:
            assert isinstance(getattr(ch, name), type)

    def test_no_duplicates_in_all(self):
        assert len(ch.__all__) == len(set(ch.__all__))

    def test_public_reexport(self):
        from pennylane.ops import AmplitudeDamping

        assert AmplitudeDamping is ch.AmplitudeDamping


# ---------------------------------------------------------------------------
# AmplitudeDamping
# ---------------------------------------------------------------------------
class TestAmplitudeDamping:
    def test_metadata(self):
        assert ch.AmplitudeDamping.num_params == 1
        assert ch.AmplitudeDamping.num_wires == 1
        assert ch.AmplitudeDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 1.0])
    def test_kraus_values(self, gamma):
        K0, K1 = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        assert np.allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), atol=ATOL)
        assert np.allclose(K1, np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]]), atol=ATOL)

    @pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5, 0.9, 1.0])
    def test_trace_preserving(self, gamma):
        K = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        assert len(K) == 2
        assert np.allclose(kraus_sum(K), np.eye(2))

    def test_gamma_zero_is_identity(self):
        K0, K1 = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
        assert np.allclose(K0, np.eye(2), atol=ATOL)
        assert np.allclose(K1, np.zeros((2, 2)), atol=ATOL)

    @pytest.mark.parametrize("gamma", [-0.1, 1.1, 2.0, -5.0])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.AmplitudeDamping.compute_kraus_matrices(gamma)

    def test_instance_kraus_matrices(self):
        op = ch.AmplitudeDamping(0.3, wires=0)
        K = op.kraus_matrices()
        assert np.allclose(K, ch.AmplitudeDamping.compute_kraus_matrices(0.3))

    def test_instance_wires_and_params(self):
        op = ch.AmplitudeDamping(0.3, wires=2)
        assert op.wires == qp.wires.Wires([2])
        assert op.parameters == [0.3]


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------
class TestGeneralizedAmplitudeDamping:
    def test_metadata(self):
        assert ch.GeneralizedAmplitudeDamping.num_params == 2
        assert ch.GeneralizedAmplitudeDamping.num_wires == 1
        assert ch.GeneralizedAmplitudeDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.3, 0.6), (1.0, 1.0), (0.5, 0.5)])
    def test_kraus_values(self, gamma, p):
        K0, K1, K2, K3 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]), atol=ATOL)
        assert np.allclose(K1, np.sqrt(1 - p) * np.array([[0, np.sqrt(gamma)], [0, 0]]), atol=ATOL)
        assert np.allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]), atol=ATOL)
        assert np.allclose(K3, np.sqrt(p) * np.array([[0, 0], [np.sqrt(gamma), 0]]), atol=ATOL)

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.3, 0.6), (0.9, 0.1), (1.0, 0.5)])
    def test_trace_preserving(self, gamma, p):
        K = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert len(K) == 4
        assert np.allclose(kraus_sum(K), np.eye(2))

    def test_p_zero_equals_amplitude_damping(self):
        K = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.4, 0.0)
        AD = ch.AmplitudeDamping.compute_kraus_matrices(0.4)
        assert np.allclose(K[0], AD[0], atol=ATOL)
        assert np.allclose(K[1], AD[1], atol=ATOL)
        assert np.allclose(K[2], np.zeros((2, 2)), atol=ATOL)
        assert np.allclose(K[3], np.zeros((2, 2)), atol=ATOL)

    @pytest.mark.parametrize("gamma", [-0.1, 1.1])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.5)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, p)


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------
class TestPhaseDamping:
    def test_metadata(self):
        assert ch.PhaseDamping.num_params == 1
        assert ch.PhaseDamping.num_wires == 1
        assert ch.PhaseDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
    def test_kraus_values(self, gamma):
        K0, K1 = ch.PhaseDamping.compute_kraus_matrices(gamma)
        assert np.allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), atol=ATOL)
        assert np.allclose(K1, np.diag([0.0, np.sqrt(gamma)]), atol=ATOL)

    @pytest.mark.parametrize("gamma", [0.0, 0.2, 0.5, 0.8, 1.0])
    def test_trace_preserving(self, gamma):
        K = ch.PhaseDamping.compute_kraus_matrices(gamma)
        assert np.allclose(kraus_sum(K), np.eye(2))

    @pytest.mark.parametrize("gamma", [-1.0, 1.5])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.PhaseDamping.compute_kraus_matrices(gamma)


# ---------------------------------------------------------------------------
# DepolarizingChannel
# ---------------------------------------------------------------------------
class TestDepolarizingChannel:
    def test_metadata(self):
        assert ch.DepolarizingChannel.num_params == 1
        assert ch.DepolarizingChannel.num_wires == 1
        assert ch.DepolarizingChannel.grad_method == "A"
        assert ch.DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_kraus_values(self, p):
        K0, K1, K2, K3 = ch.DepolarizingChannel.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=ATOL)
        assert np.allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), atol=ATOL)
        assert np.allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), atol=ATOL)
        assert np.allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]), atol=ATOL)

    @pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.75, 1.0])
    def test_trace_preserving(self, p):
        K = ch.DepolarizingChannel.compute_kraus_matrices(p)
        assert len(K) == 4
        assert np.allclose(kraus_sum(K), np.eye(2))

    def test_p_zero_identity(self):
        K0 = ch.DepolarizingChannel.compute_kraus_matrices(0.0)[0]
        assert np.allclose(K0, np.eye(2), atol=ATOL)

    def test_p_one_uniform_pauli(self):
        K = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
        assert np.allclose(K[0], np.zeros((2, 2)), atol=ATOL)
        for Ki in K[1:]:
            assert np.allclose(Ki.conj().T @ Ki, np.eye(2) / 3)

    @pytest.mark.parametrize("p", [-0.1, 1.1, 3.0])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.DepolarizingChannel.compute_kraus_matrices(p)


# ---------------------------------------------------------------------------
# BitFlip and PhaseFlip
# ---------------------------------------------------------------------------
class TestBitFlip:
    def test_metadata(self):
        assert ch.BitFlip.num_params == 1
        assert ch.BitFlip.num_wires == 1
        assert ch.BitFlip.grad_method == "A"

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_kraus_values(self, p):
        K0, K1 = ch.BitFlip.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=ATOL)
        assert np.allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), atol=ATOL)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_trace_preserving(self, p):
        K = ch.BitFlip.compute_kraus_matrices(p)
        assert np.allclose(kraus_sum(K), np.eye(2))

    @pytest.mark.parametrize("p", [-0.5, 2.0])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.BitFlip.compute_kraus_matrices(p)

    def test_instance(self):
        op = ch.BitFlip(0.5, wires="a")
        assert op.wires == qp.wires.Wires(["a"])
        assert np.allclose(op.kraus_matrices(), ch.BitFlip.compute_kraus_matrices(0.5))


class TestPhaseFlip:
    def test_metadata(self):
        assert ch.PhaseFlip.num_params == 1
        assert ch.PhaseFlip.num_wires == 1
        assert ch.PhaseFlip.grad_method == "A"

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_kraus_values(self, p):
        K0, K1 = ch.PhaseFlip.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=ATOL)
        assert np.allclose(K1, np.sqrt(p) * np.diag([1, -1]), atol=ATOL)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_trace_preserving(self, p):
        K = ch.PhaseFlip.compute_kraus_matrices(p)
        assert np.allclose(kraus_sum(K), np.eye(2))

    @pytest.mark.parametrize("p", [-0.5, 2.0])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.PhaseFlip.compute_kraus_matrices(p)


# ---------------------------------------------------------------------------
# ResetError
# ---------------------------------------------------------------------------
class TestResetError:
    def test_metadata(self):
        assert ch.ResetError.num_params == 2
        assert ch.ResetError.num_wires == 1
        assert ch.ResetError.grad_method == "F"

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0)])
    def test_kraus_values(self, p0, p1):
        K0, K1, K2, K3, K4 = ch.ResetError.compute_kraus_matrices(p0, p1)
        assert np.allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), atol=ATOL)
        assert np.allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), atol=ATOL)
        assert np.allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), atol=ATOL)
        assert np.allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), atol=ATOL)
        assert np.allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), atol=ATOL)

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (1.0, 0.0)])
    def test_trace_preserving(self, p0, p1):
        K = ch.ResetError.compute_kraus_matrices(p0, p1)
        assert len(K) == 5
        assert np.allclose(kraus_sum(K), np.eye(2))

    def test_zero_zero_identity(self):
        K = ch.ResetError.compute_kraus_matrices(0.0, 0.0)
        assert np.allclose(K[0], np.eye(2), atol=ATOL)
        for Ki in K[1:]:
            assert np.allclose(Ki, np.zeros((2, 2)), atol=ATOL)

    @pytest.mark.parametrize("p0,p1", [(-0.1, 0.2), (1.5, 0.0)])
    def test_invalid_p0(self, p0, p1):
        with pytest.raises(ValueError, match="p_0 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    @pytest.mark.parametrize("p0,p1", [(0.2, -0.1), (0.0, 1.5)])
    def test_invalid_p1(self, p0, p1):
        with pytest.raises(ValueError, match="p_1 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    @pytest.mark.parametrize("p0,p1", [(0.7, 0.7), (0.6, 0.6), (1.0, 0.5)])
    def test_invalid_sum(self, p0, p1):
        with pytest.raises(ValueError, match=r"p_0 \+ p_1 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(p0, p1)


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------
class TestPauliError:
    def test_metadata(self):
        assert ch.PauliError.num_params == 1
        assert ch.PauliError.resource_keys == {"operators"}

    def test_init_and_hyperparameters(self):
        op = ch.PauliError("X", 0.5, wires=0)
        assert op.hyperparameters["operators"] == "X"
        assert op.parameters == [0.5]
        assert op.wires == qp.wires.Wires([0])

    def test_resource_params(self):
        op = ch.PauliError("XYZ", 0.5, wires=[0, 1, 2])
        assert op.resource_params == {"operators": "XYZ"}

    @pytest.mark.parametrize("op_str", ["I", "X", "Y", "Z"])
    def test_single_operator_shapes(self, op_str):
        K = ch.PauliError.compute_kraus_matrices(0.5, op_str)
        assert len(K) == 2
        for k in K:
            assert k.shape == (2, 2)
        assert np.allclose(kraus_sum(K), np.eye(2))

    def test_values_X(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.5, "X")
        assert np.allclose(K0, np.sqrt(0.5) * np.eye(2))
        assert np.allclose(K1, np.sqrt(0.5) * np.array([[0, 1], [1, 0]]))

    def test_values_I(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.3, "I")
        assert np.allclose(K0, np.sqrt(0.7) * np.eye(2))
        assert np.allclose(K1, np.sqrt(0.3) * np.eye(2))

    def test_values_Z(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.3, "Z")
        assert np.allclose(K1, np.sqrt(0.3) * np.diag([1, -1]))

    def test_values_Y_complex(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.3, "Y")
        assert np.allclose(K1, np.sqrt(0.3) * np.array([[0, -1j], [1j, 0]]))

    @pytest.mark.parametrize("ops_str,n", [("XY", 4), ("XZ", 4), ("IY", 4), ("XYZ", 8)])
    def test_multi_operator_shapes_and_tp(self, ops_str, n):
        K = ch.PauliError.compute_kraus_matrices(0.4, ops_str)
        for k in K:
            assert k.shape == (n, n)
        assert np.allclose(kraus_sum(K), np.eye(n))

    def test_kronecker_order(self):
        # ordering: operators[::-1] with ops[op] kron K1
        K1 = ch.PauliError.compute_kraus_matrices(0.5, "XZ")[1]
        expected = np.kron(np.array([[0, 1], [1, 0]]), np.diag([1, -1])) * np.sqrt(0.5)
        assert np.allclose(K1, expected)

    def test_invalid_operator(self):
        with pytest.raises(ValueError, match="need to be either of"):
            ch.PauliError("A", 0.5, wires=0)

    def test_operator_count_mismatch(self):
        with pytest.raises(ValueError, match="number of operators must match the number of wires"):
            ch.PauliError("XX", 0.5, wires=0)

    def test_invalid_probability(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.PauliError("X", 1.5, wires=0)

    def test_warning_for_large_nq(self):
        op_str = "X" * 21
        with pytest.warns(UserWarning, match="Kronecker matrices will have dimensions"):
            ch.PauliError(op_str, 0.5, wires=list(range(21)))

    def test_no_warning_for_small_nq(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ch.PauliError("XX", 0.5, wires=[0, 1])

    def test_flatten_unflatten_roundtrip(self):
        op = ch.PauliError("XZ", 0.3, wires=[0, 1])
        data, metadata = op._flatten()
        restored = ch.PauliError._unflatten(data, metadata)
        assert restored.hyperparameters["operators"] == "XZ"
        assert restored.wires == op.wires
        assert np.allclose(restored.parameters, op.parameters)

    def test_instance_kraus_matrices(self):
        op = ch.PauliError("XY", 0.5, wires=[0, 1])
        assert np.allclose(
            op.kraus_matrices(), ch.PauliError.compute_kraus_matrices(0.5, "XY")
        )


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------
class TestQubitChannel:
    def test_grad_method_none(self):
        assert ch.QubitChannel.grad_method is None

    def test_compute_kraus_matrices(self):
        K_list = [np.eye(2), np.array([[0, 1], [1, 0]])]
        result = ch.QubitChannel.compute_kraus_matrices(*K_list)
        assert isinstance(result, list)
        assert len(result) == 2
        for a, b in zip(result, K_list):
            assert np.allclose(a, b)

    def test_valid_channel(self):
        K_list = [np.sqrt(0.5) * np.eye(2), np.sqrt(0.5) * np.array([[0, 1], [1, 0]])]
        op = ch.QubitChannel(K_list, wires=0)
        assert len(op.data) == 2

    def test_kraus_matrices_roundtrip(self):
        K_list = [np.sqrt(0.4) * np.eye(2), np.sqrt(0.6) * np.diag([1, -1])]
        op = ch.QubitChannel(K_list, wires=0)
        res = op.kraus_matrices()
        for a, b in zip(res, K_list):
            assert np.allclose(a, b)

    def test_two_qubit_channel(self):
        K_list = [np.eye(4)]
        op = ch.QubitChannel(K_list, wires=[0, 1])
        assert op.wires == qp.wires.Wires([0, 1])

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="same input and output Hilbert space"):
            ch.QubitChannel([np.ones((2, 3))], wires=0)

    def test_differing_shapes_raises(self):
        with pytest.raises(ValueError, match="must have the same shape"):
            ch.QubitChannel([np.eye(2), np.eye(3)], wires=0)

    def test_bad_ndim_raises(self):
        with pytest.raises(ValueError, match="Dimension of all Kraus matrices"):
            ch.QubitChannel([np.zeros((2, 2, 2))], wires=0)

    def test_non_trace_preserving_raises(self):
        with pytest.raises(ValueError, match="Only trace preserving channels"):
            ch.QubitChannel([np.array([[1.0, 1.0], [0.0, 0.0]])], wires=0)

    def test_flatten(self):
        K_list = [np.eye(2)]
        op = ch.QubitChannel(K_list, wires=0)
        data, metadata = op._flatten()
        assert metadata[0] == op.wires
        assert len(data[0]) == 1
        assert np.allclose(data[0][0], np.eye(2))

# ---------------------------------------------------------------------------
# ThermalRelaxationError
# ---------------------------------------------------------------------------
class TestThermalRelaxationError:
    def test_metadata(self):
        assert ch.ThermalRelaxationError.num_params == 4
        assert ch.ThermalRelaxationError.num_wires == 1
        assert ch.ThermalRelaxationError.grad_method == "F"

    @pytest.mark.parametrize(
        "pe,t1,t2,tg",
        [
            (0.1, 1.2, 1.2, 0.1),  # t2 == t1 -> small t2 branch
            (0.1, 1.2, 0.5, 0.1),
            (0.3, 1.0, 0.8, 0.5),
            (0.1, 1.2, 1.3, 0.1),  # t2 > t1 -> large t2 branch
            (0.0, 1.2, 2.0, 0.1),
            (0.5, 2.0, 3.0, 0.2),
        ],
    )
    def test_trace_preserving(self, pe, t1, t2, tg):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        assert len(K) == 6
        for k in K:
            assert k.shape == (2, 2)
        assert np.allclose(kraus_sum(K), np.eye(2))

    def test_small_t2_analytic_values(self):
        pe, t1, t2, tg = 0.1, 1.2, 0.4, 0.1
        eT1 = np.exp(-tg / t1)
        eT2 = np.exp(-tg / t2)
        p_reset = 1 - eT1
        pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
        pr0 = (1 - pe) * p_reset
        pr1 = pe * p_reset
        pid = 1 - pz - pr0 - pr1
        K = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        assert np.allclose(K[0], np.sqrt(pid + 1e-14) * np.eye(2))
        assert np.allclose(K[1], np.sqrt(pz + 1e-14) * np.diag([1, -1]))
        assert np.allclose(K[2], np.sqrt(pr0 + 1e-14) * np.array([[1, 0], [0, 0]]))
        assert np.allclose(K[3], np.sqrt(pr0 + 1e-14) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K[4], np.sqrt(pr1 + 1e-14) * np.array([[0, 0], [1, 0]]))
        assert np.allclose(K[5], np.sqrt(pr1 + 1e-14) * np.array([[0, 0], [0, 1]]))

    def test_large_t2_last_two_zero(self):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.5, 0.1)
        assert np.allclose(K[4], np.zeros((2, 2)))
        assert np.allclose(K[5], np.zeros((2, 2)))

    @pytest.mark.parametrize("pe", [-0.1, 1.1])
    def test_invalid_pe(self, pe):
        with pytest.raises(ValueError, match="pe must be between 0 and 1"):
            ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.2, 1.2, 0.1)

    def test_invalid_tg(self):
        with pytest.raises(ValueError, match="Invalid gate_time tg"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.2, -0.1)

    @pytest.mark.parametrize("t1", [0.0, -1.0])
    def test_invalid_t1(self, t1):
        with pytest.raises(ValueError, match="Invalid T_1 relaxation time parameter"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, t1, 1.2, 0.1)

    @pytest.mark.parametrize("t2", [0.0, -1.0])
    def test_invalid_t2(self, t2):
        with pytest.raises(ValueError, match="Invalid T_2 relaxation time parameter"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, t2, 0.1)

    def test_t2_greater_than_2t1(self):
        with pytest.raises(ValueError, match="T_2 greater than 2"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

    def test_instance(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        assert len(op.parameters) == 4
        assert np.allclose(
            op.kraus_matrices(),
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1),
        )


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------
class TestInvariants:
    def test_channel_subclass(self):
        from pennylane.operation import Channel

        for cls in CHANNEL_CLASSES:
            assert issubclass(cls, Channel)

    @pytest.mark.parametrize("cls", CHANNEL_CLASSES)
    def test_all_channels_apply_to_state(self, cls):
        # smoke test that each channel can be executed in a QNode
        args = {
            ch.AmplitudeDamping: (0.3,),
            ch.GeneralizedAmplitudeDamping: (0.3, 0.6),
            ch.PhaseDamping: (0.3,),
            ch.DepolarizingChannel: (0.3,),
            ch.BitFlip: (0.3,),
            ch.PhaseFlip: (0.3,),
            ch.ResetError: (0.2, 0.3),
            ch.PauliError: ("X", 0.3),
            ch.ThermalRelaxationError: (0.1, 1.2, 1.3, 0.1),
        }
        dev = qp.device("default.mixed", wires=1)
        if cls is ch.QubitChannel:
            K_list = [np.sqrt(0.5) * np.eye(2), np.sqrt(0.5) * np.array([[0, 1], [1, 0]])]
            op = cls(K_list, wires=0)
        else:
            op = cls(*args[cls], wires=0)
        tape = qp.tape.QuantumScript([op], [qp.expval(qp.PauliZ(0))])
        result = dev.execute(tape)
        assert np.isfinite(result)

    def test_depolarizing_grad_recipe_consistency(self):
        # grad_method "A" requires a grad_recipe
        for cls in [ch.DepolarizingChannel, ch.BitFlip, ch.PhaseFlip]:
            assert cls.grad_method == "A"
            assert cls.grad_recipe is not None



# ---------------------------------------------------------------------------
# Additional edge cases / refinement
# ---------------------------------------------------------------------------
class TestExtraEdgeCases:
    def test_qubit_channels_is_set(self):
        assert isinstance(ch.__qubit_channels__, set)

    def test_amplitude_damping_gamma_one_k1_unitary_scaled(self):
        K1 = ch.AmplitudeDamping.compute_kraus_matrices(1.0)[1]
        assert np.allclose(K1.conj().T @ K1, np.array([[0, 0], [0, 1.0]]), atol=ATOL)

    def test_pauli_error_y_dtype_complex(self):
        K = ch.PauliError.compute_kraus_matrices(0.5, "Y")
        assert np.iscomplexobj(K[1])

    def test_pauli_error_multi_y_complex_trace_preserving(self):
        K = ch.PauliError.compute_kraus_matrices(0.5, "YX")
        assert np.allclose(kraus_sum(K), np.eye(4), atol=ATOL)

    def test_qubit_channel_complex_trace_preserving(self):
        K_list = [
            np.array([[1, 1], [0, 0]], dtype=complex) / np.sqrt(2),
            np.array([[1, -1], [0, 0]], dtype=complex) / np.sqrt(2),
        ]
        op = ch.QubitChannel(K_list, wires=0)
        assert len(op.kraus_matrices()) == 2

    def test_qubit_channel_complex_non_trace_preserving(self):
        K_list = [np.array([[1, 1], [0, 0]], dtype=complex)]
        with pytest.raises(ValueError, match="Only trace preserving channels"):
            ch.QubitChannel(K_list, wires=0)

    def test_amplitude_damping_different_wire_labels(self):
        op = ch.AmplitudeDamping(0.3, wires=["alpha"])
        assert op.wires == qp.wires.Wires(["alpha"])

    def test_reset_error_coerced_values(self):
        K = ch.ResetError.compute_kraus_matrices(0.3, 0.4)
        assert np.allclose(kraus_sum(K), np.eye(2), atol=ATOL)
        assert np.allclose(K[1], np.sqrt(0.3) * np.array([[1, 0], [0, 0]]), atol=ATOL)

    def test_pauli_error_p_zero_identity(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.0, "X")
        assert np.allclose(K0, np.eye(2), atol=ATOL)
        assert np.allclose(K1, np.zeros((2, 2)), atol=ATOL)

    def test_pauli_error_p_one_operator(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(1.0, "X")
        assert np.allclose(K0, np.zeros((2, 2)), atol=ATOL)
        assert np.allclose(K1, np.array([[0, 1], [1, 0]]), atol=ATOL)

    def test_gad_p_one_swap_terms(self):
        K0, K1, K2, K3 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.0)
        assert np.allclose(K0, np.zeros((2, 2)), atol=ATOL)
        assert np.allclose(K1, np.zeros((2, 2)), atol=ATOL)
        assert np.allclose(K2, np.diag([np.sqrt(0.5), 1.0]), atol=ATOL)

    def test_thermal_relaxation_zero_gate_time_identity(self):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 0.5, 0.0)
        assert np.allclose(K[0], np.eye(2), atol=ATOL)

    def test_thermal_relaxation_large_t2_trace_preserving_extreme(self):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.9, 5.0, 8.0, 1.0)
        assert np.allclose(kraus_sum(K), np.eye(2), atol=1e-5)

    def test_depolarizing_p_three_quarters_maximally_mixing(self):
        # p = 3/4 fully depolarizing: channel maps to maximally mixed
        K = ch.DepolarizingChannel.compute_kraus_matrices(0.75)
        assert np.allclose(kraus_sum(K), np.eye(2), atol=ATOL)

    def test_phase_damping_channel_preserves_populations(self):
        # K1 only affects the diagonal down element
        K0, K1 = ch.PhaseDamping.compute_kraus_matrices(0.4)
        assert np.allclose(K0, np.diag([1.0, np.sqrt(0.6)]), atol=ATOL)
        assert np.isclose(K1[0, 0], 0.0, atol=ATOL)

    def test_bitflip_is_x_kraus(self):
        K1 = ch.BitFlip.compute_kraus_matrices(0.5)[1]
        assert np.allclose(K1.conj().T @ K1, 0.5 * np.eye(2), atol=ATOL)

    def test_pauli_error_wires_length_matches_operators(self):
        op = ch.PauliError("XYZ", 0.5, wires=[0, 1, 2])
        assert len(op.wires) == len(op.hyperparameters["operators"])

    def test_module_all_content(self):
        expected = {
            "AmplitudeDamping",
            "GeneralizedAmplitudeDamping",
            "PhaseDamping",
            "DepolarizingChannel",
            "BitFlip",
            "PhaseFlip",
            "PauliError",
            "ResetError",
            "QubitChannel",
            "ThermalRelaxationError",
        }
        assert set(ch.__all__) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
