"""Deterministic unit tests for pennylane.ops.channel."""

import warnings

import numpy as np
import pytest

import pennylane as qp
from pennylane.ops import channel as ch
from pennylane.wires import Wires


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _is_trace_preserving(kraus):
    """Check sum_a K_a^dag K_a == I."""
    dim = kraus[0].shape[0]
    total = np.zeros((dim, dim), dtype=complex)
    for k in kraus:
        total += np.conj(k.T) @ k
    return np.allclose(total, np.eye(dim))


# ---------------------------------------------------------------------------
# module-level exports
# ---------------------------------------------------------------------------
def test_qubit_channels_set_contents():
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
    assert ch.__qubit_channels__ == expected
    assert set(ch.__all__) == expected


def test_all_names_resolve():
    for name in ch.__all__:
        assert hasattr(ch, name)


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
        assert np.allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), atol=1e-6)
        assert np.allclose(K1, np.array([[0, np.sqrt(gamma)], [0, 0]]), atol=1e-6)

    @pytest.mark.parametrize("gamma", [0.0, 0.3, 0.7, 1.0])
    def test_trace_preserving(self, gamma):
        assert _is_trace_preserving(ch.AmplitudeDamping.compute_kraus_matrices(gamma))

    @pytest.mark.parametrize("gamma", [-0.1, 1.1, 2.0, -1.0])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.AmplitudeDamping.compute_kraus_matrices(gamma)

    def test_instantiation(self):
        op = ch.AmplitudeDamping(0.5, wires=0)
        assert op.wires == Wires([0])
        assert op.parameters == [0.5]
        assert len(op.kraus_matrices()) == 2


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------
class TestGeneralizedAmplitudeDamping:
    def test_metadata(self):
        assert ch.GeneralizedAmplitudeDamping.num_params == 2
        assert ch.GeneralizedAmplitudeDamping.num_wires == 1
        assert ch.GeneralizedAmplitudeDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.3, 0.6), (1.0, 1.0), (0.5, 0.5)])
    def test_trace_preserving(self, gamma, p):
        K = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert len(K) == 4
        assert _is_trace_preserving(K)

    def test_values(self):
        gamma, p = 0.3, 0.6
        K0, K1, K2, K3 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]))
        assert np.allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]))
        assert np.allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]))

    @pytest.mark.parametrize("gamma", [-0.1, 1.1])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.5)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, p)

    def test_instantiation(self):
        op = ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=1)
        assert op.parameters == [0.3, 0.6]
        assert len(op.kraus_matrices()) == 4


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------
class TestPhaseDamping:
    def test_metadata(self):
        assert ch.PhaseDamping.num_params == 1
        assert ch.PhaseDamping.num_wires == 1
        assert ch.PhaseDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
    def test_values(self, gamma):
        K0, K1 = ch.PhaseDamping.compute_kraus_matrices(gamma)
        assert np.allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), atol=1e-6)
        assert np.allclose(K1, np.diag([0, np.sqrt(gamma)]), atol=1e-6)

    @pytest.mark.parametrize("gamma", [0.0, 0.4, 1.0])
    def test_trace_preserving(self, gamma):
        assert _is_trace_preserving(ch.PhaseDamping.compute_kraus_matrices(gamma))

    @pytest.mark.parametrize("gamma", [-0.5, 1.5])
    def test_invalid(self, gamma):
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

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_trace_preserving(self, p):
        K = ch.DepolarizingChannel.compute_kraus_matrices(p)
        assert len(K) == 4
        assert _is_trace_preserving(K)

    def test_values(self):
        p = 0.5
        K0, K1, K2, K3 = ch.DepolarizingChannel.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2))
        assert np.allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]))
        assert np.allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]))
        assert np.allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]))

    def test_p_zero_identity(self):
        K0, K1, K2, K3 = ch.DepolarizingChannel.compute_kraus_matrices(0.0)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, 0, atol=1e-6)
        assert np.allclose(K2, 0, atol=1e-6)
        assert np.allclose(K3, 0, atol=1e-6)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.DepolarizingChannel.compute_kraus_matrices(p)


# ---------------------------------------------------------------------------
# BitFlip
# ---------------------------------------------------------------------------
class TestBitFlip:
    def test_metadata(self):
        assert ch.BitFlip.num_params == 1
        assert ch.BitFlip.num_wires == 1
        assert ch.BitFlip.grad_method == "A"

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_values(self, p):
        K0, K1 = ch.BitFlip.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-6)
        assert np.allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), atol=1e-6)

    @pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
    def test_trace_preserving(self, p):
        assert _is_trace_preserving(ch.BitFlip.compute_kraus_matrices(p))

    @pytest.mark.parametrize("p", [-0.2, 1.2])
    def test_invalid(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.BitFlip.compute_kraus_matrices(p)


# ---------------------------------------------------------------------------
# PhaseFlip
# ---------------------------------------------------------------------------
class TestPhaseFlip:
    def test_metadata(self):
        assert ch.PhaseFlip.num_params == 1
        assert ch.PhaseFlip.num_wires == 1
        assert ch.PhaseFlip.grad_method == "A"

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_values(self, p):
        K0, K1 = ch.PhaseFlip.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.eye(2), atol=1e-6)
        assert np.allclose(K1, np.sqrt(p) * np.diag([1, -1]), atol=1e-6)

    @pytest.mark.parametrize("p", [0.0, 0.6, 1.0])
    def test_trace_preserving(self, p):
        assert _is_trace_preserving(ch.PhaseFlip.compute_kraus_matrices(p))

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid(self, p):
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

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (1.0, 0.0)])
    def test_trace_preserving(self, p0, p1):
        K = ch.ResetError.compute_kraus_matrices(p0, p1)
        assert len(K) == 5
        assert _is_trace_preserving(K)

    def test_values(self):
        p0, p1 = 0.2, 0.3
        K0, K1, K2, K3, K4 = ch.ResetError.compute_kraus_matrices(p0, p1)
        assert np.allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2))
        assert np.allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]))
        assert np.allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]))
        assert np.allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]))

    @pytest.mark.parametrize("p0", [-0.1, 1.1])
    def test_invalid_p0(self, p0):
        with pytest.raises(ValueError, match="p_0 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(p0, 0.1)

    @pytest.mark.parametrize("p1", [-0.1, 1.1])
    def test_invalid_p1(self, p1):
        with pytest.raises(ValueError, match="p_1 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(0.1, p1)

    def test_invalid_sum(self):
        with pytest.raises(ValueError, match=r"p_0 \+ p_1 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(0.6, 0.6)


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------
class TestPauliError:
    def test_metadata(self):
        assert ch.PauliError.num_params == 1
        assert ch.PauliError.resource_keys == {"operators"}

    @pytest.mark.parametrize("ops", ["I", "X", "Y", "Z"])
    def test_single_qubit_trace_preserving(self, ops):
        K = ch.PauliError.compute_kraus_matrices(0.5, ops)
        assert len(K) == 2
        assert _is_trace_preserving(K)

    def test_x_values(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.5, "X")
        assert np.allclose(K0, np.sqrt(0.5) * np.eye(2))
        assert np.allclose(K1, np.sqrt(0.5) * np.array([[0, 1], [1, 0]]))

    def test_y_complex(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.5, "Y")
        assert np.iscomplexobj(K1)
        assert np.allclose(K1, np.sqrt(0.5) * np.array([[0, -1j], [1j, 0]]))

    def test_multi_qubit_shape(self):
        K = ch.PauliError.compute_kraus_matrices(0.3, "XY")
        assert K[0].shape == (4, 4)
        assert K[1].shape == (4, 4)
        assert _is_trace_preserving(K)

    def test_instantiation_and_hyperparameters(self):
        op = ch.PauliError("XZ", 0.4, wires=[0, 1])
        assert op.hyperparameters["operators"] == "XZ"
        assert op.resource_params == {"operators": "XZ"}
        assert op.parameters == [0.4]

    def test_invalid_operators(self):
        with pytest.raises(ValueError, match="need to be either of"):
            ch.PauliError("A", 0.5, wires=0)

    def test_invalid_probability(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.PauliError("X", 1.5, wires=0)

    def test_wire_mismatch(self):
        with pytest.raises(ValueError, match="number of operators must match"):
            ch.PauliError("XY", 0.5, wires=0)

    def test_large_wire_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ch.PauliError("X" * 21, 0.5, wires=list(range(21)))
        assert any("Kronecker matrices" in str(x.message) for x in w)

    def test_unflatten(self):
        op = ch.PauliError("XZ", 0.4, wires=[0, 1])
        data, metadata = op._flatten()
        new_op = ch.PauliError._unflatten(data, metadata)
        assert new_op.hyperparameters["operators"] == "XZ"
        assert new_op.wires == Wires([0, 1])


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------
class TestQubitChannel:
    def test_grad_method_none(self):
        assert ch.QubitChannel.grad_method is None

    def test_compute_kraus_matrices(self):
        K_list = ch.PhaseFlip.compute_kraus_matrices(0.5)
        res = ch.QubitChannel.compute_kraus_matrices(*K_list)
        assert len(res) == 2
        for r, k in zip(res, K_list):
            assert np.allclose(r, k)

    def test_instantiation(self):
        K_list = ch.PhaseFlip.compute_kraus_matrices(0.5)
        op = ch.QubitChannel(K_list, wires=0)
        assert op.wires == Wires([0])
        assert len(op.kraus_matrices()) == 2

    def test_non_square(self):
        K_list = [np.array([[1, 0, 0], [0, 1, 0]])]
        with pytest.raises(ValueError, match="same input and output Hilbert space"):
            ch.QubitChannel(K_list, wires=0)

    def test_mismatched_shapes(self):
        K_list = [np.eye(2), np.eye(4)]
        with pytest.raises(ValueError, match="must have the same shape"):
            ch.QubitChannel(K_list, wires=0)

    def test_not_trace_preserving(self):
        K_list = [np.array([[1.0, 0.0], [0.0, 0.5]])]
        with pytest.raises(ValueError, match="trace preserving"):
            ch.QubitChannel(K_list, wires=0)

    def test_flatten(self):
        K_list = ch.PhaseFlip.compute_kraus_matrices(0.5)
        op = ch.QubitChannel(K_list, wires=0)
        data, metadata = op._flatten()
        assert metadata == (op.wires, ())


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
        [(0.1, 1.2, 1.3, 0.1), (0.0, 1.0, 1.0, 0.5), (0.5, 2.0, 1.0, 0.3)],
    )
    def test_trace_preserving(self, pe, t1, t2, tg):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        assert len(K) == 6
        assert _is_trace_preserving(K)

    def test_small_t2_branch(self):
        # t2 <= t1 -> small t2 branch
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, 0.1)
        assert len(K) == 6
        assert _is_trace_preserving(K)

    def test_large_t2_branch(self):
        # t2 > t1 -> large t2 branch
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.5, 0.1)
        assert len(K) == 6
        assert _is_trace_preserving(K)

    @pytest.mark.parametrize("pe", [-0.1, 1.1])
    def test_invalid_pe(self, pe):
        with pytest.raises(ValueError, match="pe must be between 0 and 1"):
            ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 1.0, 0.1)

    def test_invalid_tg(self):
        with pytest.raises(ValueError, match="Invalid gate_time"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, -0.1)

    def test_invalid_t1(self):
        with pytest.raises(ValueError, match="Invalid T_1"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.0, 0.1)

    def test_invalid_t2(self):
        with pytest.raises(ValueError, match="Invalid T_2"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.0, 0.1)

    def test_invalid_t2_too_large(self):
        with pytest.raises(ValueError, match="T_2 greater than 2"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

    def test_instantiation(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        assert op.parameters == [0.1, 1.2, 1.3, 0.1]
        assert len(op.kraus_matrices()) == 6


# ---------------------------------------------------------------------------
# Additional edge cases / invariants
# ---------------------------------------------------------------------------
class TestExtraEdgeCases:
    def test_qubit_channel_3d_rejected(self):
        with pytest.raises(ValueError, match="Dimension of all Kraus matrices"):
            ch.QubitChannel([np.zeros((2, 2, 2))], wires=0)

    def test_qubit_channel_abstract_skips_tp_check(self):
        # abstract matrices should bypass the trace-preserving check
        pytest.importorskip("jax")
        import jax.numpy as jnp

        op = ch.QubitChannel([jnp.eye(2)], wires=0)
        assert op.wires == Wires([0])

    def test_thermal_t2_equals_2t1_allowed(self):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.0, 0.1)
        assert len(K) == 6
        assert _is_trace_preserving(K)

    def test_thermal_tg_zero(self):
        K = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, 0.0)
        assert len(K) == 6
        assert _is_trace_preserving(K)

    def test_pauli_error_identity_kraus(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.5, "I")
        assert np.allclose(K0, np.sqrt(0.5) * np.eye(2))
        assert np.allclose(K1, np.sqrt(0.5) * np.eye(2))

    def test_pauli_error_kron_order(self):
        # "XY" -> X (x) Y
        _, K1 = ch.PauliError.compute_kraus_matrices(0.5, "XY")
        X = np.array([[0, 1], [1, 0]])
        Y = np.array([[0, -1j], [1j, 0]])
        assert np.allclose(K1, np.sqrt(0.5) * np.kron(X, Y))

    def test_pauli_error_p_zero(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(0.0, "X")
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, 0, atol=1e-6)

    def test_pauli_error_p_one(self):
        K0, K1 = ch.PauliError.compute_kraus_matrices(1.0, "Z")
        assert np.allclose(K0, 0, atol=1e-6)
        assert np.allclose(K1, np.diag([1, -1]), atol=1e-6)

    def test_pauli_error_resource_params_property(self):
        op = ch.PauliError("YZ", 0.2, wires=[0, 1])
        assert op.resource_params == {"operators": "YZ"}

    def test_amplitude_damping_gamma_zero_identity(self):
        K0, K1 = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
        assert np.allclose(K0, np.eye(2), atol=1e-6)
        assert np.allclose(K1, 0, atol=1e-6)

    def test_amplitude_damping_gamma_one(self):
        K0, K1 = ch.AmplitudeDamping.compute_kraus_matrices(1.0)
        assert np.allclose(K0, np.diag([1, 0]), atol=1e-6)
        assert np.allclose(K1, np.array([[0, 1], [0, 0]]), atol=1e-6)

    def test_generalized_amp_damping_p_zero(self):
        K = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 0.0)
        assert np.allclose(K[2], 0, atol=1e-6)
        assert np.allclose(K[3], 0, atol=1e-6)

    def test_reset_error_p0_p1_zero(self):
        K = ch.ResetError.compute_kraus_matrices(0.0, 0.0)
        assert np.allclose(K[0], np.eye(2), atol=1e-6)
        for k in K[1:]:
            assert np.allclose(k, 0, atol=1e-6)

    def test_depolarizing_p_one_uniform_pauli(self):
        K0, K1, K2, K3 = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
        assert np.allclose(K0, 0, atol=1e-6)
        for k in (K1, K2, K3):
            assert np.allclose(np.abs(k), np.sqrt(1 / 3) * np.abs(k) / np.abs(k).max(), atol=1e-6)

    def test_qubit_channel_flatten_roundtrip(self):
        K_list = ch.BitFlip.compute_kraus_matrices(0.3)
        op = ch.QubitChannel(K_list, wires=2)
        data, metadata = op._flatten()
        assert metadata == (Wires([2]), ())
        assert len(data[0]) == 2

    def test_qubit_channel_multiple_wires(self):
        K_list = [np.eye(4)]
        op = ch.QubitChannel(K_list, wires=[0, 1])
        assert op.wires == Wires([0, 1])
        assert op.kraus_matrices()[0].shape == (4, 4)

    def test_pauli_error_wires_int(self):
        op = ch.PauliError("X", 0.5, wires=3)
        assert op.wires == Wires([3])

    def test_amplitude_damping_wires_list(self):
        op = ch.AmplitudeDamping(0.5, wires=[2])
        assert op.wires == Wires([2])
