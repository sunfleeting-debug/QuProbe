# === Segment 0 ===
"""Unit tests for ``pennylane.ops.channel``."""

import warnings

import numpy as np
import pytest

import pennylane as qml
import pennylane.ops.channel as ch
from pennylane import math as pmath
from pennylane.operation import Channel
from pennylane.wires import Wires

EPS = pmath.eps

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])
I2 = np.eye(2)


def is_trace_preserving(kraus):
    """Return True if sum_i K_i^dagger K_i == I."""
    dim = kraus[0].shape[0]
    total = sum(np.conj(k.T) @ k for k in kraus)
    return np.allclose(total, np.eye(dim), atol=1e-7)


# ---------------------------------------------------------------------------
# Module level attributes
# ---------------------------------------------------------------------------


class TestModuleAttributes:
    def test_qubit_channels_set(self):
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

    def test_all_matches_qubit_channels(self):
        assert set(ch.__all__) == ch.__qubit_channels__
        assert len(ch.__all__) == len(ch.__qubit_channels__)

    def test_all_names_are_exported_classes(self):
        for name in ch.__all__:
            obj = getattr(ch, name)
            assert isinstance(obj, type)
            assert issubclass(obj, Channel)

    def test_all_classes_are_channel_subclasses(self):
        for name in ch.__qubit_channels__:
            assert issubclass(getattr(ch, name), Channel)


# ---------------------------------------------------------------------------
# AmplitudeDamping
# ---------------------------------------------------------------------------


class TestAmplitudeDamping:
    def test_class_attributes(self):
        assert ch.AmplitudeDamping.num_params == 1
        assert ch.AmplitudeDamping.num_wires == 1
        assert ch.AmplitudeDamping.grad_method == "F"

    def test_init(self):
        op = ch.AmplitudeDamping(0.5, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.5,)
        assert op.parameters == [0.5]
        assert op.name == "AmplitudeDamping"

    def test_init_accepts_wires_like(self):
        assert ch.AmplitudeDamping(0.5, wires="a").wires == Wires(["a"])
        assert ch.AmplitudeDamping(0.5, wires=[3]).wires == Wires([3])

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.AmplitudeDamping(0.5, wires=[0, 1])

    def test_kraus_matrices_values(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.5)
        expected_k0 = np.diag([1.0, np.sqrt(1 - 0.5 + EPS)])
        expected_k1 = np.sqrt(0.5 + EPS) * np.array([[0, 1], [0, 0]])
        assert np.allclose(k0, expected_k0)
        assert np.allclose(k1, expected_k1)

    @pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5, 0.9, 1.0])
    def test_trace_preserving(self, gamma):
        kraus = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        assert len(kraus) == 2
        assert all(k.shape == (2, 2) for k in kraus)
        assert is_trace_preserving(kraus)

    def test_gamma_zero_is_identity(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
        assert np.allclose(k0, I2)
        assert np.allclose(k1, 0, atol=1e-6)

    def test_gamma_one_resets_to_zero(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(1.0)
        assert np.allclose(k0, np.diag([1.0, 0.0]), atol=1e-6)
        assert np.allclose(k1, np.array([[0, 1], [0, 0]]))

    @pytest.mark.parametrize("gamma", [-0.01, -1.0, 1.01, 2.0])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match=r"gamma must be in the interval \[0,1\]\."):
            ch.AmplitudeDamping.compute_kraus_matrices(gamma)

    def test_instance_kraus_matrices(self):
        op = ch.AmplitudeDamping(0.3, wires=0)
        expected = ch.AmplitudeDamping.compute_kraus_matrices(0.3)
        for a, b in zip(op.kraus_matrices(), expected):
            assert np.allclose(a, b)

    def test_no_matrix_or_decomposition(self):
        op = ch.AmplitudeDamping(0.3, wires=0)
        assert not op.has_matrix
        assert not op.has_decomposition


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------


class TestGeneralizedAmplitudeDamping:
    def test_class_attributes(self):
        assert ch.GeneralizedAmplitudeDamping.num_params == 2
        assert ch.GeneralizedAmplitudeDamping.num_wires == 1
        assert ch.GeneralizedAmplitudeDamping.grad_method == "F"

    def test_init(self):
        op = ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=1)
        assert op.wires == Wires([1])
        assert op.data == (0.3, 0.6)
        assert op.parameters == [0.3, 0.6]

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=[0, 1])

    def test_kraus_matrices_values(self):
        gamma, p = 0.3, 0.6
        k0, k1, k2, k3 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert np.allclose(k0, np.sqrt(1 - p + EPS) * np.diag([1, np.sqrt(1 - gamma + EPS)]))
        assert np.allclose(
            k1, np.sqrt(1 - p + EPS) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
        )
        assert np.allclose(k2, np.sqrt(p + EPS) * np.diag([np.sqrt(1 - gamma + EPS), 1]))
        assert np.allclose(k3, np.sqrt(p + EPS) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]))

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.7, 1.0])
    @pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
    def test_trace_preserving(self, gamma, p):
        kraus = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert len(kraus) == 4
        assert all(k.shape == (2, 2) for k in kraus)
        assert is_trace_preserving(kraus)

    def test_p_zero_reduces_to_amplitude_damping(self):
        gad = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.4, 0.0)
        ad = ch.AmplitudeDamping.compute_kraus_matrices(0.4)
        assert np.allclose(gad[0], ad[0])
        assert np.allclose(gad[1], ad[1])
        assert np.allclose(gad[2], 0, atol=1e-6)
        assert np.allclose(gad[3], 0, atol=1e-6)

    @pytest.mark.parametrize("gamma", [-0.1, 1.1])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match=r"gamma must be in the interval \[0,1\]\."):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.5)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]\."):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, p)

    def test_instance_kraus_matrices(self):
        op = ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=0)
        expected = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.6)
        for a, b in zip(op.kraus_matrices(), expected):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------


class TestPhaseDamping:
    def test_class_attributes(self):
        assert ch.PhaseDamping.num_params == 1
        assert ch.PhaseDamping.num_wires == 1
        assert ch.PhaseDamping.grad_method == "F"

    def test_init(self):
        op = ch.PhaseDamping(0.4, wires=2)
        assert op.wires == Wires([2])
        assert op.data == (0.4,)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.PhaseDamping(0.4, wires=[0, 1])

    def test_kraus_matrices_values(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.5)
        assert np.allclose(k0, np.diag([1.0, np.sqrt(0.5 + EPS)]))
        assert np.allclose(k1, np.diag([0.0, np.sqrt(0.5 + EPS)]))

    @pytest.mark.parametrize("gamma", [0.0, 0.2, 0.5, 1.0])
    def test_trace_preserving(self, gamma):
        kraus = ch.PhaseDamping.compute_kraus_matrices(gamma)
        assert len(kraus) == 2
        assert is_trace_preserving(kraus)

    def test_gamma_zero_is_identity(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.0)
        assert np.allclose(k0, I2)
        assert np.allclose(k1, 0, atol=1e-6)

    def test_gamma_one_is_full_dephasing(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(1.0)
        assert np.allclose(k0, np.diag([1.0, 0.0]), atol=1e-6)
        assert np.allclose(k1, np.diag([0.0, 1.0]))

    @pytest.mark.parametrize("gamma", [-0.01, 1.01])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match=r"gamma must be in the interval \[0,1\]\."):
            ch.PhaseDamping.compute_kraus_matrices(gamma)

    def test_instance_kraus_matrices(self):
        op = ch.PhaseDamping(0.5, wires=0)
        for a, b in zip(op.kraus_matrices(), ch.PhaseDamping.compute_kraus_matrices(0.5)):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# DepolarizingChannel
# ---------------------------------------------------------------------------


class TestDepolarizingChannel:
    def test_class_attributes(self):
        assert ch.DepolarizingChannel.num_params == 1
        assert ch.DepolarizingChannel.num_wires == 1
        assert ch.DepolarizingChannel.grad_method == "A"
        assert ch.DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    def test_init(self):
        op = ch.DepolarizingChannel(0.5, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.5,)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.DepolarizingChannel(0.5, wires=[0, 1])

    def test_kraus_matrices_values(self):
        p = 0.5
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(p)
        assert np.allclose(k0, np.sqrt(1 - p + EPS) * I2)
        assert np.allclose(k1, np.sqrt(p / 3 + EPS) * X)
        assert np.allclose(k2, np.sqrt(p / 3 + EPS) * Y)
        assert np.allclose(k3, np.sqrt(p / 3 + EPS) * Z)

    def test_kraus_matrices_are_complex(self):
        kraus = ch.DepolarizingChannel.compute_kraus_matrices(0.5)
        assert all(np.iscomplexobj(k) for k in kraus)

    @pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.75, 1.0])
    def test_trace_preserving(self, p):
        kraus = ch.DepolarizingChannel.compute_kraus_matrices(p)
        assert len(kraus) == 4
        assert is_trace_preserving(kraus)

    def test_p_zero_is_identity(self):
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(0.0)
        assert np.allclose(k0, I2)
        for k in (k1, k2, k3):
            assert np.allclose(k, 0, atol=1e-6)

    def test_p_three_quarters_is_fully_depolarizing(self):
        # For p = 3/4 the channel maps any state to I/2
        kraus = ch.DepolarizingChannel.compute_kraus_matrices(0.75)
        rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        out = sum(k @ rho @ np.conj(k.T) for k in kraus)
        assert np.allclose(out, np.eye(2) / 2, atol=1e-7)

    def test_p_one_uniform_pauli_channel(self):
        kraus = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
        assert np.allclose(kraus[0], 0, atol=1e-6)
        for k, pauli in zip(kraus[1:], (X, Y, Z)):
            assert np.allclose(k, pauli / np.sqrt(3))

    @pytest.mark.parametrize("p", [-0.01, 1.01])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.DepolarizingChannel.compute_kraus_matrices(p)

    def test_instance_kraus_matrices(self):
        op = ch.DepolarizingChannel(0.5, wires=0)
        for a, b in zip(op.kraus_matrices(), ch.DepolarizingChannel.compute_kraus_matrices(0.5)):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# BitFlip
# ---------------------------------------------------------------------------


class TestBitFlip:
    def test_class_attributes(self):
        assert ch.BitFlip.num_params == 1
        assert ch.BitFlip.num_wires == 1
        assert ch.BitFlip.grad_method == "A"
        assert ch.BitFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    def test_init(self):
        op = ch.BitFlip(0.5, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.5,)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.BitFlip(0.5, wires=[0, 1])

    def test_kraus_matrices_values(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(0.5)
        assert np.allclose(k0, np.sqrt(0.5 + EPS) * I2)
        assert np.allclose(k1, np.sqrt(0.5 + EPS) * X)

    @pytest.mark.parametrize("p", [0.0, 0.2, 0.5, 1.0])
    def test_trace_preserving(self, p):
        kraus = ch.BitFlip.compute_kraus_matrices(p)
        assert len(kraus) == 2
        assert is_trace_preserving(kraus)

    def test_p_zero_is_identity(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(0.0)
        assert np.allclose(k0, I2)
        assert np.allclose(k1, 0, atol=1e-6)

    def test_p_one_is_pauli_x(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(1.0)
        assert np.allclose(k0, 0, atol=1e-6)
        assert np.allclose(k1, X)

    @pytest.mark.parametrize("p", [-0.01, 1.01])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.BitFlip.compute_kraus_matrices(p)

    def test_instance_kraus_matrices(self):
        op = ch.BitFlip(0.5, wires=0)
        for a, b in zip(op.kraus_matrices(), ch.BitFlip.compute_kraus_matrices(0.5)):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# PhaseFlip
# ---------------------------------------------------------------------------


class TestPhaseFlip:
    def test_class_attributes(self):
        assert ch.PhaseFlip.num_params == 1
        assert ch.PhaseFlip.num_wires == 1
        assert ch.PhaseFlip.grad_method == "A"
        assert ch.PhaseFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    def test_init(self):
        op = ch.PhaseFlip(0.5, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.5,)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.PhaseFlip(0.5, wires=[0, 1])

    def test_kraus_matrices_values(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(0.5)
        assert np.allclose(k0, np.sqrt(0.5 + EPS) * I2)
        assert np.allclose(k1, np.sqrt(0.5 + EPS) * Z)

    @pytest.mark.parametrize("p", [0.0, 0.2, 0.5, 1.0])
    def test_trace_preserving(self, p):
        kraus = ch.PhaseFlip.compute_kraus_matrices(p)
        assert len(kraus) == 2
        assert is_trace_preserving(kraus)

    def test_p_zero_is_identity(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(0.0)
        assert np.allclose(k0, I2)
        assert np.allclose(k1, 0, atol=1e-6)

    def test_p_one_is_pauli_z(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(1.0)
        assert np.allclose(k0, 0, atol=1e-6)
        assert np.allclose(k1, Z)

    @pytest.mark.parametrize("p", [-0.01, 1.01])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.PhaseFlip.compute_kraus_matrices(p)

    def test_instance_kraus_matrices(self):
        op = ch.PhaseFlip(0.5, wires=0)
        for a, b in zip(op.kraus_matrices(), ch.PhaseFlip.compute_kraus_matrices(0.5)):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# ResetError
# ---------------------------------------------------------------------------


class TestResetError:
    def test_class_attributes(self):
        assert ch.ResetError.num_params == 2
        assert ch.ResetError.num_wires == 1
        assert ch.ResetError.grad_method == "F"

    def test_init(self):
        op = ch.ResetError(0.2, 0.3, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.2, 0.3)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.ResetError(0.2, 0.3, wires=[0, 1])

    def test_kraus_matrices_values(self):
        p0, p1 = 0.2, 0.3
        k0, k1, k2, k3, k4 = ch.ResetError.compute_kraus_matrices(p0, p1)
        assert np.allclose(k0, np.sqrt(1 - p0 - p1 + EPS) * I2)
        assert np.allclose(k1, np.sqrt(p0 + EPS) * np.array([[1, 0], [0, 0]]))
        assert np.allclose(k2, np.sqrt(p0 + EPS) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(k3, np.sqrt(p1 + EPS) * np.array([[0, 0], [1, 0]]))
        assert np.allclose(k4, np.sqrt(p1 + EPS) * np.array([[0, 0], [0, 1]]))

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0)])
    def test_trace_preserving(self, p0, p1):
        kraus = ch.ResetError.compute_kraus_matrices(p0, p1)
        assert len(kraus) == 5
        assert all(k.shape == (2, 2) for k in kraus)
        assert is_trace_preserving(kraus)

    def test_zero_probabilities_is_identity(self):
        kraus = ch.ResetError.compute_kraus_matrices(0.0, 0.0)
        assert np.allclose(kraus[0], I2)
        for k in kraus[1:]:
            assert np.allclose(k, 0, atol=1e-6)

    def test_p0_one_is_reset_to_zero(self):
        kraus = ch.ResetError.compute_kraus_matrices(1.0, 0.0)
        assert np.allclose(kraus[0], 0, atol=1e-6)
        assert np.allclose(kraus[1], np.array([[1, 0], [0, 0]]))
        assert np.allclose(kraus[2], np.array([[0, 1], [0, 0]]))
        assert np.allclose(kraus[3], 0, atol=1e-6)
        assert np.allclose(kraus[4], 0, atol=1e-6)

    @pytest.mark.parametrize("p0", [-0.1, 1.1])
    def test_invalid_p0(self, p0):
        with pytest.raises(ValueError, match=r"p_0 must be in the interval \[0,1\]"):
            ch.ResetError.compute_kraus_matrices(p0, 0.1)

    @pytest.mark.parametrize("p1", [-0.1, 1.1])
    def test_invalid_p1(self, p1):
        with pytest.raises(ValueError, match=r"p_1 must be in the interval \[0,1\]"):
            ch.ResetError.compute_kraus_matrices(0.1, p1)

    @pytest.mark.parametrize("p0,p1", [(0.6, 0.6), (0.5, 0.51), (1.0, 0.1)])
    def test_invalid_sum(self, p0, p1):
        with pytest.raises(ValueError, match=r"p_0 \+ p_1 must be in the interval \[0,1\]"):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    def test_instance_kraus_matrices(self):
        op = ch.ResetError(0.2, 0.3, wires=0)
        expected = ch.ResetError.compute_kraus_matrices(0.2, 0.3)
        for a, b in zip(op.kraus_matrices(), expected):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------


class TestPauliError:
    def test_class_attributes(self):
        assert ch.PauliError.num_params == 1
        assert ch.PauliError.num_wires is None
        assert ch.PauliError.resource_keys == {"operators"}

    def test_init_single_wire(self):
        op = ch.PauliError("X", 0.5, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.5,)
        assert op.hyperparameters["operators"] == "X"
        assert op.resource_params == {"operators": "X"}

    def test_init_multi_wire(self):
        op = ch.PauliError("XYZ", 0.3, wires=[0, 1, 2])
        assert op.wires == Wires([0, 1, 2])
        assert op.hyperparameters["operators"] == "XYZ"
        assert op.resource_params == {"operators": "XYZ"}

    def test_init_accepts_list_of_operators(self):
        op = ch.PauliError(["X", "Y"], 0.3, wires=[0, 1])
        assert op.hyperparameters["operators"] == ["X", "Y"]

    @pytest.mark.parametrize("ops", ["A", "x", "XYQ", "1", "XYA"])
    def test_invalid_operators(self, ops):
        wires = list(range(len(ops)))
        with pytest.raises(
            ValueError, match="The specified operators need to be either of 'I', 'X', 'Y' or 'Z'."
        ):
            ch.PauliError(ops, 0.5, wires=wires)

    def test_empty_operators_mismatch(self):
        # An empty operator string passes the alphabet check but fails the wire check.
        with pytest.raises(ValueError, match="The number of operators must match the number of wires"):
            ch.PauliError("", 0.5, wires=0)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_probability(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.PauliError("X", p, wires=0)

    def test_operator_wire_mismatch(self):
        with pytest.raises(ValueError, match="The number of operators must match the number of wires"):
            ch.PauliError("XY", 0.5, wires=0)
        with pytest.raises(ValueError, match="The number of operators must match the number of wires"):
            ch.PauliError("X", 0.5, wires=[0, 1])

    def test_kraus_matrices_single_wire_values(self):
        k0, k1 = ch.PauliError.compute_kraus_matrices(0.5, "X")
        assert np.allclose(k0, np.sqrt(0.5 + EPS) * I2)
        assert np.allclose(k1, np.sqrt(0.5 + EPS) * X)

    @pytest.mark.parametrize("ops", ["I", "X", "Y", "Z"])
    def test_kraus_matrices_all_single_qubit_paulis(self, ops):
        paulis = {"I": I2, "X": X, "Y": Y, "Z": Z}
        k0, k1 = ch.PauliError.compute_kraus_matrices(0.3, ops)
        assert np.allclose(k0, np.sqrt(0.7 + EPS) * I2)
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * paulis[ops])
        assert is_trace_preserving([k0, k1])

    def test_kraus_matrices_multi_wire_kron_order(self):
        ops = "XYZ"
        k0, k1 = ch.PauliError.compute_kraus_matrices(0.3, ops)
        assert k0.shape == (8, 8)
        assert k1.shape == (8, 8)
        expected = np.kron(np.kron(X, Y), Z)
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * expected)
        assert np.allclose(k0, np.sqrt(0.7 + EPS) * np.eye(8))

    def test_kraus_matrices_y_gives_complex(self):
        _, k1 = ch.PauliError.compute_kraus_matrices(0.3, "Y")
        assert np.iscomplexobj(k1)
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * Y)

    def test_kraus_matrices_without_y_is_real(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, k1 = ch.PauliError.compute_kraus_matrices(0.3, "X")
        assert not np.iscomplexobj(k1)

    @pytest.mark.parametrize("ops", ["I", "X", "Y", "Z", "XY", "ZZI", "XYZI"])
    def test_trace_preserving(self, ops):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.PauliError.compute_kraus_matrices(0.4, ops)
        assert len(kraus) == 2
        assert is_trace_preserving(kraus)

    def test_p_zero_is_identity(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k0, k1 = ch.PauliError.compute_kraus_matrices(0.0, "X")
        assert np.allclose(k0, I2)
        assert np.allclose(k1, 0, atol=1e-6)

    def test_p_one_is_pauli(self):
        k0, k1 = ch.PauliError.compute_kraus_matrices(1.0, "Z")
        assert np.allclose(k0, 0, atol=1e-6)
        assert np.allclose(k1, Z)

    def test_instance_kraus_matrices(self):
        op = ch.PauliError("XY", 0.3, wires=[0, 1])
        expected = ch.PauliError.compute_kraus_matrices(0.3, "XY")
        for a, b in zip(op.kraus_matrices(), expected):
            assert np.allclose(a, b)

    def test_flatten_and_unflatten(self):
        op = ch.PauliError("XY", 0.3, wires=[0, 1])
        data, metadata = op._flatten()
        assert data == (0.3,)
        assert metadata[0] == Wires([0, 1])
        new_op = ch.PauliError._unflatten(data, metadata)
        assert isinstance(new_op, ch.PauliError)
        assert new_op.wires == op.wires
        assert new_op.data == op.data
        assert new_op.hyperparameters["operators"] == "XY"

    def test_unflatten_from_manual_metadata(self):
        new_op = ch.PauliError._unflatten((0.25,), (Wires([0, 1]), (("operators", "XZ"),)))
        assert new_op.wires == Wires([0, 1])
        assert new_op.data == (0.25,)
        assert new_op.hyperparameters["operators"] == "XZ"

    def test_large_number_of_wires_warns(self):
        with pytest.warns(UserWarning, match="The resulting Kronecker matrices will have dimensions"):
            op = ch.PauliError("X" * 21, 0.5, wires=list(range(21)))
        assert len(op.wires) == 21

    def test_twenty_wires_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            op = ch.PauliError("X" * 20, 0.5, wires=list(range(20)))
        assert len(op.wires) == 20

    def test_warning_message_contains_dimensions(self):
        with pytest.warns(UserWarning) as record:
            ch.PauliError("X" * 21, 0.5, wires=list(range(21)))
        msg = str(record[0].message)
        assert "2097152 x 2097152" in msg
        assert "GB" in msg


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------


class TestQubitChannel:
    def test_class_attributes(self):
        assert ch.QubitChannel.grad_method is None
        assert ch.QubitChannel.resource_keys == set()

    def test_init_single_kraus(self):
        op = ch.QubitChannel([I2], wires=0)
        assert op.wires == Wires([0])
        assert len(op.data) == 1
        assert np.allclose(op.data[0], I2)
        assert op.num_params == 1

    def test_init_multiple_kraus(self):
        kraus = [I2 / np.sqrt(2), X / np.sqrt(2)]
        op = ch.QubitChannel(kraus, wires=0)
        assert len(op.data) == 2
        assert op.num_params == 2
        for a, b in zip(op.data, kraus):
            assert np.allclose(a, b)

    def test_init_multi_wire(self):
        op = ch.QubitChannel([np.eye(4)], wires=[0, 1])
        assert op.wires == Wires([0, 1])
        assert op.kraus_matrices()[0].shape == (4, 4)

    def test_kraus_matrices_roundtrip(self):
        kraus = ch.PhaseFlip.compute_kraus_matrices(0.5)
        op = ch.QubitChannel(kraus, wires=0)
        out = op.kraus_matrices()
        assert len(out) == len(kraus)
        for a, b in zip(out, kraus):
            assert np.allclose(a, b)

    def test_compute_kraus_matrices_static(self):
        k0, k1 = I2, X
        res = ch.QubitChannel.compute_kraus_matrices(k0, k1)
        assert isinstance(res, list)
        assert len(res) == 2
        assert np.allclose(res[0], k0)
        assert np.allclose(res[1], k1)

    def test_compute_kraus_matrices_empty(self):
        assert ch.QubitChannel.compute_kraus_matrices() == []

    def test_non_square_kraus_raises(self):
        with pytest.raises(
            ValueError,
            match="Only channels with the same input and output Hilbert space dimensions can be applied.",
        ):
            ch.QubitChannel([np.array([[1, 0, 0], [0, 1, 0]])], wires=0)

    def test_mismatched_shapes_raises(self):
        with pytest.raises(ValueError, match="All Kraus matrices must have the same shape."):
            ch.QubitChannel([I2, np.eye(3)], wires=0)

    def test_wrong_ndim_raises(self):
        with pytest.raises(
            ValueError,
            match=r"Dimension of all Kraus matrices must be \(2\*\*num_wires, 2\*\*num_wires\).",
        ):
            ch.QubitChannel([np.zeros((2, 2, 2))], wires=0)

    def test_non_trace_preserving_raises(self):
        with pytest.raises(ValueError, match="Only trace preserving channels can be applied."):
            ch.QubitChannel([np.array([[1.0, 0.0], [0.0, 0.0]])], wires=0)

    def test_trace_preserving_unnormalized_raises(self):
        with pytest.raises(ValueError, match="Only trace preserving channels can be applied."):
            ch.QubitChannel([np.eye(2) * 2.0], wires=0)

    def test_trace_preserving_complex_channel_ok(self):
        kraus = [np.array([[1, 0], [0, 1j]]) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
        op = ch.QubitChannel(kraus, wires=0)
        assert is_trace_preserving(op.kraus_matrices())

    def test_flatten(self):
        op = ch.QubitChannel([I2], wires=0)
        data, metadata = op._flatten()
        assert data == ((op.data[0],),)
        assert metadata == (Wires([0]), ())

    def test_unflatten_roundtrip(self):
        kraus = [I2 / np.sqrt(2), X / np.sqrt(2)]
        op = ch.QubitChannel(kraus, wires=0)
        data, metadata = op._flatten()
        new_op = ch.QubitChannel._unflatten(data, metadata)
        assert isinstance(new_op, ch.QubitChannel)
        assert new_op.wires == op.wires
        for a, b in zip(new_op.data, op.data):
            assert np.allclose(a, b)

    def test_primitive_bind_call_nested_list(self):
        op = ch.QubitChannel._primitive_bind_call([[I2]], wires=0)
        assert isinstance(op, ch.QubitChannel)
        assert op.wires == Wires([0])
        assert np.allclose(op.data[0], I2)

    def test_primitive_bind_call_multi_wire(self):
        op = ch.QubitChannel._primitive_bind_call([[np.eye(4)]], wires=[0, 1])
        assert isinstance(op, ch.QubitChannel)
        assert op.wires == Wires([0, 1])

    def test_primitive_bind_call_converts_wires(self):
        op = ch.QubitChannel._primitive_bind_call([[I2]], wires="a")
        assert op.wires == Wires(["a"])

    def test_resource_params_empty(self):
        assert ch.QubitChannel([I2], wires=0).resource_params == {}

    def test_no_matrix(self):
        assert not ch.QubitChannel([I2], wires=0).has_matrix


# ---------------------------------------------------------------------------
# ThermalRelaxationError
# ---------------------------------------------------------------------------


class TestThermalRelaxationError:
    def test_class_attributes(self):
        assert ch.ThermalRelaxationError.num_params == 4
        assert ch.ThermalRelaxationError.num_wires == 1
        assert ch.ThermalRelaxationError.grad_method == "F"

    def test_init(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        assert op.wires == Wires([0])
        assert op.data == (0.1, 1.2, 1.3, 0.1)
        assert op.parameters == [0.1, 1.2, 1.3, 0.1]

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=[0, 1])

    @pytest.mark.parametrize("pe", [-0.1, 1.1])
    def test_invalid_pe(self, pe):
        with pytest.raises(ValueError, match="pe must be between 0 and 1."):
            ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.2, 1.0, 0.1)

    def test_invalid_tg(self):
        with pytest.raises(ValueError, match=r"Invalid gate_time tg \(-0\.1 < 0\)"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, -0.1)

    @pytest.mark.parametrize("t1", [0.0, -1.0])
    def test_invalid_t1(self, t1):
        with pytest.raises(ValueError, match="Invalid T_1 relaxation time parameter: T_1 <= 0."):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, t1, 1.0, 0.1)

    @pytest.mark.parametrize("t2", [0.0, -1.0])
    def test_invalid_t2(self, t2):
        with pytest.raises(ValueError, match="Invalid T_2 relaxation time parameter: T_2 <= 0."):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, t2, 0.1)

    def test_t2_greater_than_two_t1(self):
        with pytest.raises(
            ValueError,
            match="Invalid T_2 relaxation time parameter: T_2 greater than 2 \\* T_1.",
        ):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.0001, 0.1)

    def test_t2_equal_two_t1_is_allowed(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.0, 0.1)
        assert len(kraus) == 6
        assert is_trace_preserving(kraus)

    def test_small_t2_branch_returns_six_matrices(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, 0.1)
        assert len(kraus) == 6
        assert all(k.shape == (2, 2) for k in kraus)
        assert is_trace_preserving(kraus)

    def test_small_t2_branch_values(self):
        pe, t1, t2, tg = 0.1, 1.2, 1.0, 0.1
        eT1 = np.exp(-tg / t1)
        p_reset = 1 - eT1
        eT2 = np.exp(-tg / t2)
        pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
        pr0 = (1 - pe) * p_reset
        pr1 = pe * p_reset
        pid = 1 - pz - pr0 - pr1
        k0, k1, k2, k3, k4, k5 = ch.ThermalRelaxationError.compute_kraus_matrices(
            pe, t1, t2, tg
        )
        assert np.allclose(k0, np.sqrt(pid + EPS) * I2)
        assert np.allclose(k1, np.sqrt(pz + EPS) * Z)
        assert np.allclose(k2, np.sqrt(pr0 + EPS) * np.array([[1, 0], [0, 0]]))
        assert np.allclose(k3, np.sqrt(pr0 + EPS) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(k4, np.sqrt(pr1 + EPS) * np.array([[0, 0], [1, 0]]))
        assert np.allclose(k5, np.sqrt(pr1 + EPS) * np.array([[0, 0], [0, 1]]))

    def test_t2_equal_t1_uses_small_t2_branch(self):
        # At t2 == t1, pz == 0 and the small-t2 branch is used.
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.2, 0.1)
        assert len(kraus) == 6
        assert np.allclose(kraus[1], 0, atol=1e-6)
        assert is_trace_preserving(kraus)

    def test_large_t2_branch_returns_six_matrices(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
        assert len(kraus) == 6
        assert all(k.shape == (2, 2) for k in kraus)
        assert is_trace_preserving(kraus)

    def test_large_t2_branch_last_two_are_zero(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
        assert np.allclose(kraus[4], 0)
        assert np.allclose(kraus[5], 0)

    @pytest.mark.parametrize("pe", [0.0, 0.25, 0.5, 0.75, 1.0])
    @pytest.mark.parametrize("t2", [0.5, 1.2, 1.5])
    def test_trace_preserving_grid(self, pe, t2):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.2, t2, 0.1)
        assert is_trace_preserving(kraus)

    def test_tg_zero_is_identity_small_t2(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, 0.0)
        assert np.allclose(kraus[0], I2)
        for k in kraus[1:]:
            assert np.allclose(k, 0, atol=1e-6)

    def test_tg_zero_is_identity_large_t2(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.0)
        assert np.allclose(kraus[3], I2)
        for i in (0, 1, 2, 4, 5):
            assert np.allclose(kraus[i], 0, atol=1e-6)

    def test_instance_kraus_matrices(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        expected = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
        for a, b in zip(op.kraus_matrices(), expected):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# Abstract-parameter branches (validations skipped for abstract values)
# ---------------------------------------------------------------------------


class TestAbstractParameterBranches:
    """When parameters are abstract (e.g. traced), range checks must be skipped."""

    @pytest.fixture
    def abstract_math(self, monkeypatch):
        monkeypatch.setattr(ch.np, "is_abstract", lambda x: True)
        yield

    def test_amplitude_damping_skips_check(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.AmplitudeDamping.compute_kraus_matrices(5.0)
        assert len(kraus) == 2

    def test_generalized_amplitude_damping_skips_checks(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(5.0, 5.0)
        assert len(kraus) == 4

    def test_phase_damping_skips_check(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.PhaseDamping.compute_kraus_matrices(5.0)
        assert len(kraus) == 2

    def test_depolarizing_skips_check(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.DepolarizingChannel.compute_kraus_matrices(5.0)
        assert len(kraus) == 4

    def test_bit_flip_skips_check(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.BitFlip.compute_kraus_matrices(5.0)
        assert len(kraus) == 2

    def test_phase_flip_skips_check(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.PhaseFlip.compute_kraus_matrices(5.0)
        assert len(kraus) == 2

    def test_reset_error_skips_checks(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.ResetError.compute_kraus_matrices(5.0, 5.0)
        assert len(kraus) == 5

    def test_pauli_error_skips_probability_check(self, abstract_math):
        op = ch.PauliError("X", 5.0, wires=0)
        assert op.data == (5.0,)

    def test_thermal_relaxation_skips_checks(self, abstract_math):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.ThermalRelaxationError.compute_kraus_matrices(5.0, -1.0, -1.0, -1.0)
        assert len(kraus) == 6

    def test_qubit_channel_skips_trace_preserving_check(self, abstract_math):
        op = ch.QubitChannel([np.array([[1.0, 0.0], [0.0, 0.0]])], wires=0)
        assert np.allclose(op.data[0], np.array([[1.0, 0.0], [0.0, 0.0]]))


# ---------------------------------------------------------------------------
# Integration with the default.mixed device
# ---------------------------------------------------------------------------


class TestDeviceIntegration:
    def test_amplitude_damping_on_excited_state(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(gamma):
            qml.PauliX(0)
            qml.AmplitudeDamping(gamma, wires=0)
            return qml.density_matrix(wires=0)

        rho = circuit(1.0)
        assert np.allclose(rho, np.array([[1.0, 0.0], [0.0, 0.0]]), atol=1e-7)

    def test_depolarizing_full_depolarization(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.DepolarizingChannel(0.75, wires=0)
            return qml.density_matrix(wires=0)

        assert np.allclose(circuit(), np.eye(2) / 2, atol=1e-7)

    def test_bit_flip_one_flips_state(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.BitFlip(1.0, wires=0)
            return qml.density_matrix(wires=0)

        assert np.allclose(circuit(), np.array([[0.0, 0.0], [0.0, 1.0]]), atol=1e-7)

    def test_phase_flip_one_kills_coherence(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.Hadamard(0)
            qml.PhaseFlip(1.0, wires=0)
            return qml.density_matrix(wires=0)

        expected = np.array([[0.5, -0.5], [-0.5, 0.5]])
        assert np.allclose(circuit(), expected, atol=1e-7)

    def test_phase_damping_one_kills_coherence(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.Hadamard(0)
            qml.PhaseDamping(1.0, wires=0)
            return qml.density_matrix(wires=0)

        expected = np.array([[0.5, 0.0], [0.0, 0.5]])
        assert np.allclose(circuit(), expected, atol=1e-7)

    def test_qubit_channel_matches_phase_flip(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.Hadamard(0)
            qml.QubitChannel(ch.PhaseFlip.compute_kraus_matrices(0.5), wires=0)
            return qml.density_matrix(wires=0)

        expected = np.array([[0.5, 0.0], [0.0, 0.5]])
        assert np.allclose(circuit(), expected, atol=1e-7)


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------


def choi_matrix(kraus):
    """Choi matrix of a channel in the column-major (vectorization) convention."""
    dim = kraus[0].shape[0]
    lam = np.zeros((dim * dim, dim * dim), dtype=complex)
    for k in kraus:
        v = k.reshape(-1, order="F")
        lam += np.outer(v, v.conj())
    return lam


def apply_channel(kraus, rho):
    """Apply a channel given by its Kraus matrices to a density matrix."""
    return sum(k @ rho @ np.conj(k.T) for k in kraus)


ALL_CHANNEL_INSTANCES = [
    pytest.param(lambda: ch.AmplitudeDamping(0.3, wires=0), id="AmplitudeDamping"),
    pytest.param(
        lambda: ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=0),
        id="GeneralizedAmplitudeDamping",
    ),
    pytest.param(lambda: ch.PhaseDamping(0.3, wires=0), id="PhaseDamping"),
    pytest.param(lambda: ch.DepolarizingChannel(0.3, wires=0), id="DepolarizingChannel"),
    pytest.param(lambda: ch.BitFlip(0.3, wires=0), id="BitFlip"),
    pytest.param(lambda: ch.PhaseFlip(0.3, wires=0), id="PhaseFlip"),
    pytest.param(lambda: ch.ResetError(0.2, 0.3, wires=0), id="ResetError"),
    pytest.param(lambda: ch.PauliError("XY", 0.3, wires=[0, 1]), id="PauliError"),
    pytest.param(
        lambda: ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0),
        id="ThermalRelaxationError",
    ),
]


class TestCrossCuttingInvariants:
    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_kraus_matrices_are_square_and_trace_preserving(self, make_op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = make_op()
            kraus = op.kraus_matrices()
        assert len(kraus) >= 2
        assert all(isinstance(k, np.ndarray) for k in kraus)
        assert all(k.ndim == 2 and k.shape[0] == k.shape[1] for k in kraus)
        assert is_trace_preserving(kraus)

    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_kraus_matrices_returns_list(self, make_op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert isinstance(make_op().kraus_matrices(), list)

    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_flatten_unflatten_roundtrip(self, make_op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = make_op()
            new_op = type(op)._unflatten(*op._flatten())
            assert type(new_op) is type(op)
            assert new_op.wires == op.wires
            assert new_op.data == op.data
            assert new_op.hyperparameters == op.hyperparameters
            for a, b in zip(new_op.kraus_matrices(), op.kraus_matrices()):
                assert np.allclose(a, b)

    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_name_matches_class_name(self, make_op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = make_op()
        assert op.name == type(op).__name__

    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_map_wires_preserves_parameters_and_hyperparameters(self, make_op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = make_op()
            mapping = {w: f"w{i}" for i, w in enumerate(op.wires)}
            mapped = op.map_wires(mapping)
        assert mapped.wires == Wires([f"w{i}" for i in range(len(op.wires))])
        assert mapped.data == op.data
        assert mapped.hyperparameters == op.hyperparameters

    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_channel_is_completely_positive(self, make_op):
        # A valid channel must have a positive semidefinite Choi matrix.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = make_op().kraus_matrices()
        choi = choi_matrix(kraus)
        assert np.allclose(choi, np.conj(choi.T))
        eigs = np.linalg.eigvalsh(choi)
        assert np.min(eigs) > -1e-7

    @pytest.mark.parametrize("make_op", ALL_CHANNEL_INSTANCES)
    def test_channel_preserves_trace_of_density_matrix(self, make_op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = make_op().kraus_matrices()
        dim = kraus[0].shape[0]
        rho = np.eye(dim, dtype=complex) / dim
        out = apply_channel(kraus, rho)
        assert np.isclose(np.trace(out), 1.0, atol=1e-7)
        assert np.allclose(out, np.conj(out.T), atol=1e-7)

    def test_channel_abstract_base_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            Channel()

    def test_channel_base_compute_kraus_matrices_not_implemented(self):
        with pytest.raises(NotImplementedError):
            Channel.compute_kraus_matrices()

    def test_qubit_channels_is_a_set_and_all_is_a_list(self):
        assert isinstance(ch.__qubit_channels__, set)
        assert isinstance(ch.__all__, list)

    def test_all_classes_define_compute_kraus_matrices(self):
        for name in ch.__qubit_channels__:
            cls = getattr(ch, name)
            assert callable(cls.compute_kraus_matrices)
            assert cls.compute_kraus_matrices is not Channel.compute_kraus_matrices


# ---------------------------------------------------------------------------
# Channel action semantics
# ---------------------------------------------------------------------------


class TestChannelActionSemantics:
    def test_amplitude_damping_decays_excited_population(self):
        gamma = 0.3
        kraus = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        rho = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
        out = apply_channel(kraus, rho)
        assert np.isclose(out[0, 0], gamma, atol=1e-7)
        assert np.isclose(out[1, 1], 1 - gamma, atol=1e-7)
        assert np.isclose(out[0, 1], 0.0, atol=1e-7)

    def test_amplitude_damping_preserves_ground_state(self):
        kraus = ch.AmplitudeDamping.compute_kraus_matrices(0.7)
        rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        assert np.allclose(apply_channel(kraus, rho), rho, atol=1e-7)

    def test_generalized_amplitude_damping_fixed_point(self):
        p = 0.6
        kraus = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, p)
        rho = np.diag([1 - p, p]).astype(complex)
        assert np.allclose(apply_channel(kraus, rho), rho, atol=1e-7)

    def test_phase_damping_decays_coherence_only(self):
        gamma = 0.3
        kraus = ch.PhaseDamping.compute_kraus_matrices(gamma)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = apply_channel(kraus, rho)
        assert np.isclose(out[0, 0], 0.5, atol=1e-7)
        assert np.isclose(out[1, 1], 0.5, atol=1e-7)
        assert np.isclose(out[0, 1], 0.5 * np.sqrt(1 - gamma + EPS), atol=1e-7)

    def test_depolarizing_matches_pauli_mixture(self):
        p = 0.2
        kraus = ch.DepolarizingChannel.compute_kraus_matrices(p)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = apply_channel(kraus, rho)
        expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
        assert np.allclose(out, expected, atol=1e-7)

    def test_bit_flip_mixture(self):
        p = 0.25
        kraus = ch.BitFlip.compute_kraus_matrices(p)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = apply_channel(kraus, rho)
        expected = (1 - p) * rho + p * (X @ rho @ X)
        assert np.allclose(out, expected, atol=1e-7)

    def test_phase_flip_mixture(self):
        p = 0.25
        kraus = ch.PhaseFlip.compute_kraus_matrices(p)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = apply_channel(kraus, rho)
        expected = (1 - p) * rho + p * (Z @ rho @ Z)
        assert np.allclose(out, expected, atol=1e-7)

    def test_reset_error_p1_one_resets_to_one(self):
        kraus = ch.ResetError.compute_kraus_matrices(0.0, 1.0)
        rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
        out = apply_channel(kraus, rho)
        assert np.allclose(out, np.array([[0.0, 0.0], [0.0, 1.0]]), atol=1e-6)

    def test_reset_error_p0_one_resets_to_zero(self):
        kraus = ch.ResetError.compute_kraus_matrices(1.0, 0.0)
        rho = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
        out = apply_channel(kraus, rho)
        assert np.allclose(out, np.array([[1.0, 0.0], [0.0, 0.0]]), atol=1e-6)

    def test_pauli_error_mixture_single_qubit(self):
        p = 0.25
        kraus = ch.PauliError.compute_kraus_matrices(p, "Y")
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        out = apply_channel(kraus, rho)
        expected = (1 - p) * rho + p * (Y @ rho @ Y)
        assert np.allclose(out, expected, atol=1e-7)

    def test_pauli_error_mixture_two_qubits(self):
        p = 0.25
        kraus = ch.PauliError.compute_kraus_matrices(p, "XZ")
        rho = np.eye(4, dtype=complex) / 4
        out = apply_channel(kraus, rho)
        op = np.kron(X, Z)
        expected = (1 - p) * rho + p * (op @ rho @ op)
        assert np.allclose(out, expected, atol=1e-7)

    def test_thermal_relaxation_choi_matches_documented_formula(self):
        pe, t1, t2, tg = 0.1, 1.2, 1.3, 0.1
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        eT1 = np.exp(-tg / t1)
        p_reset = 1 - eT1
        eT2 = np.exp(-tg / t2)
        expected = np.array(
            [
                [1 - pe * p_reset, 0, 0, eT2],
                [0, pe * p_reset, 0, 0],
                [0, 0, (1 - pe) * p_reset, 0],
                [eT2, 0, 0, 1 - (1 - pe) * p_reset],
            ]
        )
        assert np.allclose(choi_matrix(kraus), expected, atol=1e-7)

    def test_thermal_relaxation_choi_matches_documented_formula_small_t2(self):
        pe, t1, t2, tg = 0.1, 1.2, 0.8, 0.1
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        eT1 = np.exp(-tg / t1)
        p_reset = 1 - eT1
        eT2 = np.exp(-tg / t2)
        expected = np.array(
            [
                [1 - pe * p_reset, 0, 0, eT2],
                [0, pe * p_reset, 0, 0],
                [0, 0, (1 - pe) * p_reset, 0],
                [eT2, 0, 0, 1 - (1 - pe) * p_reset],
            ]
        )
        assert np.allclose(choi_matrix(kraus), expected, atol=1e-7)

    def test_thermal_relaxation_larger_tg_more_relaxation(self):
        # Increasing the gate time should shrink the identity-like Kraus weight.
        k_small = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, 0.1)
        k_large = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, 0.5)
        assert np.linalg.norm(k_large[0]) < np.linalg.norm(k_small[0])

    def test_qubit_channel_matches_explicit_kraus_action(self):
        kraus = [np.array([[1, 0], [0, 1j]]) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
        op = ch.QubitChannel(kraus, wires=0)
        rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
        out = apply_channel(op.kraus_matrices(), rho)
        expected = apply_channel(kraus, rho)
        assert np.allclose(out, expected, atol=1e-7)


# ---------------------------------------------------------------------------
# Additional constructor / edge-case coverage
# ---------------------------------------------------------------------------


class TestAdditionalEdgeCases:
    def test_data_mutation_changes_kraus_matrices(self):
        op = ch.BitFlip(0.0, wires=0)
        assert np.allclose(op.kraus_matrices()[0], I2)
        op.data = (1.0,)
        assert np.allclose(op.kraus_matrices()[1], X)

    def test_qubit_channel_accepts_tuple_of_kraus(self):
        op = ch.QubitChannel((I2,), wires=0)
        assert len(op.data) == 1
        assert np.allclose(op.data[0], I2)

    def test_qubit_channel_accepts_wires_object(self):
        op = ch.QubitChannel([I2], wires=Wires([5]))
        assert op.wires == Wires([5])

    def test_qubit_channel_two_wire_channel(self):
        kraus = [
            np.kron(I2, I2) / np.sqrt(2),
            np.kron(I2, X) / np.sqrt(2),
        ]
        op = ch.QubitChannel(kraus, wires=[0, 1])
        assert op.kraus_matrices()[0].shape == (4, 4)
        assert is_trace_preserving(op.kraus_matrices())

    def test_qubit_channel_empty_list_raises(self):
        with pytest.raises(ValueError):
            ch.QubitChannel([], wires=0)

    def test_qubit_channel_shape_mismatch_checked_before_ndim(self):
        with pytest.raises(ValueError, match="All Kraus matrices must have the same shape."):
            ch.QubitChannel([I2, np.zeros((2, 2, 2))], wires=0)

    def test_qubit_channel_non_square_second_matrix_raises(self):
        with pytest.raises(
            ValueError,
            match="Only channels with the same input and output Hilbert space dimensions can be applied.",
        ):
            ch.QubitChannel([I2, np.zeros((2, 3))], wires=0)

    def test_qubit_channel_primitive_bind_call_with_wires_object(self):
        op = ch.QubitChannel._primitive_bind_call([[I2]], wires=Wires([0]))
        assert isinstance(op, ch.QubitChannel)
        assert op.wires == Wires([0])

    def test_qubit_channel_primitive_bind_call_ignores_id(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = ch.QubitChannel._primitive_bind_call([[I2]], wires=0, id="ignored")
        assert isinstance(op, ch.QubitChannel)
        assert op.wires == Wires([0])

    def test_pauli_error_tuple_operators(self):
        op = ch.PauliError(("X", "Y"), 0.3, wires=[0, 1])
        assert op.hyperparameters["operators"] == ("X", "Y")
        assert np.allclose(op.kraus_matrices()[1], np.sqrt(0.3 + EPS) * np.kron(X, Y))

    def test_pauli_error_string_wire_labels(self):
        op = ch.PauliError("XY", 0.3, wires=["a", "b"])
        assert op.wires == Wires(["a", "b"])
        assert op.kraus_matrices()[1].shape == (4, 4)

    def test_pauli_error_repeated_operators(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, k1 = ch.PauliError.compute_kraus_matrices(0.3, "XX")
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * np.kron(X, X))

    def test_pauli_error_identity_multi_wire(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k0, k1 = ch.PauliError.compute_kraus_matrices(0.3, "II")
        assert np.allclose(k0, np.sqrt(0.7 + EPS) * np.eye(4))
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * np.eye(4))

    def test_pauli_error_numpy_scalar_probability(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k0, k1 = ch.PauliError.compute_kraus_matrices(np.float64(0.3), "X")
        assert np.allclose(k0, np.sqrt(0.7 + EPS) * I2)
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * X)

    def test_pauli_error_unflatten_with_list_operators(self):
        op = ch.PauliError._unflatten(
            (0.3,), (Wires([0, 1]), (("operators", ["X", "Y"]),))
        )
        assert op.hyperparameters["operators"] == ["X", "Y"]
        assert op.kraus_matrices()[1].shape == (4, 4)

    def test_pauli_error_p_one_multi_wire(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k0, k1 = ch.PauliError.compute_kraus_matrices(1.0, "XZ")
        assert np.allclose(k0, 0, atol=1e-6)
        assert np.allclose(k1, np.kron(X, Z))

    def test_amplitude_damping_int_parameter(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0)
        assert np.allclose(k0, I2)
        assert np.allclose(k1, 0, atol=1e-6)

    def test_depolarizing_int_parameter(self):
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(0)
        assert np.allclose(k0, I2)
        for k in (k1, k2, k3):
            assert np.allclose(k, 0, atol=1e-6)

    def test_reset_error_numpy_scalar_parameters(self):
        kraus = ch.ResetError.compute_kraus_matrices(np.array(0.2), np.array(0.3))
        assert len(kraus) == 5
        assert is_trace_preserving(kraus)

    def test_thermal_relaxation_pe_zero_and_one_trace_preserving(self):
        for pe in (0.0, 1.0):
            for t2 in (0.5, 1.5):
                kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.2, t2, 0.1)
                assert is_trace_preserving(kraus)

    def test_thermal_relaxation_large_t2_pe_one_first_matrix(self):
        # With pe == 1 the reset-to-1 weight vanishes in the large-t2 branch.
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(1.0, 1.2, 1.3, 0.1)
        assert np.allclose(kraus[1], 0, atol=1e-6)
        assert np.linalg.norm(kraus[0]) > 0

    def test_thermal_relaxation_large_t2_pe_zero_first_matrix(self):
        # With pe == 0 the reset-to-0 weight vanishes in the large-t2 branch.
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.0, 1.2, 1.3, 0.1)
        assert np.allclose(kraus[0], 0, atol=1e-6)
        assert np.linalg.norm(kraus[1]) > 0

    @pytest.mark.parametrize(
        "cls,args",
        [
            (ch.AmplitudeDamping, ()),
            (ch.GeneralizedAmplitudeDamping, ()),
            (ch.PhaseDamping, ()),
            (ch.DepolarizingChannel, ()),
            (ch.BitFlip, ()),
            (ch.PhaseFlip, ()),
            (ch.ResetError, ()),
            (ch.ThermalRelaxationError, ()),
        ],
    )
    def test_grad_recipe_none_for_finite_difference_channels(self, cls, args):
        if cls.grad_method == "F":
            assert cls.grad_recipe is None

    def test_analytic_grad_recipe_for_pauli_channels(self):
        expected = ([[1, 0, 1], [-1, 0, 0]],)
        for cls in (ch.DepolarizingChannel, ch.BitFlip, ch.PhaseFlip):
            assert cls.grad_method == "A"
            assert cls.grad_recipe == expected

    def test_qubit_channel_grad_method_none(self):
        assert ch.QubitChannel.grad_method is None


# ---------------------------------------------------------------------------
# Final refinement: exports, positional wires, hyperparameter plumbing
# ---------------------------------------------------------------------------


class TestExportsAndPlumbing:
    @pytest.mark.parametrize("name", sorted(ch.__qubit_channels__))
    def test_top_level_pennylane_reexport(self, name):
        assert getattr(qml, name) is getattr(ch, name)

    def test_module_accessible_from_qml_ops(self):
        assert qml.ops.channel is ch

    def test_pauli_error_kraus_uses_hyperparameters(self):
        # kraus_matrices() forwards self.hyperparameters to compute_kraus_matrices
        op = ch.PauliError("X", 0.3, wires=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            default = op.kraus_matrices()
            op.hyperparameters["operators"] = "Z"
            changed = op.kraus_matrices()
        assert np.allclose(default[1], np.sqrt(0.3 + EPS) * X)
        assert np.allclose(changed[1], np.sqrt(0.3 + EPS) * Z)

    def test_qubit_channel_kraus_uses_data(self):
        op = ch.QubitChannel([I2], wires=0)
        assert np.allclose(op.kraus_matrices()[0], I2)
        op.data = (X,)
        assert np.allclose(op.kraus_matrices()[0], X)

    def test_qubit_channel_primitive_bind_call_positional_wires(self):
        op = ch.QubitChannel._primitive_bind_call([[I2]], 0)
        assert isinstance(op, ch.QubitChannel)
        assert op.wires == Wires([0])

    def test_qubit_channel_primitive_bind_call_positional_multi_wires(self):
        op = ch.QubitChannel._primitive_bind_call([[np.eye(4)]], [0, 1])
        assert isinstance(op, ch.QubitChannel)
        assert op.wires == Wires([0, 1])

    def test_pauli_error_list_operators_compute_kraus_matrices(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k0, k1 = ch.PauliError.compute_kraus_matrices(0.3, ["X", "Y"])
        assert k0.shape == (4, 4)
        assert np.allclose(k1, np.sqrt(0.3 + EPS) * np.kron(X, Y))

    def test_pauli_error_empty_operators_empty_wires(self):
        # Zero operators on zero wires is consistent and yields 1x1 Kraus matrices.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op = ch.PauliError("", 0.5, wires=[])
        assert len(op.wires) == 0
        kraus = op.kraus_matrices()
        assert len(kraus) == 2
        assert all(k.shape == (1, 1) for k in kraus)
        assert is_trace_preserving(kraus)

    def test_pauli_error_operators_alphabet_allowed_chars(self):
        for ops in ("I", "X", "Y", "Z", "IXYZ", "ZZZZ", "IIII"):
            op = ch.PauliError(ops, 0.5, wires=list(range(len(ops))))
            assert op.hyperparameters["operators"] == ops

    def test_channel_instances_are_hashable(self):
        op = ch.BitFlip(0.5, wires=0)
        assert isinstance(hash(op), int)

    def test_kraus_matrices_are_independent_copies(self):
        # Mutating a returned Kraus matrix must not corrupt the channel definition.
        op = ch.QubitChannel([I2], wires=0)
        out = op.kraus_matrices()
        out[0][0, 0] = 99.0
        assert np.allclose(op.kraus_matrices()[0], I2)

    def test_thermal_relaxation_returns_fresh_matrices_each_call(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        first = op.kraus_matrices()
        second = op.kraus_matrices()
        assert len(first) == len(second) == 6
        for a, b in zip(first, second):
            assert np.allclose(a, b)
            assert a is not b

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane import math as pmath
from pennylane.operation import Channel
from pennylane.wires import Wires

def _apply_kraus(kraus, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi(kraus, d):
    """Choi matrix of a channel given Kraus operators (d x d)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus(kraus, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = out
    return J

def _complex_rho(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_pauli_error_y_imaginary_phase_nonzero_s1_1():
    """L649: p = (1 + 0j) * p must produce a genuinely complex Kraus matrix
    when 'Y' is in operators, with nonzero imaginary entries quantitatively
    matching the exact Pauli-Y Kronecker product."""
    p = 0.37
    operators = ['Y']
    kraus = ch.PauliError.compute_kraus_matrices(p, operators)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    K1 = np.asarray(K1)
    assert np.iscomplexobj(K1)
    assert np.max(np.abs(K1.imag)) > 0.1, 'Imaginary part collapsed to zero!'
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = np.sqrt(p) * Y
    np.testing.assert_allclose(K1, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1[0, 1], -1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1[1, 0], 1j * np.sqrt(p), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_multi_qubit_y_phase_and_trace_preserving_s1_2():
    """Multi-qubit PauliError with odd number of Y factors: verify exact
    Kronecker product including imaginary phases and trace preservation."""
    p = 0.23
    operators = ['X', 'Y', 'Z']
    kraus = ch.PauliError.compute_kraus_matrices(p, operators)
    K0, K1 = kraus
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected_pauli = np.kron(np.kron(X, Y), Z)
    np.testing.assert_allclose(K1, np.sqrt(p) * expected_pauli, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(8), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.asarray(K1).imag)) > 0.1
    Ksum = np.asarray(K0).conj().T @ np.asarray(K0) + np.asarray(K1).conj().T @ np.asarray(K1)
    np.testing.assert_allclose(Ksum, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_no_y_real_kraus_s1_3():
    """When no Y is present, Kraus matrices should be real (no forced complex)."""
    p = 0.41
    kraus = ch.PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    K0, K1 = kraus
    assert not np.iscomplexobj(np.asarray(K0))
    assert not np.iscomplexobj(np.asarray(K1))
    X = np.array([[0, 1], [1, 0]], dtype=float)
    Z = np.array([[1, 0], [0, -1]], dtype=float)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.kron(X, Z), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_channel_action_complex_rho_s1_4():
    """Apply PauliError channel (with Y) to a complex non-diagonal rho and
    verify against explicit Kraus action."""
    p = 0.29
    operators = ['Y', 'X']
    kraus = ch.PauliError.compute_kraus_matrices(p, operators)
    rho = _complex_rho(4, seed=7)
    out = _apply_kraus(kraus, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    P = np.kron(Y, X)
    expected = (1 - p) * rho + p * (P @ rho @ P.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_validation_errors_s1_5():
    """PauliError constructor validation contracts."""
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        ch.PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        ch.PauliError(['X', 'Y'], 0.1, wires=[0])

def test_qsc_r1_pauli_error_resource_params_and_unflatten_s1_6():
    """resource_params and _unflatten round-trip."""
    op = ch.PauliError(['X', 'Y'], 0.2, wires=[0, 1])
    rp = op.resource_params
    assert rp == {'operators': ['X', 'Y']}
    rebuilt = ch.PauliError._unflatten(op.data, (op.wires, (('operators', ['X', 'Y']),)))
    assert rebuilt.hyperparameters['operators'] == ['X', 'Y']
    np.testing.assert_allclose(rebuilt.data[0], 0.2)

def test_qsc_r1_amplitude_damping_kraus_and_action_s1_7():
    gamma = 0.37
    kraus = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    Ksum = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(Ksum, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=11)
    out = _apply_kraus(kraus, rho)
    expected = np.array([[rho[0, 0] + gamma * rho[1, 1], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], (1 - gamma) * rho[1, 1]]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_validation_s1_8():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(1.2)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_generalized_amplitude_damping_kraus_s1_9():
    gamma, p = (0.31, 0.42)
    kraus = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    Ksum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Ksum, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=13)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_validation_s1_10():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.2)

def test_qsc_r1_phase_damping_kraus_and_action_s1_11():
    gamma = 0.44
    kraus = ch.PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=17)
    out = _apply_kraus(kraus, rho)
    expected = np.array([[rho[0, 0], np.sqrt(1 - gamma) * rho[0, 1]], [np.sqrt(1 - gamma) * rho[1, 0], rho[1, 1]]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_validation_s1_12():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r1_depolarizing_kraus_and_action_s1_13():
    p = 0.27
    kraus = ch.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.asarray(K2).imag)) > 0.1
    Ksum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Ksum, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=19)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_validation_s1_14():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_r1_bitflip_kraus_and_action_s1_15():
    p = 0.33
    kraus = ch.BitFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=23)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bitflip_validation_s1_16():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.BitFlip.compute_kraus_matrices(-0.5)

def test_qsc_r1_phaseflip_kraus_and_action_s1_17():
    p = 0.28
    kraus = ch.PhaseFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=29)
    out = _apply_kraus(kraus, rho)
    Z = np.diag([1.0, -1.0]).astype(complex)
    expected = (1 - p) * rho + p * (Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseflip_validation_s1_18():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PhaseFlip.compute_kraus_matrices(1.5)

def test_qsc_r1_reset_error_kraus_and_action_s1_19():
    p0, p1 = (0.21, 0.17)
    kraus = ch.ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0, K1, K2, K3, K4 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    Ksum = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(Ksum, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=31)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reset_error_validation_s1_20():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.1, -0.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.7, 0.6)

def test_qsc_r1_qubit_channel_arbitrary_kraus_s1_21():
    """QubitChannel with a complex unitary Kraus (single Kraus = unitary channel)."""
    U = _complex_unitary(2, seed=37)
    op = ch.QubitChannel([U], wires=[0])
    kraus = ch.QubitChannel.compute_kraus_matrices(U)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0], U, rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=41)
    out = _apply_kraus(kraus, rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_validation_s1_22():
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        ch.QubitChannel([np.ones((2, 3))], wires=[0])
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        ch.QubitChannel([np.eye(2), np.eye(4)], wires=[0])
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        ch.QubitChannel([0.5 * np.eye(2)], wires=[0])

def test_qsc_r1_thermal_relaxation_small_t2_s1_23():
    """t2 <= t1 branch: 6 Kraus operators, trace preserving."""
    pe, t1, t2, tg = (0.1, 10.0, 5.0, 1.0)
    kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    Ksum = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus))
    np.testing.assert_allclose(Ksum, np.eye(2), rtol=1e-06, atol=1e-07)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    np.testing.assert_allclose(kraus[0], np.sqrt(pid) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[1], np.sqrt(pz) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[2], np.sqrt(pr0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[3], np.sqrt(pr0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[4], np.sqrt(pr1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[5], np.sqrt(pr1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=47)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s1_24():
    """t2 > t1 branch: 6 Kraus operators, trace preserving."""
    pe, t1, t2, tg = (0.2, 5.0, 8.0, 1.0)
    kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    Ksum = sum((np.asarray(K).conj().T @ np.asarray(K) for K in kraus))
    np.testing.assert_allclose(Ksum, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[4], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[5], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    rho = _complex_rho(2, seed=53)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_validation_s1_25():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time tg'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 3.0, 1.0)

def test_qsc_r1_channel_instances_are_channels_s1_26():
    """All channel classes instantiate as Channel subclasses with correct wires."""
    instances = [ch.AmplitudeDamping(0.1, wires=[0]), ch.GeneralizedAmplitudeDamping(0.1, 0.2, wires=[0]), ch.PhaseDamping(0.1, wires=[0]), ch.DepolarizingChannel(0.1, wires=[0]), ch.BitFlip(0.1, wires=[0]), ch.PhaseFlip(0.1, wires=[0]), ch.ResetError(0.1, 0.1, wires=[0]), ch.PauliError(['X'], 0.1, wires=[0]), ch.QubitChannel([np.eye(2)], wires=[0]), ch.ThermalRelaxationError(0.1, 10.0, 5.0, 1.0, wires=[0])]
    for op in instances:
        assert isinstance(op, Channel)
        assert op.wires == Wires([0])

def test_qsc_r1_qubit_channels_set_complete_s1_27():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert ch.__qubit_channels__ == expected
    assert set(ch.__all__) == expected

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane import math as pmath
from pennylane.operation import Channel
from pennylane.wires import Wires

def _apply_kraus_s2(kraus, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi_s2(kraus, d):
    """Choi matrix of a channel given Kraus operators (d x d)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus_s2(kraus, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = out
    return J

def _complex_rho_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_qubit_channel_flatten_roundtrip_s2_1():
    U = _complex_unitary_s2(2, seed=43)
    op = ch.QubitChannel([U], wires=[0])
    data, meta = op._flatten()
    assert len(data) == 1
    kraus = data[0]
    while isinstance(kraus, tuple) and len(kraus) == 1:
        kraus = kraus[0]
    kraus = np.asarray(kraus, dtype=complex)
    assert kraus.shape == (2, 2)
    np.testing.assert_allclose(kraus, U, rtol=1e-06, atol=1e-07)
    assert meta[0] == op.wires

# === Segment 3 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane import math as pmath
from pennylane.operation import Channel
from pennylane.wires import Wires

def _channel_action(kraus, rho):
    """Apply a Kraus channel to a density matrix: sum_i K_i rho K_i^dagger."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi_s3(kraus, d):
    """Choi matrix of a channel given Kraus operators (unnormalized convention)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        vec = K.reshape(-1)
        choi = choi + np.outer(vec, vec.conj())
    return choi

def _random_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_unitary(d, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_pauli_error_complex_phase_nonzero_imaginary_s3_1():
    """L649 `p = (1 + 0j) * p` must produce genuinely complex Kraus matrices
    with nonzero imaginary parts when 'Y' is present, and the channel action
    must match the exact analytical Pauli-mixture formula."""
    p = 0.37
    operators = ['X', 'Y', 'Z']
    kraus = ch.PauliError.compute_kraus_matrices(p, operators)
    assert len(kraus) == 2
    K0, K1 = [np.asarray(K, dtype=complex) for K in kraus]
    assert np.max(np.abs(K1.imag)) > 1e-06, 'K1 imaginary part collapsed to zero'
    assert np.max(np.abs(K0.imag)) < 1e-12
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    P_ref = np.kron(np.kron(X, Y), Z)
    K0_ref = np.sqrt(1 - p) * np.eye(8, dtype=complex)
    K1_ref = np.sqrt(p) * P_ref
    np.testing.assert_allclose(K0, K0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, K1_ref, rtol=1e-06, atol=1e-07)
    imag_entries = K1.imag[np.abs(K1.imag) > 1e-09]
    assert imag_entries.size > 0
    np.testing.assert_allclose(np.abs(imag_entries), np.sqrt(p), rtol=1e-06, atol=1e-07)
    rho = _random_density(8, seed=11)
    out = _channel_action(kraus, rho)
    expected = (1 - p) * rho + p * (P_ref @ rho @ P_ref.conj().T)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_single_y_odd_imaginary_s3_2():
    """Odd number of Y factors (single 'Y') must also yield nonzero imaginary
    Kraus entries and correct channel action."""
    p = 0.23
    kraus = ch.PauliError.compute_kraus_matrices(p, ['Y'])
    K0, K1 = [np.asarray(K, dtype=complex) for K in kraus]
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 1e-06
    np.testing.assert_allclose(K1[0, 1], -1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1[1, 0], 1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    out = _channel_action(kraus, rho)
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_no_y_real_kraus_s3_3():
    """Without 'Y', the Kraus matrices should remain real (no forced complex cast)."""
    p = 0.41
    kraus = ch.PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    K0, K1 = [np.asarray(K) for K in kraus]
    assert np.max(np.abs(np.imag(K1))) < 1e-12
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.kron(X, Z), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_non_numpy_interface_cast_s3_4(monkeypatch):
    """Exercise line 651 (`p = np.cast_like(p, 1j)`) by reporting a non-numpy
    interface while still using numpy arrays for the actual computation."""
    p = 0.29
    operators = ['X', 'Y']
    orig_get_interface = pmath.get_interface
    orig_cast_like = pmath.cast_like

    def fake_get_interface(*args, **kwargs):
        return 'autograd'

    def fake_cast_like(x, y):
        return np.asarray(x, dtype=complex)
    monkeypatch.setattr(pmath, 'get_interface', fake_get_interface)
    monkeypatch.setattr(pmath, 'cast_like', fake_cast_like)
    try:
        kraus = ch.PauliError.compute_kraus_matrices(p, operators)
    finally:
        monkeypatch.setattr(pmath, 'get_interface', orig_get_interface)
        monkeypatch.setattr(pmath, 'cast_like', orig_cast_like)
    assert len(kraus) == 2
    K0, K1 = [np.asarray(K, dtype=complex) for K in kraus]
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.kron(X, Y), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 1e-06

def test_qsc_r2_amplitude_damping_complex_state_action_s3_5():
    """AmplitudeDamping action on a complex superposition state matches the
    exact analytical formula."""
    gamma = 0.31
    kraus = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = [np.asarray(K, dtype=complex) for K in kraus]
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = _channel_action(kraus, rho)
    expected = np.array([[abs(psi[0]) ** 2 + gamma * abs(psi[1]) ** 2, np.sqrt(1 - gamma) * psi[0] * psi[1].conj()], [np.sqrt(1 - gamma) * psi[1] * psi[0].conj(), (1 - gamma) * abs(psi[1]) ** 2]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_damping_preserves_populations_s3_6():
    """PhaseDamping must preserve populations and damp coherences by sqrt(1-gamma)."""
    gamma = 0.27
    kraus = ch.PhaseDamping.compute_kraus_matrices(gamma)
    rho = _random_density(2, seed=23)
    out = _channel_action(kraus, rho)
    np.testing.assert_allclose(np.diag(out), np.diag(rho), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 1], np.sqrt(1 - gamma) * rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1, 0], np.sqrt(1 - gamma) * rho[1, 0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_bitflip_phaseflip_actions_s3_7():
    """BitFlip and PhaseFlip channel actions on complex states."""
    p = 0.33
    rho = _random_density(2, seed=29)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    bf = ch.BitFlip.compute_kraus_matrices(p)
    out_bf = _channel_action(bf, rho)
    np.testing.assert_allclose(out_bf, (1 - p) * rho + p * X @ rho @ X, rtol=1e-06, atol=1e-07)
    pf = ch.PhaseFlip.compute_kraus_matrices(p)
    out_pf = _channel_action(pf, rho)
    np.testing.assert_allclose(out_pf, (1 - p) * rho + p * Z @ rho @ Z, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_amplitude_damping_trace_and_limits_s3_8():
    """GeneralizedAmplitudeDamping: trace preservation and p=0/1 limits."""
    gamma, p = (0.4, 0.6)
    kraus = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    rho = _random_density(2, seed=31)
    out = _channel_action(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    kraus_p0 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.0)
    out_p0 = _channel_action(kraus_p0, rho)
    ad = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    out_ad = _channel_action(ad, rho)
    np.testing.assert_allclose(out_p0, out_ad, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.1)

def test_qsc_r2_reset_error_trace_and_limits_s3_9():
    """ResetError: trace preservation and p0=p1=0 identity limit."""
    p0, p1 = (0.2, 0.3)
    kraus = ch.ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    rho = _random_density(2, seed=37)
    out = _channel_action(kraus, rho)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    kraus_id = ch.ResetError.compute_kraus_matrices(0.0, 0.0)
    out_id = _channel_action(kraus_id, rho)
    np.testing.assert_allclose(out_id, rho, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(1.1, 0.0)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.0, 1.1)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r2_qubit_channel_validation_and_action_s3_10():
    """QubitChannel validation contracts and channel action on complex states."""
    gamma = 0.25
    K_list = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    qc = ch.QubitChannel(K_list, wires=[0])
    assert len(qc.data) == 2
    rho = _random_density(2, seed=41)
    out = _channel_action(qc.compute_kraus_matrices(*qc.data), rho)
    expected = _channel_action(K_list, rho)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    bad = [np.array([[1, 0], [0, 0]], dtype=complex)]
    with pytest.raises(ValueError, match='Only trace preserving channels'):
        ch.QubitChannel(bad, wires=[0])
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        ch.QubitChannel([np.eye(2, dtype=complex), np.eye(4, dtype=complex) / 2], wires=[0])
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        ch.QubitChannel([np.zeros((2, 3), dtype=complex)], wires=[0])

def test_qsc_r2_thermal_relaxation_small_and_large_t2_s3_11():
    """ThermalRelaxationError: both t2 <= t1 and t2 > t1 branches produce
    trace-preserving channels with correct Kraus counts."""
    pe, t1, tg = (0.1, 10.0, 1.0)
    t2_small = 5.0
    kraus_small = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_small, tg)
    assert len(kraus_small) == 6
    rho = _random_density(2, seed=43)
    out_small = _channel_action(kraus_small, rho)
    np.testing.assert_allclose(np.trace(out_small), 1.0, rtol=1e-06, atol=1e-07)
    t2_large = 15.0
    kraus_large = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_large, tg)
    assert len(kraus_large) == 6
    out_large = _channel_action(kraus_large, rho)
    np.testing.assert_allclose(np.trace(out_large), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(1.5, t1, t2_small, tg)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2_small, -1.0)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        ch.ThermalRelaxationError.compute_kraus_matrices(pe, 0.0, t2_small, tg)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, 0.0, tg)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, 25.0, tg)

def test_qsc_r2_qubit_channel_flatten_roundtrip_s3_12():
    """QubitChannel._flatten must preserve the complex Kraus data and wires."""
    U = _random_unitary(2, seed=47)
    K_list = [U]
    qc = ch.QubitChannel(K_list, wires=[0])
    data, metadata = qc._flatten()
    assert len(data) == 1
    assert len(data[0]) == 1
    np.testing.assert_allclose(np.asarray(data[0][0]), U, rtol=1e-06, atol=1e-07)
    assert metadata[0] == Wires([0])

# === Segment 4 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane import math as pmath
from pennylane.operation import Channel
from pennylane.wires import Wires

def _channel_action_s4(kraus, rho):
    """Apply a Kraus channel to a density matrix: sum_i K_i rho K_i^dagger."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        K = np.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _random_density_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_r2_pauli_error_boundary_and_validation_s4_1():
    """PauliError boundary p=0/1 and invalid operator/wire contracts.

    NOTE: `PauliError.compute_kraus_matrices` does not validate the probability
    range (validation happens in the `PauliError.__init__` constructor), so the
    out-of-range check is performed on the constructor instead.
    """
    rho = _random_density_s4(4, seed=19)
    kraus0 = ch.PauliError.compute_kraus_matrices(0.0, ['X', 'Y'])
    out0 = _channel_action_s4(kraus0, rho)
    np.testing.assert_allclose(out0, rho, rtol=1e-06, atol=1e-07)
    kraus1 = ch.PauliError.compute_kraus_matrices(1.0, ['X', 'Y'])
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(X, Y)
    out1 = _channel_action_s4(kraus1, rho)
    np.testing.assert_allclose(out1, P @ rho @ P.conj().T, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PauliError(['X'], 1.2, wires=[0])
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        ch.PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        ch.PauliError(['X', 'Y'], 0.1, wires=[0])
