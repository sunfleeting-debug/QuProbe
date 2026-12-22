# === Segment 0 ===
"""Deterministic pytest unit tests for the installed ``pennylane.ops.channel`` module."""

import warnings

import numpy as onp
import pytest

import pennylane as qml
import pennylane.ops.channel as ch
from pennylane.operation import Channel, PennyLaneDeprecationWarning
from pennylane.wires import Wires

EPS = 1e-14
RTOL = 1e-6
ATOL = 1e-6

IDENTITY = onp.eye(2)
X = onp.array([[0, 1], [1, 0]], dtype=complex)
Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
Z = onp.array([[1, 0], [0, -1]], dtype=complex)


def assert_kraus_close(actual, expected, **kwargs):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert onp.allclose(a, e, **kwargs)


def assert_trace_preserving(kraus):
    dim = kraus[0].shape[0]
    total = sum(k.conj().T @ k for k in kraus)
    assert onp.allclose(total, onp.eye(dim), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Module metadata
# ---------------------------------------------------------------------------


class TestModuleExports:
    EXPECTED = {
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

    def test_all_contains_expected_channels(self):
        assert set(ch.__all__) == self.EXPECTED

    def test_qubit_channels_set_matches_all(self):
        assert set(ch.__qubit_channels__) == set(ch.__all__)

    @pytest.mark.parametrize("name", sorted(EXPECTED))
    def test_exported_symbols_are_channel_subclasses(self, name):
        assert hasattr(ch, name)
        cls = getattr(ch, name)
        assert isinstance(cls, type)
        assert issubclass(cls, Channel)

    @pytest.mark.parametrize("name", sorted(EXPECTED))
    def test_exported_symbols_are_same_as_pennylane_ops(self, name):
        assert getattr(ch, name) is getattr(qml.ops, name)


# ---------------------------------------------------------------------------
# AmplitudeDamping
# ---------------------------------------------------------------------------


class TestAmplitudeDamping:
    def test_class_attributes(self):
        assert ch.AmplitudeDamping.num_params == 1
        assert ch.AmplitudeDamping.num_wires == 1
        assert ch.AmplitudeDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5, 0.75, 1.0])
    def test_compute_kraus_matrices_formula(self, gamma):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        expected_k0 = onp.diag([1.0, onp.sqrt(1 - gamma + EPS)])
        expected_k1 = onp.sqrt(gamma + EPS) * onp.array([[0, 1], [0, 0]])
        assert onp.allclose(k0, expected_k0)
        assert onp.allclose(k1, expected_k1)

    def test_known_value_gamma_half(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.5)
        assert onp.allclose(k0, onp.diag([1.0, 2**-0.5]))
        assert onp.allclose(k1, onp.array([[0, 2**-0.5], [0, 0]]))

    @pytest.mark.parametrize("gamma", [0.0, 0.3, 0.9, 1.0])
    def test_trace_preserving(self, gamma):
        assert_trace_preserving(ch.AmplitudeDamping.compute_kraus_matrices(gamma))

    def test_gamma_zero_is_identity_like(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
        assert onp.allclose(k0, IDENTITY, atol=1e-6)
        assert onp.allclose(k1, onp.zeros((2, 2)), atol=1e-6)

    def test_gamma_one_damps_excited_state(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(1.0)
        assert onp.allclose(k0, onp.diag([1.0, 0.0]), atol=1e-6)
        assert onp.allclose(k1, onp.array([[0, 1], [0, 0]]), atol=1e-5)

    @pytest.mark.parametrize("gamma", [-0.01, -1.0, 1.01, 2.0])
    def test_invalid_gamma_raises(self, gamma):
        with pytest.raises(ValueError, match=r"gamma must be in the interval \[0,1\]"):
            ch.AmplitudeDamping.compute_kraus_matrices(gamma)

    def test_construction_and_kraus_matrices(self):
        op = ch.AmplitudeDamping(0.2, wires=3)
        assert op.wires == Wires([3])
        assert op.parameters == [0.2]
        assert op.num_params == 1
        assert_kraus_close(op.kraus_matrices(), ch.AmplitudeDamping.compute_kraus_matrices(0.2))

    @pytest.mark.parametrize("wires", [0, [1], Wires([2])])
    def test_wires_forms(self, wires):
        op = ch.AmplitudeDamping(0.1, wires=wires)
        assert len(op.wires) == 1

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.AmplitudeDamping(0.1, wires=[0, 1])

    def test_gamma_as_numpy_scalar(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(onp.float64(0.25))
        assert onp.allclose(k0, onp.diag([1.0, onp.sqrt(0.75)]), atol=1e-6)
        assert onp.allclose(k1, onp.array([[0.0, 0.5], [0.0, 0.0]]), atol=1e-6)

    def test_float32_gamma_keeps_float32_k1(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(onp.float32(0.5))
        # K1 is converted/cast to the parameter dtype
        assert k1.dtype == onp.float32
        assert k0.shape == (2, 2) and k1.shape == (2, 2)


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------


class TestGeneralizedAmplitudeDamping:
    def test_class_attributes(self):
        assert ch.GeneralizedAmplitudeDamping.num_params == 2
        assert ch.GeneralizedAmplitudeDamping.num_wires == 1
        assert ch.GeneralizedAmplitudeDamping.grad_method == "F"

    def test_documented_example(self):
        k = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.6)
        expected = [
            onp.array([[0.63245553, 0.0], [0.0, 0.52915026]]),
            onp.array([[0.0, 0.34641016], [0.0, 0.0]]),
            onp.array([[0.64807407, 0.0], [0.0, 0.77459667]]),
            onp.array([[0.0, 0.0], [0.42426407, 0.0]]),
        ]
        assert_kraus_close(k, expected, atol=1e-7)

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 1.0])
    @pytest.mark.parametrize("p", [0.0, 0.4, 1.0])
    def test_trace_preserving(self, gamma, p):
        assert_trace_preserving(ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p))

    def test_p_zero_reduces_to_amplitude_damping(self):
        gamma = 0.42
        gad = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.0)
        ad = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        assert onp.allclose(gad[0], ad[0], atol=1e-6)
        assert onp.allclose(gad[1], ad[1], atol=1e-6)
        assert onp.allclose(gad[2], onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(gad[3], onp.zeros((2, 2)), atol=1e-6)

    def test_gamma_zero_reduces_to_identity(self):
        k = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.3)
        assert len(k) == 4
        assert onp.allclose(k[0] @ k[0].conj().T + k[2] @ k[2].conj().T, IDENTITY, atol=1e-6)
        assert onp.allclose(k[1], onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(k[3], onp.zeros((2, 2)), atol=1e-6)

    def test_p_one_swaps_roles(self):
        gamma = 0.42
        gad = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 1.0)
        assert onp.allclose(gad[0], onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(gad[1], onp.zeros((2, 2)), atol=1e-6)
        expected_k2 = onp.diag([onp.sqrt(1 - gamma), 1.0])
        assert onp.allclose(gad[2], expected_k2, atol=1e-6)
        assert onp.allclose(gad[3], onp.sqrt(gamma) * onp.array([[0, 0], [1, 0]]), atol=1e-6)

    @pytest.mark.parametrize("gamma", [-0.1, 1.1])
    def test_invalid_gamma_raises(self, gamma):
        with pytest.raises(ValueError, match=r"gamma must be in the interval \[0,1\]"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.5)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_p_raises(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, p)

    def test_invalid_gamma_checked_before_p(self):
        with pytest.raises(ValueError, match="gamma"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(-1.0, -1.0)

    def test_construction(self):
        op = ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=1)
        assert op.parameters == [0.3, 0.6]
        assert op.wires == Wires([1])
        assert_kraus_close(
            op.kraus_matrices(),
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.6),
        )

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=[0, 1])


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------


class TestPhaseDamping:
    def test_class_attributes(self):
        assert ch.PhaseDamping.num_params == 1
        assert ch.PhaseDamping.num_wires == 1
        assert ch.PhaseDamping.grad_method == "F"

    @pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5, 1.0])
    def test_compute_kraus_matrices_formula(self, gamma):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(gamma)
        assert onp.allclose(k0, onp.diag([1.0, onp.sqrt(1 - gamma + EPS)]))
        assert onp.allclose(k1, onp.diag([0.0, onp.sqrt(gamma + EPS)]))

    def test_known_value_gamma_half(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.5)
        assert onp.allclose(k0, onp.diag([1.0, 2**-0.5]))
        assert onp.allclose(k1, onp.diag([0.0, 2**-0.5]))

    @pytest.mark.parametrize("gamma", [0.0, 0.3, 0.8, 1.0])
    def test_trace_preserving(self, gamma):
        assert_trace_preserving(ch.PhaseDamping.compute_kraus_matrices(gamma))

    def test_diagonal_and_commutes_with_z(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.4)
        for k in (k0, k1):
            assert onp.allclose(k, onp.diag(onp.diag(k)))
            assert onp.allclose(k @ Z, Z @ k)

    def test_gamma_one_is_full_dephasing(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(1.0)
        assert onp.allclose(k0, onp.diag([1.0, 0.0]), atol=1e-6)
        assert onp.allclose(k1, onp.diag([0.0, 1.0]), atol=1e-6)

    @pytest.mark.parametrize("gamma", [-0.01, 1.01])
    def test_invalid_gamma_raises(self, gamma):
        with pytest.raises(ValueError, match=r"gamma must be in the interval \[0,1\]"):
            ch.PhaseDamping.compute_kraus_matrices(gamma)

    def test_construction(self):
        op = ch.PhaseDamping(0.25, wires=0)
        assert op.parameters == [0.25]
        assert_kraus_close(op.kraus_matrices(), ch.PhaseDamping.compute_kraus_matrices(0.25))

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            ch.PhaseDamping(0.1, wires=[0, 1])


# ---------------------------------------------------------------------------
# DepolarizingChannel
# ---------------------------------------------------------------------------


class TestDepolarizingChannel:
    def test_class_attributes(self):
        assert ch.DepolarizingChannel.num_params == 1
        assert ch.DepolarizingChannel.num_wires == 1
        assert ch.DepolarizingChannel.grad_method == "A"
        assert ch.DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    def test_documented_example(self):
        k = ch.DepolarizingChannel.compute_kraus_matrices(0.5)
        expected = [
            onp.sqrt(0.5) * onp.eye(2),
            onp.sqrt(0.5 / 3) * X,
            onp.sqrt(0.5 / 3) * Y,
            onp.sqrt(0.5 / 3) * Z,
        ]
        assert_kraus_close(k, expected, atol=1e-7)

    @pytest.mark.parametrize("p", [0.0, 0.2, 0.75, 1.0])
    def test_trace_preserving(self, p):
        assert_trace_preserving(ch.DepolarizingChannel.compute_kraus_matrices(p))

    def test_p_zero_identity_channel(self):
        k0 = ch.DepolarizingChannel.compute_kraus_matrices(0.0)[0]
        assert onp.allclose(k0, IDENTITY, atol=1e-6)

    def test_p_one_uniform_pauli_channel(self):
        k = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
        assert onp.allclose(k[0], onp.zeros((2, 2)), atol=1e-6)
        for idx, pauli in zip(range(1, 4), [X, Y, Z]):
            assert onp.allclose(k[idx], onp.sqrt(1 / 3) * pauli, atol=1e-6)

    def test_p_three_quarters_fully_depolarizing(self):
        k = ch.DepolarizingChannel.compute_kraus_matrices(0.75)
        # Fully depolarizing channel: sum_i K_i rho K_i^dag = I/2 for any single-qubit rho
        for rho in [onp.array([[1, 0], [0, 0]]), onp.array([[0.5, 0.5], [0.5, 0.5]])]:
            out = sum(kk @ rho @ kk.conj().T for kk in k)
            assert onp.allclose(out, 0.5 * onp.eye(2), atol=1e-6)

    def test_parameter_dtype_is_preserved_by_cast_like(self):
        # The implementation uses cast_like/convert_like, preserving numpy float32.
        k = ch.DepolarizingChannel.compute_kraus_matrices(onp.float32(0.5))
        assert all(kk.dtype == onp.complex128 for kk in k)
        k32 = ch.BitFlip.compute_kraus_matrices(onp.float32(0.5))
        assert all(kk.dtype == onp.float32 for kk in k32)

    def test_numpy_scalar_and_integer_parameters(self):
        assert ch.DepolarizingChannel.compute_kraus_matrices(onp.float64(0.4))[0].shape == (2, 2)
        k0, k1 = ch.BitFlip.compute_kraus_matrices(0)
        assert onp.allclose(k0, onp.eye(2), atol=1e-6)
        assert onp.allclose(k1, onp.zeros((2, 2)), atol=1e-6)
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(1)
        assert onp.allclose(k0, onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(k1, onp.diag([1.0, -1.0]), atol=1e-6)

    def test_kraus_entries_are_complex(self):
        k = ch.DepolarizingChannel.compute_kraus_matrices(0.5)
        assert onp.iscomplexobj(k[2])
        assert onp.allclose(k[2], onp.sqrt(0.5 / 3) * Y, atol=1e-7)

    @pytest.mark.parametrize("p", [-0.01, 1.01])
    def test_invalid_p_raises(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.DepolarizingChannel.compute_kraus_matrices(p)

    def test_construction(self):
        op = ch.DepolarizingChannel(0.3, wires=0)
        assert op.parameters == [0.3]
        assert_kraus_close(op.kraus_matrices(), ch.DepolarizingChannel.compute_kraus_matrices(0.3))

    def test_mixed_device_expval(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(p):
            qml.Hadamard(0)
            qml.DepolarizingChannel(p, wires=0)
            return qml.expval(qml.Z(0))

        assert circuit(0.0) == pytest.approx(0.0, abs=1e-6)
        assert circuit(0.75) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# BitFlip
# ---------------------------------------------------------------------------


class TestBitFlip:
    def test_class_attributes(self):
        assert ch.BitFlip.num_params == 1
        assert ch.BitFlip.num_wires == 1
        assert ch.BitFlip.grad_method == "A"
        assert ch.BitFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 1.0])
    def test_compute_kraus_matrices_formula(self, p):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(p)
        assert onp.allclose(k0, onp.sqrt(1 - p + EPS) * onp.eye(2))
        assert onp.allclose(k1, onp.sqrt(p + EPS) * X.real)

    def test_documented_example(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(0.5)
        assert onp.allclose(k0, onp.eye(2) * 2**-0.5)
        assert onp.allclose(k1, X.real * 2**-0.5)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.7, 1.0])
    def test_trace_preserving(self, p):
        assert_trace_preserving(ch.BitFlip.compute_kraus_matrices(p))

    def test_p_one_flips_bit(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(1.0)
        assert onp.allclose(k0, onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(k1, X.real, atol=1e-6)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_p_raises(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.BitFlip.compute_kraus_matrices(p)

    def test_construction_and_device(self):
        op = ch.BitFlip(0.25, wires=0)
        assert op.parameters == [0.25]
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(p):
            qml.BitFlip(p, wires=0)
            return qml.expval(qml.Z(0))

        assert circuit(0.0) == pytest.approx(1.0, abs=1e-6)
        assert circuit(1.0) == pytest.approx(-1.0, abs=1e-6)
        assert circuit(0.25) == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# PhaseFlip
# ---------------------------------------------------------------------------


class TestPhaseFlip:
    def test_class_attributes(self):
        assert ch.PhaseFlip.num_params == 1
        assert ch.PhaseFlip.num_wires == 1
        assert ch.PhaseFlip.grad_method == "A"
        assert ch.PhaseFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 1.0])
    def test_compute_kraus_matrices_formula(self, p):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(p)
        assert onp.allclose(k0, onp.sqrt(1 - p + EPS) * onp.eye(2))
        assert onp.allclose(k1, onp.sqrt(p + EPS) * onp.diag([1.0, -1.0]))

    def test_documented_example(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(0.5)
        assert onp.allclose(k0, onp.eye(2) * 2**-0.5)
        assert onp.allclose(k1, onp.diag([2**-0.5, -(2**-0.5)]))

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.7, 1.0])
    def test_trace_preserving(self, p):
        assert_trace_preserving(ch.PhaseFlip.compute_kraus_matrices(p))

    def test_p_one_applies_z(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(1.0)
        assert onp.allclose(k0, onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(k1, Z.real, atol=1e-6)

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_p_raises(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.PhaseFlip.compute_kraus_matrices(p)

    def test_construction_and_device(self):
        op = ch.PhaseFlip(0.25, wires=0)
        assert op.parameters == [0.25]
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(p):
            qml.Hadamard(0)
            qml.PhaseFlip(p, wires=0)
            return qml.expval(qml.X(0))

        assert circuit(0.0) == pytest.approx(1.0, abs=1e-6)
        assert circuit(1.0) == pytest.approx(-1.0, abs=1e-6)
        assert circuit(0.25) == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# ResetError
# ---------------------------------------------------------------------------


class TestResetError:
    def test_class_attributes(self):
        assert ch.ResetError.num_params == 2
        assert ch.ResetError.num_wires == 1
        assert ch.ResetError.grad_method == "F"

    def test_documented_example(self):
        k = ch.ResetError.compute_kraus_matrices(0.2, 0.3)
        expected = [
            onp.sqrt(0.5) * onp.eye(2),
            onp.sqrt(0.2) * onp.array([[1, 0], [0, 0]]),
            onp.sqrt(0.2) * onp.array([[0, 1], [0, 0]]),
            onp.sqrt(0.3) * onp.array([[0, 0], [1, 0]]),
            onp.sqrt(0.3) * onp.array([[0, 0], [0, 1]]),
        ]
        assert_kraus_close(k, expected, atol=1e-7)

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0)])
    def test_trace_preserving(self, p0, p1):
        assert_trace_preserving(ch.ResetError.compute_kraus_matrices(p0, p1))

    def test_zero_probabilities_identity_channel(self):
        k = ch.ResetError.compute_kraus_matrices(0.0, 0.0)
        assert len(k) == 5
        assert onp.allclose(k[0], IDENTITY, atol=1e-6)
        for kk in k[1:]:
            assert onp.allclose(kk, onp.zeros((2, 2)), atol=1e-6)

    def test_reset_to_zero_maps_excited_to_ground(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.PauliX(0)
            qml.ResetError(1.0, 0.0, wires=0)
            return qml.probs(wires=0)

        probs = circuit()
        assert probs[0] == pytest.approx(1.0, abs=1e-6)
        assert probs[1] == pytest.approx(0.0, abs=1e-6)

    def test_reset_to_one_maps_ground_to_excited(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.ResetError(0.0, 1.0, wires=0)
            return qml.probs(wires=0)

        probs = circuit()
        assert probs[0] == pytest.approx(0.0, abs=1e-6)
        assert probs[1] == pytest.approx(1.0, abs=1e-6)

    def test_zero_probability_k1_to_k4_vanish(self):
        k = ch.ResetError.compute_kraus_matrices(0.3, 0.0)
        assert onp.allclose(k[0], onp.sqrt(0.7) * IDENTITY, atol=1e-6)
        assert onp.allclose(k[1], onp.sqrt(0.3) * onp.array([[1, 0], [0, 0]]), atol=1e-6)
        assert onp.allclose(k[2], onp.sqrt(0.3) * onp.array([[0, 1], [0, 0]]), atol=1e-6)
        assert onp.allclose(k[3], onp.zeros((2, 2)), atol=1e-6)
        assert onp.allclose(k[4], onp.zeros((2, 2)), atol=1e-6)

    @pytest.mark.parametrize("p0", [-0.1, 1.1])
    def test_invalid_p0_raises(self, p0):
        with pytest.raises(ValueError, match=r"p_0 must be in the interval \[0,1\]"):
            ch.ResetError.compute_kraus_matrices(p0, 0.1)

    @pytest.mark.parametrize("p1", [-0.1, 1.1])
    def test_invalid_p1_raises(self, p1):
        with pytest.raises(ValueError, match=r"p_1 must be in the interval \[0,1\]"):
            ch.ResetError.compute_kraus_matrices(0.1, p1)

    @pytest.mark.parametrize("p0,p1", [(0.6, 0.6), (1.0, 0.5), (0.5, 1.0)])
    def test_invalid_sum_raises(self, p0, p1):
        with pytest.raises(ValueError, match=r"p_0 \+ p_1 must be in the interval \[0,1\]"):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    def test_p0_checked_before_p1_before_sum(self):
        with pytest.raises(ValueError, match="p_0"):
            ch.ResetError.compute_kraus_matrices(-1.0, -1.0)
        with pytest.raises(ValueError, match="p_1"):
            ch.ResetError.compute_kraus_matrices(0.1, -1.0)

    def test_construction(self):
        op = ch.ResetError(0.2, 0.3, wires=0)
        assert op.parameters == [0.2, 0.3]
        assert_kraus_close(op.kraus_matrices(), ch.ResetError.compute_kraus_matrices(0.2, 0.3))


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------


class TestPauliError:
    def test_resource_keys_and_num_params(self):
        assert ch.PauliError.resource_keys == {"operators"}
        assert ch.PauliError.num_params == 1

    def test_single_qubit_x(self):
        k = ch.PauliError.compute_kraus_matrices(0.5, "X")
        assert_kraus_close(k, [onp.eye(2) * 2**-0.5, X.real * 2**-0.5], atol=1e-7)

    def test_single_qubit_z(self):
        k = ch.PauliError.compute_kraus_matrices(0.25, "Z")
        assert onp.allclose(k[0], onp.sqrt(0.75 + EPS) * onp.eye(2))
        assert onp.allclose(k[1], onp.sqrt(0.25 + EPS) * Z)

    def test_identity_operator(self):
        k0, k1 = ch.PauliError.compute_kraus_matrices(0.3, "I")
        assert onp.allclose(k0, onp.sqrt(1 - 0.3 + EPS) * onp.eye(2))
        assert onp.allclose(k1, onp.sqrt(0.3 + EPS) * onp.eye(2))

    @pytest.mark.parametrize("ops", ["X", "Y", "Z", "I", "XY", "XZY", "IIZ"])
    def test_trace_preserving(self, ops):
        assert_trace_preserving(ch.PauliError.compute_kraus_matrices(0.37, ops))

    @pytest.mark.parametrize("ops", ["X", "XY", "XYZ"])
    def test_shape_scales_with_operators(self, ops):
        k = ch.PauliError.compute_kraus_matrices(0.2, ops)
        dim = 2 ** len(ops)
        for kk in k:
            assert kk.shape == (dim, dim)

    def test_two_qubit_kronecker_ordering(self):
        k1 = ch.PauliError.compute_kraus_matrices(0.3, "XY")[1]
        expected = onp.sqrt(0.3) * onp.kron(X, Y)
        assert onp.allclose(k1, expected, atol=1e-6)

    def test_three_qubit_kronecker_ordering(self):
        k1 = ch.PauliError.compute_kraus_matrices(0.3, "XZY")[1]
        expected = onp.sqrt(0.3) * onp.kron(onp.kron(X, Z), Y)
        assert onp.allclose(k1, expected, atol=1e-6)

    def test_contains_y_makes_operator_complex(self):
        k0, k1 = ch.PauliError.compute_kraus_matrices(0.3, "Y")
        assert onp.iscomplexobj(k1)
        assert onp.allclose(k1, onp.sqrt(0.3) * Y, atol=1e-6)
        assert onp.allclose(k0, onp.sqrt(0.7) * onp.eye(2), atol=1e-6)

    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_boundary_probabilities(self, p):
        k0, k1 = ch.PauliError.compute_kraus_matrices(p, "Z")
        if p == 0.0:
            assert onp.allclose(k0, onp.eye(2), atol=1e-6)
            assert onp.allclose(k1, onp.zeros((2, 2)), atol=1e-6)
        else:
            assert onp.allclose(k0, onp.zeros((2, 2)), atol=1e-6)
            assert onp.allclose(k1, Z, atol=1e-6)

    def test_construction_stores_hyperparameters_and_resource_params(self):
        op = ch.PauliError("XZ", 0.3, wires=[0, 1])
        assert op.hyperparameters["operators"] == "XZ"
        assert op.resource_params == {"operators": "XZ"}
        assert op.parameters == [0.3]
        assert op.wires == Wires([0, 1])
        assert op.num_params == 1

    def test_kraus_matrices_method(self):
        op = ch.PauliError("XY", 0.2, wires=[0, 1])
        assert_kraus_close(op.kraus_matrices(), ch.PauliError.compute_kraus_matrices(0.2, "XY"))

    @pytest.mark.parametrize("bad_ops", ["A", "XXA", "x", "XYZI1", ""])
    def test_invalid_operators(self, bad_ops):
        if bad_ops == "":
            # Empty string is technically a subset; just ensure no invalid-operator error is raised.
            op = ch.PauliError("", 0.5, wires=[])
            assert op.hyperparameters["operators"] == ""
        else:
            with pytest.raises(
                ValueError, match=r"The specified operators need to be either of 'I', 'X', 'Y' or 'Z'\."
            ):
                ch.PauliError(bad_ops, 0.5, wires=list(range(len(bad_ops))))

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_probability(self, p):
        with pytest.raises(ValueError, match=r"p must be in the interval \[0,1\]"):
            ch.PauliError("X", p, wires=0)

    def test_mismatched_operators_and_wires(self):
        with pytest.raises(ValueError, match="The number of operators must match the number of wires"):
            ch.PauliError("XX", 0.2, wires=0)
        with pytest.raises(ValueError, match="The number of operators must match the number of wires"):
            ch.PauliError("X", 0.2, wires=[0, 1])

    def test_warning_for_many_wires(self):
        ops = "X" * 21
        with pytest.warns(UserWarning, match="Kronecker matrices will have dimensions"):
            op = ch.PauliError(ops, 0.1, wires=list(range(21)))
        assert len(op.wires) == 21

    def test_no_warning_for_twenty_wires(self):
        ops = "X" * 20
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            ch.PauliError(ops, 0.1, wires=list(range(20)))
        assert not [w for w in record if "Kronecker" in str(w.message)]

    def test_flatten_and_unflatten_roundtrip(self):
        op = ch.PauliError("XZ", 0.3, wires=[0, 1])
        data, metadata = op._flatten()
        rebuilt = ch.PauliError._unflatten(data, metadata)
        assert isinstance(rebuilt, ch.PauliError)
        assert rebuilt.hyperparameters["operators"] == "XZ"
        assert rebuilt.parameters == [0.3]
        assert rebuilt.wires == Wires([0, 1])

    def test_mixed_device_integration(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(p):
            qml.PauliError("X", p, wires=0)
            return qml.expval(qml.Z(0))

        assert circuit(0.0) == pytest.approx(1.0, abs=1e-6)
        assert circuit(1.0) == pytest.approx(-1.0, abs=1e-6)
        assert circuit(0.25) == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------


def _phase_flip_kraus(p=0.5):
    return [onp.sqrt(1 - p) * onp.eye(2), onp.sqrt(p) * onp.diag([1.0, -1.0])]


class TestQubitChannel:
    def test_grad_method_is_none(self):
        assert ch.QubitChannel.grad_method is None

    def test_construction(self):
        k = _phase_flip_kraus()
        op = ch.QubitChannel(k, wires=0)
        assert op.wires == Wires([0])
        assert len(op.data) == 2
        assert_kraus_close(op.kraus_matrices(), k)

    def test_compute_kraus_matrices_returns_list_copy(self):
        k = _phase_flip_kraus()
        result = ch.QubitChannel.compute_kraus_matrices(*k)
        assert isinstance(result, list)
        assert len(result) == 2
        assert_kraus_close(result, k)

    def test_compute_kraus_matrices_from_other_channel(self):
        k = qml.PhaseFlip(0.5, wires=0).kraus_matrices()
        res = ch.QubitChannel.compute_kraus_matrices(k)
        # Passing a single list argument wraps that list as one "matrix"
        assert isinstance(res, list) and len(res) == 1
        res2 = ch.QubitChannel.compute_kraus_matrices(*k)
        assert all(onp.allclose(r, kk) for r, kk in zip(res2, k))

    def test_multiple_identity_kraus(self):
        k = [onp.eye(2) / onp.sqrt(2), onp.eye(2) / onp.sqrt(2)]
        op = ch.QubitChannel(k, wires=1)
        assert_trace_preserving(op.kraus_matrices())

    def test_two_qubit_channel(self):
        k = [onp.eye(4), onp.zeros((4, 4))]
        op = ch.QubitChannel(k, wires=[0, 1])
        assert len(op.wires) == 2
        assert op.kraus_matrices()[0].shape == (4, 4)

    def test_non_square_matrix_raises(self):
        with pytest.raises(
            ValueError,
            match="Only channels with the same input and output Hilbert space dimensions can be applied\\.",
        ):
            ch.QubitChannel([onp.zeros((2, 3))], wires=0)

    def test_mismatched_shapes_raises(self):
        with pytest.raises(ValueError, match="All Kraus matrices must have the same shape\\."):
            ch.QubitChannel([onp.eye(2), onp.eye(3)], wires=0)

    def test_wrong_ndim_raises(self):
        with pytest.raises(
            ValueError,
            match=r"Dimension of all Kraus matrices must be \(2\*\*num_wires, 2\*\*num_wires\)\.",
        ):
            ch.QubitChannel([onp.eye(2).reshape(2, 2, 1)], wires=0)

    def test_non_trace_preserving_raises(self):
        with pytest.raises(ValueError, match="Only trace preserving channels can be applied\\."):
            ch.QubitChannel([onp.diag([1.0, 0.5])], wires=0)

    def test_non_trace_preserving_with_extra_kraus_raises(self):
        k = [onp.eye(2) / onp.sqrt(2), onp.diag([0.0, 0.5])]
        with pytest.raises(ValueError, match="Only trace preserving channels can be applied\\."):
            ch.QubitChannel(k, wires=0)

    def test_flatten_returns_data_and_wires(self):
        k = _phase_flip_kraus()
        op = ch.QubitChannel(k, wires=[0])
        data, metadata = op._flatten()
        assert len(data) == 1
        assert len(data[0]) == 2
        assert metadata[0] == Wires([0])

    def test_mixed_device_integration(self):
        k = _phase_flip_kraus(0.25)
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.Hadamard(0)
            qml.QubitChannel(k, wires=0)
            return qml.expval(qml.X(0))

        assert circuit() == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# ThermalRelaxationError
# ---------------------------------------------------------------------------


class TestThermalRelaxationError:
    def test_class_attributes(self):
        assert ch.ThermalRelaxationError.num_params == 4
        assert ch.ThermalRelaxationError.num_wires == 1
        assert ch.ThermalRelaxationError.grad_method == "F"

    def test_documented_large_t2_example(self):
        k = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
        assert len(k) == 6
        expected = [
            onp.array([[0.0, 0.0], [0.08941789, 0.0]]),
            onp.array([[0.0, 0.26825366], [0.0, 0.0]]),
            onp.array([[-0.12718544, 0.0], [0.0, 0.13165421]]),
            onp.array([[0.98784022, 0.0], [0.0, 0.95430977]]),
            onp.zeros((2, 2)),
            onp.zeros((2, 2)),
        ]
        assert_kraus_close([kk.real for kk in k], expected, atol=1e-6)

    @pytest.mark.parametrize(
        "args",
        [
            (0.1, 1.2, 1.3, 0.1),  # t2 > t1 (large t2 branch)
            (0.1, 1.2, 1.2, 0.1),  # t2 == t1 (small t2 branch)
            (0.1, 1.2, 0.5, 0.1),  # t2 < t1 (small t2 branch)
            (0.5, 1.0, 2.0, 0.3),  # t2 == 2 * t1
            (0.0, 1.0, 1.0, 0.2),
            (1.0, 1.0, 1.0, 0.2),
        ],
    )
    def test_trace_preserving(self, args):
        k = ch.ThermalRelaxationError.compute_kraus_matrices(*args)
        assert len(k) == 6
        assert_trace_preserving(k)

    def test_small_t2_branch_formula(self):
        pe, t1, t2, tg = 0.2, 1.0, 0.5, 0.1
        k = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        e_t1 = onp.exp(-tg / t1)
        p_reset = 1 - e_t1
        e_t2 = onp.exp(-tg / t2)
        pz = (1 - p_reset) * (1 - e_t2 / e_t1) / 2
        pr0 = (1 - pe) * p_reset
        pr1 = pe * p_reset
        pid = 1 - pz - pr0 - pr1
        expected = [
            onp.sqrt(pid + EPS) * onp.eye(2),
            onp.sqrt(pz + EPS) * onp.array([[1, 0], [0, -1]]),
            onp.sqrt(pr0 + EPS) * onp.array([[1, 0], [0, 0]]),
            onp.sqrt(pr0 + EPS) * onp.array([[0, 1], [0, 0]]),
            onp.sqrt(pr1 + EPS) * onp.array([[0, 0], [1, 0]]),
            onp.sqrt(pr1 + EPS) * onp.array([[0, 0], [0, 1]]),
        ]
        assert_kraus_close(k, expected, atol=1e-6)

    def test_large_t2_branch_structure(self):
        k = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
        # K4 and K5 are zero matrices in the large-t2 branch
        assert onp.allclose(k[4], onp.zeros((2, 2)))
        assert onp.allclose(k[5], onp.zeros((2, 2)))
        # K0 and K1 have support on a single matrix element
        assert k[0][1, 0] != 0
        assert onp.allclose(k[0][0, 0], 0.0)
        assert k[1][0, 1] != 0
        assert onp.allclose(k[1][0, 0], 0.0)
        # K2 and K3 are diagonal
        for kk in (k[2], k[3]):
            assert onp.allclose(kk, onp.diag(onp.diag(kk)))

    def test_zero_gate_time_is_identity_channel(self):
        k = ch.ThermalRelaxationError.compute_kraus_matrices(0.2, 1.0, 1.0, 0.0)
        assert len(k) == 6
        assert onp.allclose(k[0], onp.eye(2), atol=1e-5)
        for kk in k[1:]:
            assert onp.allclose(kk, onp.zeros((2, 2)), atol=1e-5)

    def test_large_gate_time_resets_to_thermal_state(self):
        # As tg -> inf, channel approaches reset to thermal distribution (1-pe, pe)
        pe = 0.3
        k = ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 1.0, 100.0)
        assert_trace_preserving(k)
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit():
            qml.PauliX(0)
            qml.ThermalRelaxationError(pe, 1.0, 1.0, 100.0, wires=0)
            return qml.probs(wires=0)

        probs = circuit()
        assert probs[1] == pytest.approx(pe, abs=1e-3)
        assert probs[0] == pytest.approx(1 - pe, abs=1e-3)

    def test_t2_equal_t1_uses_small_branch(self):
        # t2 == t1 -> small-t2 branch, pz computed from eT2/eT1 == 1 -> pz == 0
        k = ch.ThermalRelaxationError.compute_kraus_matrices(0.2, 1.0, 1.0, 0.3)
        assert onp.allclose(k[1], onp.zeros((2, 2)), atol=1e-6)
        assert len(k) == 6

    @pytest.mark.parametrize("pe", [-0.01, 1.01])
    def test_invalid_pe_raises(self, pe):
        with pytest.raises(ValueError, match="pe must be between 0 and 1\\."):
            ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 1.0, 0.1)

    @pytest.mark.parametrize("tg", [-0.01, -5.0])
    def test_invalid_tg_raises(self, tg):
        with pytest.raises(ValueError, match=r"Invalid gate_time tg \("):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, tg)

    @pytest.mark.parametrize("t1", [0.0, -1.0])
    def test_invalid_t1_raises(self, t1):
        with pytest.raises(ValueError, match=r"Invalid T_1 relaxation time parameter: T_1 <= 0\."):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, t1, 1.0, 0.1)

    @pytest.mark.parametrize("t2", [0.0, -1.0])
    def test_invalid_t2_raises(self, t2):
        with pytest.raises(ValueError, match=r"Invalid T_2 relaxation time parameter: T_2 <= 0\."):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, t2, 0.1)

    def test_t2_greater_than_twice_t1_raises(self):
        with pytest.raises(
            ValueError,
            match=r"Invalid T_2 relaxation time parameter: T_2 greater than 2 \* T_1\.",
        ):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.01, 0.1)

    def test_t2_equal_twice_t1_is_allowed(self):
        k = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.0, 0.1)
        assert len(k) == 6
        assert_trace_preserving(k)

    def test_validation_order(self):
        # pe check comes before tg check
        with pytest.raises(ValueError, match="pe"):
            ch.ThermalRelaxationError.compute_kraus_matrices(-1.0, 0.0, 0.0, -1.0)
        # tg check before t1 check
        with pytest.raises(ValueError, match="gate_time"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 0.0, -1.0)
        # t1 check before t2 check
        with pytest.raises(ValueError, match="T_1"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 0.0, 0.1)

    def test_construction(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=2)
        assert op.wires == Wires([2])
        assert op.parameters == [0.1, 1.2, 1.3, 0.1]
        assert op.num_params == 4
        assert len(op.kraus_matrices()) == 6


# ---------------------------------------------------------------------------
# Cross-channel / integration behavior
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_amplitude_damping_before_after_state(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(g):
            qml.PauliX(0)
            qml.AmplitudeDamping(g, wires=0)
            return qml.probs(wires=0)

        assert circuit(0.0)[1] == pytest.approx(1.0, abs=1e-5)
        assert circuit(1.0)[0] == pytest.approx(1.0, abs=1e-5)
        # excited population decays by (1 - gamma)
        assert circuit(0.25)[1] == pytest.approx(0.75, abs=1e-5)

    def test_phase_damping_decays_coherence(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(g):
            qml.Hadamard(0)
            qml.PhaseDamping(g, wires=0)
            return qml.expval(qml.X(0))

        assert circuit(0.0) == pytest.approx(1.0, abs=1e-5)
        assert circuit(1.0) == pytest.approx(0.0, abs=1e-5)
        assert circuit(0.5) == pytest.approx(onp.sqrt(0.5), abs=1e-5)

    def test_depolarizing_channel_contracts_bloch_vector(self):
        dev = qml.device("default.mixed", wires=1)
        p = 0.3

        @qml.qnode(dev)
        def circuit():
            qml.RY(0.7, wires=0)
            qml.DepolarizingChannel(p, wires=0)
            return qml.expval(qml.Z(0))

        # For depolarizing channel, Bloch vector is multiplied by (1 - 4p/3)
        assert circuit() == pytest.approx(onp.cos(0.7) * (1 - 4 * p / 3), abs=1e-6)

    def test_channel_with_id_emits_deprecation_warning(self):
        with pytest.warns(PennyLaneDeprecationWarning):
            ch.BitFlip(0.5, wires=0, id="bitflip")

    def test_channel_operations_are_queued(self):
        with qml.queuing.AnnotatedQueue() as q:
            ch.AmplitudeDamping(0.1, wires=0)
            ch.ResetError(0.1, 0.2, wires=1)
            ch.PauliError("X", 0.1, wires=2)
        assert len(q.queue) == 3
        assert all(isinstance(op, Channel) for op in q.queue)


class TestAdditionalEdges:
    def test_qubit_channel_checks_square_before_shape_equality(self):
        # Non-square matrices fail the square-matrix check first.
        with pytest.raises(
            ValueError,
            match="Only channels with the same input and output Hilbert space dimensions can be applied\\.",
        ):
            ch.QubitChannel([onp.zeros((2, 3)), onp.eye(3)], wires=0)

    def test_qubit_channel_one_dimensional_matrix_raises_index_error(self):
        # The square check indexes K.shape[0] and K.shape[1] before the ndim check.
        with pytest.raises(IndexError):
            ch.QubitChannel([onp.eye(2), onp.eye(2).reshape(4)], wires=0)

    def test_qubit_channel_empty_kraus_list_raises(self):
        # An empty Kraus list reaches the trace-preservation einsum and fails.
        with pytest.raises(ValueError):
            ch.QubitChannel([], wires=0)

    def test_qubit_channel_returns_identical_arrays_from_compute(self):
        k = _phase_flip_kraus()
        result = ch.QubitChannel.compute_kraus_matrices(*k)
        for got, expected in zip(result, k):
            assert got is expected

    def test_generalized_amplitude_damping_device_populations(self):
        dev = qml.device("default.mixed", wires=1)

        @qml.qnode(dev)
        def circuit(gamma, p):
            qml.PauliX(0)
            qml.GeneralizedAmplitudeDamping(gamma, p, wires=0)
            return qml.probs(wires=0)

        # Starting from |1>, final excited population is (1-gamma)(1-p) + p
        gamma, p = 0.3, 0.2
        expected_excited = (1 - gamma) * (1 - p) + p
        assert circuit(gamma, p)[1] == pytest.approx(expected_excited, abs=1e-6)

    def test_thermal_relaxation_error_kwargs(self):
        op = ch.ThermalRelaxationError(pe=0.1, t1=1.2, t2=1.3, tg=0.1, wires=0)
        assert op.parameters == [0.1, 1.2, 1.3, 0.1]
        assert len(op.kraus_matrices()) == 6

    def test_reset_error_sum_exactly_one_allowed(self):
        k = ch.ResetError.compute_kraus_matrices(0.4, 0.6)
        assert len(k) == 5
        assert onp.allclose(k[0], onp.zeros((2, 2)), atol=1e-6)
        assert_trace_preserving(k)

    def test_pauli_error_does_not_validate_in_compute(self):
        # compute_kraus_matrices has no probability validation; p=1.5 does not raise.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k = ch.PauliError.compute_kraus_matrices(1.5, "Z")
        assert len(k) == 2
        assert onp.allclose(k[1], onp.sqrt(1.5 + EPS) * onp.array([[1, 0], [0, -1]]), atol=1e-6)
        assert k[0].shape == (2, 2)

    def test_operations_recorded_in_quantum_script(self):
        ops = [
            ch.AmplitudeDamping(0.1, wires=0),
            ch.GeneralizedAmplitudeDamping(0.1, 0.2, wires=0),
            ch.PhaseDamping(0.1, wires=0),
            ch.DepolarizingChannel(0.1, wires=0),
            ch.BitFlip(0.1, wires=0),
            ch.PhaseFlip(0.1, wires=0),
            ch.ResetError(0.1, 0.1, wires=0),
            ch.PauliError("X", 0.1, wires=0),
            ch.ThermalRelaxationError(0.1, 1.0, 1.0, 0.1, wires=0),
            ch.QubitChannel(_phase_flip_kraus(0.1), wires=0),
        ]
        script = qml.tape.QuantumScript(ops)
        assert len(script.operations) == len(ops)
        assert all(isinstance(op, Channel) for op in script.operations)

# === Segment 1 ===
import warnings
import numpy as onp
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane.operation import Channel, PennyLaneDeprecationWarning
from pennylane.wires import Wires

def _apply_kraus(ks, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = onp.zeros_like(rho, dtype=complex)
    for K in ks:
        K = onp.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi(ks, d):
    """Choi matrix of a channel given by Kraus operators (d x d)."""
    J = onp.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = onp.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus(ks, Eij)
            J += onp.kron(Eij, out)
    return J

def _random_density(d, seed=42):
    rng = onp.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / onp.trace(rho)

def _random_unitary(d, seed=42):
    rng = onp.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = onp.linalg.qr(Z)
    ph = onp.diag(R) / onp.abs(onp.diag(R))
    return Q * ph

def test_qsc_r1_pauli_error_complex_p_single_y_s1_1():
    """PCV-COLLAPSED: single Y operator with complex p exercises L649."""
    p = 0.5 + 0.3j
    ks = ch.PauliError.compute_kraus_matrices(p, ['Y'])
    K0, K1 = ks
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    onp.testing.assert_allclose(K0, onp.sqrt(1 - p + onp.finfo(float).eps) * onp.eye(2), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(K1, onp.sqrt(p + onp.finfo(float).eps) * Y, rtol=1e-06, atol=1e-07)
    assert onp.max(onp.abs(onp.imag(K1))) > 0.001

def test_qsc_r1_pauli_error_complex_p_three_qubit_y_string_s1_2():
    """PCV-COLLAPSED: 3-qubit Pauli string with Y and complex p."""
    p = 0.2 + 0.4j
    ops = ['I', 'Y', 'X']
    ks = ch.PauliError.compute_kraus_matrices(p, ops)
    K0, K1 = ks
    I2 = onp.eye(2, dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    expected = onp.kron(I2, onp.kron(Y, X))
    onp.testing.assert_allclose(K1, onp.sqrt(p + onp.finfo(float).eps) * expected, rtol=1e-06, atol=1e-07)
    assert onp.max(onp.abs(onp.imag(K1))) > 0.001

def test_qsc_r1_pauli_error_real_p_no_y_stays_real_s1_3():
    """Sanity: without Y and real p, K1 stays real (no imaginary phase)."""
    p = 0.4
    ks = ch.PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    K0, K1 = ks
    assert onp.max(onp.abs(onp.imag(K1))) == 0.0
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    onp.testing.assert_allclose(K1, onp.sqrt(p + onp.finfo(float).eps) * onp.kron(X, Z), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_kraus_and_action_s1_4():
    gamma = 0.37
    ks = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = ks
    onp.testing.assert_allclose(K0, onp.diag([1.0, onp.sqrt(1 - gamma + onp.finfo(float).eps)]), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(K1, onp.sqrt(gamma + onp.finfo(float).eps) * onp.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    psi = onp.array([0.6, 0.8 * onp.exp(1j * onp.pi / 3)], dtype=complex)
    rho = onp.outer(psi, psi.conj())
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(out[0, 1], rho[0, 1] * onp.sqrt(1 - gamma + onp.finfo(float).eps), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_invalid_gamma_s1_5():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_generalized_amplitude_damping_s1_6():
    gamma, p = (0.3, 0.4)
    ks = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = onp.array([[1, 0], [0, 0]], dtype=complex)
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(out[1, 1], p * gamma, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(out[0, 0], 1 - p * gamma, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_invalid_s1_7():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r1_phase_damping_s1_8():
    gamma = 0.6
    ks = ch.PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = ks
    onp.testing.assert_allclose(K0, onp.diag([1.0, onp.sqrt(1 - gamma + onp.finfo(float).eps)]), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(K1, onp.diag([0.0, onp.sqrt(gamma + onp.finfo(float).eps)]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    psi = onp.array([0.6, 0.8 * onp.exp(1j * onp.pi / 3)], dtype=complex)
    rho = onp.outer(psi, psi.conj())
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(out[0, 1], rho[0, 1] * onp.sqrt(1 - gamma + onp.finfo(float).eps), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_invalid_s1_9():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r1_depolarizing_channel_s1_10():
    p = 0.3
    ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=7)
    out = _apply_kraus(ks, rho)
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    onp.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_invalid_s1_11():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_r1_bit_flip_s1_12():
    p = 0.25
    ks = ch.BitFlip.compute_kraus_matrices(p)
    K0, K1 = ks
    onp.testing.assert_allclose(K0, onp.sqrt(1 - p + onp.finfo(float).eps) * onp.eye(2), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(K1, onp.sqrt(p + onp.finfo(float).eps) * onp.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = onp.array([[1, 0], [0, 0]], dtype=complex)
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(out[0, 0], 1 - p, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(out[1, 1], p, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bit_flip_invalid_s1_13():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.BitFlip.compute_kraus_matrices(-0.2)

def test_qsc_r1_reset_error_s1_14():
    p0, p1 = (0.2, 0.3)
    ks = ch.ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = onp.array([[0, 0], [0, 1]], dtype=complex)
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(out[0, 0], p0, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(out[1, 1], 1 - p0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reset_error_invalid_s1_15():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(1.5, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.1, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r1_phase_flip_s1_16():
    p = 0.35
    ks = ch.PhaseFlip.compute_kraus_matrices(p)
    K0, K1 = ks
    onp.testing.assert_allclose(K0, onp.sqrt(1 - p + onp.finfo(float).eps) * onp.eye(2), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(K1, onp.sqrt(p + onp.finfo(float).eps) * onp.diag([1, -1]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    psi = onp.array([0.6, 0.8 * onp.exp(1j * onp.pi / 3)], dtype=complex)
    rho = onp.outer(psi, psi.conj())
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(out[0, 1], rho[0, 1] * (1 - 2 * p), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_flip_invalid_s1_17():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PhaseFlip.compute_kraus_matrices(1.5)

def test_qsc_r1_pauli_error_constructor_and_validation_s1_18():
    op = ch.PauliError(['X', 'Y'], 0.3, wires=[0, 1])
    assert op.hyperparameters['operators'] == ['X', 'Y']
    assert op.resource_params == {'operators': ['X', 'Y']}
    assert op.num_params == 1
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        ch.PauliError(['A', 'X'], 0.3, wires=[0, 1])
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PauliError(['X', 'Y'], 1.5, wires=[0, 1])
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        ch.PauliError(['X', 'Y'], 0.3, wires=[0])

def test_qsc_r1_pauli_error_unflatten_roundtrip_s1_19():
    op = ch.PauliError(['X', 'Z'], 0.25, wires=[0, 1])
    data, metadata = op._flatten()
    rebuilt = ch.PauliError._unflatten(data, metadata)
    assert rebuilt.hyperparameters['operators'] == ['X', 'Z']
    assert rebuilt.wires == op.wires
    onp.testing.assert_allclose(rebuilt.data[0], op.data[0])

def test_qsc_r1_qubit_channel_valid_and_action_s1_20():
    U = _random_unitary(2, seed=11)
    gamma = 0.2
    K0 = onp.sqrt(1 - gamma) * U
    K1 = onp.sqrt(gamma) * onp.array([[0, 1], [0, 0]], dtype=complex)
    K0 = onp.diag([1.0, onp.sqrt(1 - gamma)]).astype(complex)
    K1 = onp.sqrt(gamma) * onp.array([[0, 1], [0, 0]], dtype=complex)
    qc = ch.QubitChannel([K0, K1], wires=0)
    ks = ch.QubitChannel.compute_kraus_matrices(K0, K1)
    assert len(ks) == 2
    onp.testing.assert_allclose(ks[0], K0)
    onp.testing.assert_allclose(ks[1], K1)
    rho = _random_density(2, seed=13)
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_flatten_s1_21():
    K0 = onp.diag([1.0, onp.sqrt(0.8)]).astype(complex)
    K1 = onp.sqrt(0.2) * onp.array([[0, 1], [0, 0]], dtype=complex)
    qc = ch.QubitChannel([K0, K1], wires=0)
    data, metadata = qc._flatten()
    assert len(data) == 1
    assert len(data[0]) == 2
    onp.testing.assert_allclose(data[0][0], K0)
    onp.testing.assert_allclose(data[0][1], K1)

def test_qsc_r1_thermal_relaxation_small_t2_s1_22():
    pe, t1, t2, tg = (0.1, 10.0, 5.0, 1.0)
    ks = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = onp.array([[1, 0], [0, 0]], dtype=complex)
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s1_23():
    pe, t1, t2, tg = (0.1, 5.0, 8.0, 1.0)
    ks = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    tp = sum((K.conj().T @ K for K in ks))
    onp.testing.assert_allclose(tp, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=17)
    out = _apply_kraus(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_invalid_s1_24():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time tg'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time parameter'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter: T_2 <= 0'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 5.0, 12.0, 1.0)

def test_qsc_r1_channel_instances_are_channels_s1_25():
    for cls, args in [(ch.AmplitudeDamping, (0.1, 0)), (ch.GeneralizedAmplitudeDamping, (0.1, 0.2, 0)), (ch.PhaseDamping, (0.1, 0)), (ch.DepolarizingChannel, (0.1, 0)), (ch.BitFlip, (0.1, 0)), (ch.PhaseFlip, (0.1, 0)), (ch.ResetError, (0.1, 0.2, 0)), (ch.ThermalRelaxationError, (0.1, 10.0, 5.0, 1.0, 0))]:
        op = cls(*args)
        assert isinstance(op, Channel)

def test_qsc_r1_module_all_exports_s1_26():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert set(ch.__all__) == expected
    assert ch.__qubit_channels__ == expected

# === Segment 2 ===
import warnings
import numpy as onp
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane.operation import Channel, PennyLaneDeprecationWarning
from pennylane.wires import Wires

def _apply_kraus_s2(ks, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = onp.zeros_like(rho, dtype=complex)
    for K in ks:
        K = onp.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi_s2(ks, d):
    """Choi matrix of a channel given by Kraus operators (d x d)."""
    J = onp.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = onp.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus_s2(ks, Eij)
            J += onp.kron(Eij, out)
    return J

def _random_density_s2(d, seed=42):
    rng = onp.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / onp.trace(rho)

def _random_unitary_s2(d, seed=42):
    rng = onp.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = onp.linalg.qr(Z)
    ph = onp.diag(R) / onp.abs(onp.diag(R))
    return Q * ph

def test_qsc_r1_qubit_channel_validation_s2_1():
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        ch.QubitChannel([onp.eye(2), onp.zeros((2, 3))], wires=0)
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        ch.QubitChannel([onp.eye(2), onp.eye(4)], wires=0)
    with pytest.raises((ValueError, IndexError)):
        ch.QubitChannel([onp.eye(2), onp.zeros(4)], wires=0)
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        ch.QubitChannel([onp.eye(2) * 2.0], wires=0)

# === Segment 3 ===
import warnings
import numpy as onp
import pytest
import pennylane as qml
import pennylane.ops.channel as ch
from pennylane.operation import Channel, PennyLaneDeprecationWarning
from pennylane.wires import Wires

def _apply_kraus_s3(ks, rho):
    """Channel action sum_i K_i rho K_i^dagger."""
    out = onp.zeros_like(rho, dtype=complex)
    for K in ks:
        K = onp.asarray(K, dtype=complex)
        out = out + K @ rho @ K.conj().T
    return out

def _choi_s3(ks, d):
    """Choi matrix of a channel given Kraus operators (d = input dim)."""
    J = onp.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = onp.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            block = _apply_kraus_s3(ks, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
    return J

def _complex_mixed_rho(d, seed=42):
    rng = onp.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / onp.trace(rho)
    return rho

def _complex_unitary(d, seed=7):
    rng = onp.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = onp.linalg.qr(Z)
    ph = onp.diag(R) / onp.abs(onp.diag(R))
    return Q * ph

def test_qsc_r2_depolarizing_kraus_exact_and_tp_s3_1():
    """Exact Kraus matrices for DepolarizingChannel + trace preservation."""
    p = 0.37
    ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    I = onp.eye(2, dtype=complex)
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    eps = qml.math.eps
    expected = [onp.sqrt(1 - p + eps) * I, onp.sqrt(p / 3 + eps) * X, onp.sqrt(p / 3 + eps) * Y, onp.sqrt(p / 3 + eps) * Z]
    for K, E in zip(ks, expected):
        onp.testing.assert_allclose(onp.asarray(K, dtype=complex), E, rtol=1e-06, atol=1e-07)
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, I, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_channel_action_on_complex_rho_s3_2():
    """Depolarizing channel action matches analytic formula on complex mixed rho."""
    p = 0.23
    rho = _complex_mixed_rho(2, seed=11)
    ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
    out = _apply_kraus_s3(ks, rho)
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    onp.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_y_operator_kraus_exact_s3_3():
    """PauliError with a Y operator: exact Kraus matrices and channel action."""
    p = 0.31
    operators = ['X', 'Y']
    ks = ch.PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    P = onp.kron(X, Y)
    eps = qml.math.eps
    onp.testing.assert_allclose(onp.asarray(ks[0], dtype=complex), onp.sqrt(1 - p + eps) * onp.eye(4, dtype=complex), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.asarray(ks[1], dtype=complex), onp.sqrt(p + eps) * P, rtol=1e-06, atol=1e-07)
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_y_channel_action_complex_rho_s3_4():
    """PauliError with Y acts as (1-p) rho + p P rho P on a complex 2-qubit rho."""
    p = 0.27
    operators = ['Y', 'Z']
    rho = _complex_mixed_rho(4, seed=21)
    ks = ch.PauliError.compute_kraus_matrices(p, operators)
    out = _apply_kraus_s3(ks, rho)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    P = onp.kron(Y, Z)
    expected = (1 - p) * rho + p * (P @ rho @ P)
    onp.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_validation_contracts_s3_5():
    """PauliError constructor validation contracts."""
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        ch.PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        ch.PauliError(['X', 'Y'], 0.1, wires=[0])

def test_qsc_r2_qubit_channel_construction_and_action_s3_6():
    """QubitChannel construction, trace preservation, and channel action."""
    gamma = 0.3
    K0 = onp.array([[1.0, 0.0], [0.0, onp.sqrt(1 - gamma)]], dtype=complex)
    K1 = onp.array([[0.0, onp.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    op = ch.QubitChannel([K0, K1], wires=0)
    assert op.wires == Wires([0])
    assert len(op.data) == 2
    rho = _complex_mixed_rho(2, seed=31)
    out = _apply_kraus_s3([K0, K1], rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    ks = op.compute_kraus_matrices(*op.data)
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_validation_contracts_s3_7():
    """QubitChannel validation: non-square, mismatched shapes, non-TP."""
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        ch.QubitChannel([onp.ones((2, 3))], wires=0)
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        ch.QubitChannel([onp.eye(2), onp.eye(4)], wires=0)
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        ch.QubitChannel([onp.eye(2) * 2.0], wires=0)

def test_qsc_r2_qubit_channel_flatten_roundtrip_s3_8():
    """QubitChannel._flatten produces data and metadata consistent with reconstruction."""
    K0 = onp.array([[1.0, 0.0], [0.0, onp.sqrt(0.5)]], dtype=complex)
    K1 = onp.array([[0.0, onp.sqrt(0.5)], [0.0, 0.0]], dtype=complex)
    op = ch.QubitChannel([K0, K1], wires=0)
    data, metadata = op._flatten()
    assert len(data) == 1
    assert len(metadata) == 2
    reconstructed = ch.QubitChannel(list(data[0]), wires=metadata[0])
    assert reconstructed.wires == op.wires
    for a, b in zip(reconstructed.data, op.data):
        onp.testing.assert_allclose(onp.asarray(a, dtype=complex), onp.asarray(b, dtype=complex))

def test_qsc_r2_amplitude_damping_kraus_and_action_s3_9():
    """AmplitudeDamping exact Kraus matrices and action on complex rho."""
    gamma = 0.42
    ks = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    eps = qml.math.eps
    K0 = onp.diag([1.0, onp.sqrt(1 - gamma + eps)])
    K1 = onp.sqrt(gamma + eps) * onp.array([[0, 1], [0, 0]], dtype=complex)
    onp.testing.assert_allclose(onp.asarray(ks[0], dtype=complex), K0, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.asarray(ks[1], dtype=complex), K1, rtol=1e-06, atol=1e-07)
    rho = _complex_mixed_rho(2, seed=41)
    out = _apply_kraus_s3(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(1.5)

def test_qsc_r2_generalized_amplitude_damping_kraus_s3_10():
    """GeneralizedAmplitudeDamping exact Kraus matrices and trace preservation."""
    gamma, p = (0.3, 0.6)
    ks = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    eps = qml.math.eps
    K0 = onp.sqrt(1 - p + eps) * onp.diag([1.0, onp.sqrt(1 - gamma + eps)])
    K1 = onp.sqrt(1 - p + eps) * onp.sqrt(gamma) * onp.array([[0, 1], [0, 0]], dtype=complex)
    K2 = onp.sqrt(p + eps) * onp.diag([onp.sqrt(1 - gamma + eps), 1.0])
    K3 = onp.sqrt(p + eps) * onp.sqrt(gamma) * onp.array([[0, 0], [1, 0]], dtype=complex)
    for K, E in zip(ks, [K0, K1, K2, K3]):
        onp.testing.assert_allclose(onp.asarray(K, dtype=complex), E, rtol=1e-06, atol=1e-07)
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r2_phase_damping_kraus_s3_11():
    """PhaseDamping exact Kraus matrices and dephasing action."""
    gamma = 0.55
    ks = ch.PhaseDamping.compute_kraus_matrices(gamma)
    assert len(ks) == 2
    eps = qml.math.eps
    K0 = onp.diag([1.0, onp.sqrt(1 - gamma + eps)])
    K1 = onp.diag([0.0, onp.sqrt(gamma + eps)])
    onp.testing.assert_allclose(onp.asarray(ks[0], dtype=complex), K0, rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.asarray(ks[1], dtype=complex), K1, rtol=1e-06, atol=1e-07)
    rho = _complex_mixed_rho(2, seed=51)
    out = _apply_kraus_s3(ks, rho)
    expected = onp.array([[rho[0, 0], rho[0, 1] * onp.sqrt(1 - gamma + eps)], [rho[1, 0] * onp.sqrt(1 - gamma + eps), rho[1, 1]]], dtype=complex)
    onp.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bitflip_and_phaseflip_kraus_s3_12():
    """BitFlip and PhaseFlip exact Kraus matrices and action."""
    p = 0.25
    eps = qml.math.eps
    ks_bf = ch.BitFlip.compute_kraus_matrices(p)
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    onp.testing.assert_allclose(onp.asarray(ks_bf[0], dtype=complex), onp.sqrt(1 - p + eps) * onp.eye(2), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.asarray(ks_bf[1], dtype=complex), onp.sqrt(p + eps) * X, rtol=1e-06, atol=1e-07)
    ks_pf = ch.PhaseFlip.compute_kraus_matrices(p)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    onp.testing.assert_allclose(onp.asarray(ks_pf[0], dtype=complex), onp.sqrt(1 - p + eps) * onp.eye(2), rtol=1e-06, atol=1e-07)
    onp.testing.assert_allclose(onp.asarray(ks_pf[1], dtype=complex), onp.sqrt(p + eps) * Z, rtol=1e-06, atol=1e-07)
    rho = _complex_mixed_rho(2, seed=61)
    out_bf = _apply_kraus_s3(ks_bf, rho)
    expected_bf = (1 - p) * rho + p * (X @ rho @ X)
    onp.testing.assert_allclose(out_bf, expected_bf, rtol=1e-06, atol=1e-07)
    out_pf = _apply_kraus_s3(ks_pf, rho)
    expected_pf = (1 - p) * rho + p * (Z @ rho @ Z)
    onp.testing.assert_allclose(out_pf, expected_pf, rtol=1e-06, atol=1e-07)

def test_qsc_r2_reset_error_kraus_s3_13():
    """ResetError exact Kraus matrices and trace preservation."""
    p0, p1 = (0.2, 0.3)
    ks = ch.ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    eps = qml.math.eps
    K0 = onp.sqrt(1 - p0 - p1 + eps) * onp.eye(2)
    K1 = onp.sqrt(p0 + eps) * onp.array([[1, 0], [0, 0]], dtype=complex)
    K2 = onp.sqrt(p0 + eps) * onp.array([[0, 1], [0, 0]], dtype=complex)
    K3 = onp.sqrt(p1 + eps) * onp.array([[0, 0], [1, 0]], dtype=complex)
    K4 = onp.sqrt(p1 + eps) * onp.array([[0, 0], [0, 1]], dtype=complex)
    for K, E in zip(ks, [K0, K1, K2, K3, K4]):
        onp.testing.assert_allclose(onp.asarray(K, dtype=complex), E, rtol=1e-06, atol=1e-07)
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.1, 1.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.7, 0.7)

def test_qsc_r2_thermal_relaxation_small_t2_s3_14():
    """ThermalRelaxationError with t2 <= t1 (small-t2 branch)."""
    pe, t1, t2, tg = (0.1, 2.0, 1.0, 0.5)
    ks = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_mixed_rho(2, seed=71)
    out = _apply_kraus_s3(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_large_t2_s3_15():
    """ThermalRelaxationError with t2 > t1 (large-t2 branch)."""
    pe, t1, t2, tg = (0.1, 1.0, 1.8, 0.5)
    ks = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(2), rtol=1e-06, atol=1e-07)
    rho = _complex_mixed_rho(2, seed=73)
    out = _apply_kraus_s3(ks, rho)
    onp.testing.assert_allclose(onp.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_validation_contracts_s3_16():
    """ThermalRelaxationError parameter validation contracts."""
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, -0.1)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.0, 0.1)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.0, 0.1)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

def test_qsc_r2_choi_consistency_depolarizing_vs_pauli_error_s3_17():
    """Differential: DepolarizingChannel Choi matches PauliError with X,Y,Z mixture."""
    p = 0.3
    ks_dep = ch.DepolarizingChannel.compute_kraus_matrices(p)
    J_dep = _choi_s3(ks_dep, 2)
    I = onp.eye(2, dtype=complex)
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    ks_equiv = [onp.sqrt(1 - p) * I, onp.sqrt(p / 3) * X, onp.sqrt(p / 3) * Y, onp.sqrt(p / 3) * Z]
    J_equiv = _choi_s3(ks_equiv, 2)
    onp.testing.assert_allclose(J_dep, J_equiv, rtol=1e-05, atol=1e-06)

def test_qsc_r2_pauli_error_identity_operator_s3_18():
    """PauliError with all-identity operators acts as identity channel."""
    p = 0.4
    ks = ch.PauliError.compute_kraus_matrices(p, ['I', 'I'])
    rho = _complex_mixed_rho(4, seed=91)
    out = _apply_kraus_s3(ks, rho)
    onp.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_three_qubit_y_string_s3_19():
    """PauliError with a 3-qubit Y-containing string: exact Kraus and TP."""
    p = 0.15
    operators = ['X', 'Y', 'Z']
    ks = ch.PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    X = onp.array([[0, 1], [1, 0]], dtype=complex)
    Y = onp.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = onp.array([[1, 0], [0, -1]], dtype=complex)
    P = onp.kron(onp.kron(X, Y), Z)
    eps = qml.math.eps
    onp.testing.assert_allclose(onp.asarray(ks[1], dtype=complex), onp.sqrt(p + eps) * P, rtol=1e-06, atol=1e-07)
    s = sum((onp.asarray(K, dtype=complex).conj().T @ onp.asarray(K, dtype=complex) for K in ks))
    onp.testing.assert_allclose(s, onp.eye(8), rtol=1e-06, atol=1e-07)
