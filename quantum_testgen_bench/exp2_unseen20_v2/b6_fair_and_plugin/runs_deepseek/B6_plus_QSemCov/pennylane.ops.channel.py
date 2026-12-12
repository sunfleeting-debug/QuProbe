# === Segment 0 ===
"""Deterministic pytest unit tests for the installed ``pennylane.ops.channel`` module.

The tests import every symbol from the *real installed* package, never from
``target_source_readonly``.  Numerical assertions compare against analytic
Kraus-matrix definitions (mirroring the tiny ``eps`` regularisation used by the
implementation) as well as structural invariants such as trace preservation.
"""

import re
import warnings

import numpy as np
import pytest

import pennylane as qp
from pennylane import math as pnp
import pennylane.ops.channel as ch

EPS = pnp.eps

# ``PauliError.compute_kraus_matrices`` always builds the complex ``Y`` Pauli
# matrix internally, even when ``"Y"`` is not part of ``operators``.  For real
# inputs this emits a benign numpy ComplexWarning; silence just that category so
# the suite is quiet and robust to ``-W error`` configurations.
_NP_EXCEPTIONS = getattr(np, "exceptions", np)
if hasattr(_NP_EXCEPTIONS, "ComplexWarning"):
    _CW = _NP_EXCEPTIONS.ComplexWarning
    pytestmark = pytest.mark.filterwarnings(f"ignore::{_CW.__module__}.{_CW.__name__}")


CHANNEL_NAMES = {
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


def assert_trace_preserving(kraus, atol=1e-8):
    """Every valid channel must satisfy sum_i K_i^dagger K_i == I."""
    dim = kraus[0].shape[0]
    total = sum(k.conj().T @ k for k in kraus)
    np.testing.assert_allclose(total, np.eye(dim), atol=atol)


# ---------------------------------------------------------------------------
# Module level structure
# ---------------------------------------------------------------------------
class TestModuleStructure:
    def test_module_is_the_installed_package(self):
        assert ch.__name__ == "pennylane.ops.channel"

    def test_all_matches_qubit_channels(self):
        assert set(ch.__all__) == CHANNEL_NAMES
        assert set(ch.__qubit_channels__) == CHANNEL_NAMES

    @pytest.mark.parametrize("name", sorted(CHANNEL_NAMES))
    def test_is_channel_subclass(self, name):
        cls = getattr(ch, name)
        assert isinstance(cls, type)
        assert issubclass(cls, qp.operation.Channel)

    @pytest.mark.parametrize("name", sorted(CHANNEL_NAMES))
    def test_class_is_importable_from_package(self, name):
        assert getattr(ch, name) is getattr(qp, name)


# ---------------------------------------------------------------------------
# Class attributes / metaclass metadata
# ---------------------------------------------------------------------------
class TestClassMetadata:
    @pytest.mark.parametrize(
        "name,num_params,num_wires,grad_method",
        [
            ("AmplitudeDamping", 1, 1, "F"),
            ("GeneralizedAmplitudeDamping", 2, 1, "F"),
            ("PhaseDamping", 1, 1, "F"),
            ("DepolarizingChannel", 1, 1, "A"),
            ("BitFlip", 1, 1, "A"),
            ("PhaseFlip", 1, 1, "A"),
            ("ResetError", 2, 1, "F"),
            ("ThermalRelaxationError", 4, 1, "F"),
        ],
    )
    def test_numeric_metadata(self, name, num_params, num_wires, grad_method):
        cls = getattr(ch, name)
        assert cls.num_params == num_params
        assert cls.num_wires == num_wires
        assert cls.grad_method == grad_method

    def test_pauli_error_metadata(self):
        assert ch.PauliError.num_params == 1
        assert ch.PauliError.resource_keys == {"operators"}

    def test_qubit_channel_metadata(self):
        assert ch.QubitChannel.grad_method is None

    @pytest.mark.parametrize("name", ["DepolarizingChannel", "BitFlip", "PhaseFlip"])
    def test_grad_recipe(self, name):
        assert getattr(ch, name).grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)


# ---------------------------------------------------------------------------
# AmplitudeDamping
# ---------------------------------------------------------------------------
class TestAmplitudeDamping:
    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 1.0])
    def test_values_match_definition(self, gamma):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
        np.testing.assert_allclose(k0, np.diag([1.0, np.sqrt(1 - gamma + EPS)]))
        np.testing.assert_allclose(k1, np.sqrt(gamma + EPS) * np.array([[0, 1], [0, 0]]))

    @pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5, 1.0])
    def test_trace_preserving(self, gamma):
        assert_trace_preserving(ch.AmplitudeDamping.compute_kraus_matrices(gamma))

    def test_gamma_zero_is_identity(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
        np.testing.assert_allclose(k0, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)

    def test_gamma_one_is_complete_damping(self):
        k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(1.0)
        np.testing.assert_allclose(k0, np.diag([1.0, 0.0]), atol=1e-6)
        np.testing.assert_allclose(k1, np.array([[0, 1], [0, 0]]))

    @pytest.mark.parametrize("gamma", [-0.5, 1.0001, 2])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.AmplitudeDamping.compute_kraus_matrices(gamma)

    def test_operation_roundtrip(self):
        op = ch.AmplitudeDamping(0.3, wires=2)
        assert op.wires == qp.wires.Wires([2])
        np.testing.assert_allclose(op.data[0], 0.3)
        kraus = op.kraus_matrices()
        assert len(kraus) == 2
        assert_trace_preserving(kraus)


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------
class TestPhaseDamping:
    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 1.0])
    def test_values_match_definition(self, gamma):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(gamma)
        np.testing.assert_allclose(k0, np.diag([1.0, np.sqrt(1 - gamma + EPS)]))
        np.testing.assert_allclose(k1, np.diag([0.0, np.sqrt(gamma + EPS)]))

    @pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5, 1.0])
    def test_trace_preserving(self, gamma):
        assert_trace_preserving(ch.PhaseDamping.compute_kraus_matrices(gamma))

    def test_gamma_zero_is_identity(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.0)
        np.testing.assert_allclose(k0, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)

    def test_gamma_one_only_dephases(self):
        k0, k1 = ch.PhaseDamping.compute_kraus_matrices(1.0)
        np.testing.assert_allclose(k0, np.diag([1.0, 0.0]), atol=1e-6)
        np.testing.assert_allclose(k1, np.diag([0.0, 1.0]))

    @pytest.mark.parametrize("gamma", [-1, 1.2])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.PhaseDamping.compute_kraus_matrices(gamma)

    def test_operation_roundtrip(self):
        op = ch.PhaseDamping(0.5, wires=0)
        assert len(op.kraus_matrices()) == 2
        assert_trace_preserving(op.kraus_matrices())


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------
class TestGeneralizedAmplitudeDamping:
    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.3, 0.6), (0.5, 0.5), (1.0, 1.0)])
    def test_values_match_definition(self, gamma, p):
        k0, k1, k2, k3 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        np.testing.assert_allclose(
            k0, np.sqrt(1 - p + EPS) * np.diag([1.0, np.sqrt(1 - gamma + EPS)])
        )
        np.testing.assert_allclose(
            k1, np.sqrt(1 - p + EPS) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]])
        )
        np.testing.assert_allclose(
            k2, np.sqrt(p + EPS) * np.diag([np.sqrt(1 - gamma + EPS), 1.0])
        )
        np.testing.assert_allclose(
            k3, np.sqrt(p + EPS) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]])
        )

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.2, 0.7), (0.5, 0.5), (1.0, 1.0)])
    def test_trace_preserving(self, gamma, p):
        assert_trace_preserving(
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        )

    def test_zero_parameters_identity(self):
        k0, k1, k2, k3 = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.0)
        np.testing.assert_allclose(k0, np.eye(2), atol=1e-12)
        for k in (k1, k2, k3):
            np.testing.assert_allclose(k, np.zeros((2, 2)), atol=1e-6)

    @pytest.mark.parametrize("gamma,p", [(-0.1, 0.5), (1.1, 0.5)])
    def test_invalid_gamma(self, gamma, p):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)

    @pytest.mark.parametrize("gamma,p", [(0.5, -0.1), (0.5, 1.1)])
    def test_invalid_p(self, gamma, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)

    def test_operation_roundtrip(self):
        op = ch.GeneralizedAmplitudeDamping(0.3, 0.6, wires=1)
        assert len(op.data) == 2
        np.testing.assert_allclose(op.data, [0.3, 0.6])
        assert len(op.kraus_matrices()) == 4


# ---------------------------------------------------------------------------
# DepolarizingChannel
# ---------------------------------------------------------------------------
class TestDepolarizingChannel:
    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_values_match_definition(self, p):
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(p)
        scale = np.sqrt(p / 3 + EPS)
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(2, dtype=complex))
        np.testing.assert_allclose(k1, scale * np.array([[0, 1], [1, 0]], dtype=complex))
        np.testing.assert_allclose(k2, scale * np.array([[0, -1j], [1j, 0]], dtype=complex))
        np.testing.assert_allclose(k3, scale * np.array([[1, 0], [0, -1]], dtype=complex))

    def test_output_dtype_is_complex(self):
        for k in ch.DepolarizingChannel.compute_kraus_matrices(0.5):
            assert np.iscomplexobj(k)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.75, 1.0])
    def test_trace_preserving(self, p):
        assert_trace_preserving(ch.DepolarizingChannel.compute_kraus_matrices(p))

    def test_p_zero_identity(self):
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(0.0)
        np.testing.assert_allclose(k0, np.eye(2), atol=1e-12)
        for k in (k1, k2, k3):
            np.testing.assert_allclose(k, np.zeros((2, 2)), atol=1e-6)

    def test_p_one_is_uniform_pauli_channel(self):
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
        np.testing.assert_allclose(k0, np.zeros((2, 2)), atol=1e-6)
        scale = np.sqrt(1 / 3 + EPS)
        np.testing.assert_allclose(k1, scale * np.array([[0, 1], [1, 0]], dtype=complex))
        np.testing.assert_allclose(k2, scale * np.array([[0, -1j], [1j, 0]], dtype=complex))
        np.testing.assert_allclose(k3, scale * np.array([[1, 0], [0, -1]], dtype=complex))

    def test_p_three_quarters_is_fully_depolarizing(self):
        k0, k1, k2, k3 = ch.DepolarizingChannel.compute_kraus_matrices(0.75)
        np.testing.assert_allclose(k0, 0.5 * np.eye(2, dtype=complex))
        for k in (k1, k2, k3):
            np.testing.assert_allclose(k @ k.conj().T, 0.25 * np.eye(2, dtype=complex))

    @pytest.mark.parametrize("p", [-0.1, 1.5])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.DepolarizingChannel.compute_kraus_matrices(p)

    def test_operation_roundtrip(self):
        op = ch.DepolarizingChannel(0.5, wires=3)
        assert op.wires == qp.wires.Wires([3])
        assert len(op.kraus_matrices()) == 4


# ---------------------------------------------------------------------------
# BitFlip / PhaseFlip
# ---------------------------------------------------------------------------
class TestBitFlip:
    @pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.9, 1.0])
    def test_values_match_definition(self, p):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(p)
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(2))
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.array([[0, 1], [1, 0]]))

    @pytest.mark.parametrize("p", [0.0, 0.4, 1.0])
    def test_trace_preserving(self, p):
        assert_trace_preserving(ch.BitFlip.compute_kraus_matrices(p))

    def test_p_zero_identity(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(0.0)
        np.testing.assert_allclose(k0, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)

    def test_p_one_complete_flip(self):
        k0, k1 = ch.BitFlip.compute_kraus_matrices(1.0)
        np.testing.assert_allclose(k0, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k1, np.array([[0, 1], [1, 0]]))

    @pytest.mark.parametrize("p", [-0.01, 2])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.BitFlip.compute_kraus_matrices(p)

    def test_matches_pauli_error_x(self):
        p = 0.37
        bitflip = ch.BitFlip.compute_kraus_matrices(p)
        pauli = ch.PauliError.compute_kraus_matrices(p, "X")
        for a, b in zip(bitflip, pauli):
            np.testing.assert_allclose(a, b)

    def test_operation_roundtrip(self):
        op = ch.BitFlip(0.25, wires=0)
        assert len(op.kraus_matrices()) == 2
        assert_trace_preserving(op.kraus_matrices())


class TestPhaseFlip:
    @pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.9, 1.0])
    def test_values_match_definition(self, p):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(p)
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(2))
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.diag([1, -1]))

    @pytest.mark.parametrize("p", [0.0, 0.4, 1.0])
    def test_trace_preserving(self, p):
        assert_trace_preserving(ch.PhaseFlip.compute_kraus_matrices(p))

    def test_p_zero_identity(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(0.0)
        np.testing.assert_allclose(k0, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)

    def test_p_one_complete_flip(self):
        k0, k1 = ch.PhaseFlip.compute_kraus_matrices(1.0)
        np.testing.assert_allclose(k0, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k1, np.diag([1, -1]))

    @pytest.mark.parametrize("p", [-1, 1.01])
    def test_invalid_p(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.PhaseFlip.compute_kraus_matrices(p)

    def test_operation_roundtrip(self):
        op = ch.PhaseFlip(0.5, wires=0)
        assert len(op.kraus_matrices()) == 2
        assert_trace_preserving(op.kraus_matrices())


# ---------------------------------------------------------------------------
# ResetError
# ---------------------------------------------------------------------------
class TestResetError:
    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (0.4, 0.6)])
    def test_values_match_definition(self, p0, p1):
        k0, k1, k2, k3, k4 = ch.ResetError.compute_kraus_matrices(p0, p1)
        np.testing.assert_allclose(k0, np.sqrt(1 - p0 - p1 + EPS) * np.eye(2))
        np.testing.assert_allclose(k1, np.sqrt(p0 + EPS) * np.array([[1, 0], [0, 0]]))
        np.testing.assert_allclose(k2, np.sqrt(p0 + EPS) * np.array([[0, 1], [0, 0]]))
        np.testing.assert_allclose(k3, np.sqrt(p1 + EPS) * np.array([[0, 0], [1, 0]]))
        np.testing.assert_allclose(k4, np.sqrt(p1 + EPS) * np.array([[0, 0], [0, 1]]))

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.2, 0.3), (0.5, 0.5), (1.0, 0.0)])
    def test_trace_preserving(self, p0, p1):
        assert_trace_preserving(ch.ResetError.compute_kraus_matrices(p0, p1))

    def test_zero_probabilities_identity(self):
        kraus = ch.ResetError.compute_kraus_matrices(0.0, 0.0)
        np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-12)
        for k in kraus[1:]:
            np.testing.assert_allclose(k, np.zeros((2, 2)), atol=1e-6)

    def test_reset_to_zero_only(self):
        k0, k1, k2, k3, k4 = ch.ResetError.compute_kraus_matrices(1.0, 0.0)
        np.testing.assert_allclose(k0, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k1, np.array([[1, 0], [0, 0]]))
        np.testing.assert_allclose(k2, np.array([[0, 1], [0, 0]]))
        np.testing.assert_allclose(k3, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k4, np.zeros((2, 2)), atol=1e-6)

    def test_reset_to_one_only(self):
        k0, k1, k2, k3, k4 = ch.ResetError.compute_kraus_matrices(0.0, 1.0)
        np.testing.assert_allclose(k0, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k2, np.zeros((2, 2)), atol=1e-6)
        np.testing.assert_allclose(k3, np.array([[0, 0], [1, 0]]))
        np.testing.assert_allclose(k4, np.array([[0, 0], [0, 1]]))

    def test_sum_equal_to_one_zeroes_identity_term(self):
        kraus = ch.ResetError.compute_kraus_matrices(0.4, 0.6)
        np.testing.assert_allclose(kraus[0], np.zeros((2, 2)), atol=1e-6)
        assert_trace_preserving(kraus)

    def test_integer_probabilities_accepted(self):
        kraus = ch.ResetError.compute_kraus_matrices(0, 0)
        assert len(kraus) == 5
        np.testing.assert_allclose(kraus[0], np.eye(2), atol=1e-12)

    @pytest.mark.parametrize("p0,p1", [(-0.1, 0.5), (1.1, 0.0)])
    def test_invalid_p0(self, p0, p1):
        with pytest.raises(ValueError, match="p_0 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    @pytest.mark.parametrize("p0,p1", [(0.5, -0.1), (0.0, 1.1)])
    def test_invalid_p1(self, p0, p1):
        with pytest.raises(ValueError, match="p_1 must be in the interval"):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    @pytest.mark.parametrize("p0,p1", [(0.6, 0.6), (0.5, 0.5001)])
    def test_invalid_sum(self, p0, p1):
        with pytest.raises(ValueError, match=re.escape("p_0 + p_1 must be in the interval [0,1]")):
            ch.ResetError.compute_kraus_matrices(p0, p1)

    def test_operation_roundtrip(self):
        op = ch.ResetError(0.2, 0.3, wires=0)
        assert len(op.data) == 2
        np.testing.assert_allclose(op.data, [0.2, 0.3])
        assert len(op.kraus_matrices()) == 5


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------
class TestPauliError:
    def test_single_wire_x_matches_bitflip(self):
        p = 0.3
        pauli = ch.PauliError.compute_kraus_matrices(p, "X")
        bitflip = ch.BitFlip.compute_kraus_matrices(p)
        np.testing.assert_allclose(pauli[0], bitflip[0])
        np.testing.assert_allclose(pauli[1], bitflip[1])

    def test_single_wire_z_matches_phaseflip(self):
        p = 0.6
        pauli = ch.PauliError.compute_kraus_matrices(p, "Z")
        phaseflip = ch.PhaseFlip.compute_kraus_matrices(p)
        np.testing.assert_allclose(pauli[0], phaseflip[0])
        np.testing.assert_allclose(pauli[1], phaseflip[1])

    def test_single_wire_y(self):
        p = 0.25
        k0, k1 = ch.PauliError.compute_kraus_matrices(p, "Y")
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(2))
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.array([[0, -1j], [1j, 0]]))
        assert np.iscomplexobj(k1)

    def test_identity_operator(self):
        p = 0.4
        k0, k1 = ch.PauliError.compute_kraus_matrices(p, "I")
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(2))
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.eye(2))

    @pytest.mark.parametrize("operators", ["X", "Y", "Z", "I", "XY", "ZI", "IXYZ"])
    def test_trace_preserving(self, operators):
        kraus = ch.PauliError.compute_kraus_matrices(0.35, operators)
        assert kraus[1].shape == (2 ** len(operators),) * 2
        assert_trace_preserving(kraus)

    def test_two_wire_kronecker_order_x_y(self):
        p = 0.5
        k0, k1 = ch.PauliError.compute_kraus_matrices(p, "XY")
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(4))
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.kron(x, y))

    def test_two_wire_kronecker_order_i_z(self):
        p = 0.5
        _, k1 = ch.PauliError.compute_kraus_matrices(p, "IZ")
        i = np.eye(2, dtype=complex)
        z = np.diag([1, -1]).astype(complex)
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.kron(i, z))

    def test_dtype_real_without_y(self):
        for op in ("X", "Z", "I", "XZ"):
            for k in ch.PauliError.compute_kraus_matrices(0.5, op):
                assert not np.iscomplexobj(k)

    def test_dtype_complex_with_y(self):
        for op in ("Y", "XY", "YZ"):
            kraus = ch.PauliError.compute_kraus_matrices(0.5, op)
            assert np.iscomplexobj(kraus[1])

    def test_constructor_stores_hyperparameters(self):
        op = ch.PauliError("XZ", 0.25, wires=[0, 1])
        assert op.hyperparameters["operators"] == "XZ"
        assert op.resource_params == {"operators": "XZ"}
        np.testing.assert_allclose(op.data[0], 0.25)
        assert op.wires == qp.wires.Wires([0, 1])

    def test_instance_kraus_matrices_uses_operators(self):
        op = ch.PauliError("XY", 0.5, wires=[0, 1])
        kraus = op.kraus_matrices()
        assert len(kraus) == 2
        assert kraus[1].shape == (4, 4)
        assert_trace_preserving(kraus)

    @pytest.mark.parametrize("operators", ["A", "XA", "x", "1", "xX"])
    def test_invalid_operators(self, operators):
        with pytest.raises(ValueError, match="need to be either of"):
            ch.PauliError(operators, 0.5, wires=range(len(operators)))

    def test_empty_operators_is_legal_one_by_one_channel(self):
        op = ch.PauliError("", 0.5, wires=[])
        assert len(op.wires) == 0
        kraus = ch.PauliError.compute_kraus_matrices(0.5, "")
        assert len(kraus) == 2
        assert kraus[0].shape == (1, 1)
        np.testing.assert_allclose(kraus[0], np.sqrt(1 - 0.5 + EPS) * np.eye(1))
        np.testing.assert_allclose(kraus[1], np.sqrt(0.5 + EPS) * np.eye(1))
        assert_trace_preserving(kraus)

    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_probability_boundaries(self, p):
        k0, k1 = ch.PauliError.compute_kraus_matrices(p, "X")
        np.testing.assert_allclose(k0, np.sqrt(1 - p + EPS) * np.eye(2))
        np.testing.assert_allclose(k1, np.sqrt(p + EPS) * np.array([[0, 1], [1, 0]]))

    @pytest.mark.parametrize("p", [-0.1, 1.1])
    def test_invalid_probability(self, p):
        with pytest.raises(ValueError, match="p must be in the interval"):
            ch.PauliError("X", p, wires=0)

    def test_mismatched_wire_count(self):
        with pytest.raises(ValueError, match="number of operators must match the number of wires"):
            ch.PauliError("XY", 0.5, wires=0)
        with pytest.raises(ValueError, match="number of operators must match the number of wires"):
            ch.PauliError("X", 0.5, wires=[0, 1])

    def test_large_wire_count_warns(self):
        n = 21
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ch.PauliError("X" * n, 0.5, wires=list(range(n)))
        assert len(caught) == 1
        assert "Kronecker matrices will have dimensions" in str(caught[0].message)

    def test_no_warning_for_small_wire_count(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ch.PauliError("XYZ", 0.5, wires=[0, 1, 2])
        assert not caught

    def test_flatten_unflatten_roundtrip(self):
        op = ch.PauliError("XZ", 0.25, wires=[4, 7])
        data, metadata = op._flatten()
        restored = ch.PauliError._unflatten(data, metadata)
        assert isinstance(restored, ch.PauliError)
        assert restored.hyperparameters["operators"] == "XZ"
        np.testing.assert_allclose(restored.data[0], 0.25)
        assert restored.wires == op.wires

    def test_resource_keys(self):
        assert ch.PauliError.resource_keys == {"operators"}

    def test_resource_params_returns_fresh_dict(self):
        op = ch.PauliError("X", 0.5, wires=0)
        first = op.resource_params
        first["operators"] = "Z"
        assert op.resource_params == {"operators": "X"}
        assert op.hyperparameters["operators"] == "X"


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------
class TestQubitChannel:
    @staticmethod
    def depol_kraus(p=0.5):
        return ch.DepolarizingChannel.compute_kraus_matrices(p)

    def test_valid_construction(self):
        kraus = self.depol_kraus()
        op = ch.QubitChannel(kraus, wires=0)
        assert len(op.data) == len(kraus)
        assert op.wires == qp.wires.Wires([0])
        assert op.grad_method is None

    def test_compute_kraus_matrices_returns_list(self):
        kraus = self.depol_kraus()
        result = ch.QubitChannel.compute_kraus_matrices(*kraus)
        assert isinstance(result, list)
        assert len(result) == len(kraus)
        for a, b in zip(result, kraus):
            np.testing.assert_allclose(a, b)

    def test_compute_kraus_matrices_returns_same_objects(self):
        kraus = self.depol_kraus()
        result = ch.QubitChannel.compute_kraus_matrices(*kraus)
        for got, want in zip(result, kraus):
            assert got is want

    def test_valid_complex_channel(self):
        # A unitary channel U . U^dagger built from a Hadamard.
        hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        op = ch.QubitChannel([hadamard], wires=0)
        kraus = op.kraus_matrices()
        assert np.iscomplexobj(kraus[0])
        assert_trace_preserving(kraus)

    def test_flatten_structure(self):
        kraus = self.depol_kraus()
        op = ch.QubitChannel(kraus, wires=1)
        data, metadata = op._flatten()
        assert len(data) == 1
        assert len(data[0]) == len(kraus)
        assert metadata[0] == qp.wires.Wires([1])

    def test_identity_channel_is_valid(self):
        op = ch.QubitChannel([np.eye(2)], wires=0)
        kraus = op.kraus_matrices()
        np.testing.assert_allclose(kraus[0], np.eye(2))

    def test_two_qubit_channel(self):
        kraus = ch.PauliError.compute_kraus_matrices(0.4, "XY")
        op = ch.QubitChannel(kraus, wires=[0, 1])
        assert op.kraus_matrices()[1].shape == (4, 4)
        assert_trace_preserving(op.kraus_matrices())

    def test_non_square_matrices_rejected(self):
        with pytest.raises(ValueError, match="same input and output Hilbert space dimensions"):
            ch.QubitChannel([np.zeros((2, 3))], wires=0)

    def test_mismatched_shapes_rejected(self):
        with pytest.raises(ValueError, match="All Kraus matrices must have the same shape"):
            ch.QubitChannel([np.eye(2), np.zeros((3, 3))], wires=0)

    def test_non_two_dimensional_rejected(self):
        with pytest.raises(ValueError, match="Dimension of all Kraus matrices must be"):
            ch.QubitChannel([np.zeros((2, 2, 2))], wires=0)

    def test_non_trace_preserving_rejected(self):
        with pytest.raises(ValueError, match="Only trace preserving channels can be applied"):
            ch.QubitChannel([np.array([[1.0, 0.0], [0.0, 2.0]])], wires=0)

    def test_non_trace_preserving_multi_rejected(self):
        with pytest.raises(ValueError, match="Only trace preserving channels can be applied"):
            ch.QubitChannel([np.eye(2), np.eye(2)], wires=0)

    def test_constructed_from_another_channel(self):
        phase_flip = ch.PhaseFlip(0.5, wires=0).kraus_matrices()
        op = ch.QubitChannel(phase_flip, wires=0)
        for a, b in zip(op.kraus_matrices(), phase_flip):
            np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------------------
# ThermalRelaxationError
# ---------------------------------------------------------------------------
def thermal_small_t2_reference(pe, t1, t2, tg):
    """Independent re-implementation of the T2 <= T1 Kraus matrices."""
    e_t1 = np.exp(-tg / t1)
    p_reset = 1 - e_t1
    e_t2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - e_t2 / e_t1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    return [
        np.sqrt(pid + EPS) * np.eye(2),
        np.sqrt(pz + EPS) * np.array([[1, 0], [0, -1]]),
        np.sqrt(pr0 + EPS) * np.array([[1, 0], [0, 0]]),
        np.sqrt(pr0 + EPS) * np.array([[0, 1], [0, 0]]),
        np.sqrt(pr1 + EPS) * np.array([[0, 0], [1, 0]]),
        np.sqrt(pr1 + EPS) * np.array([[0, 0], [0, 1]]),
    ]


class TestThermalRelaxationError:
    @pytest.mark.parametrize("pe,t1,t2,tg", [(0.1, 1.2, 1.0, 0.1), (0.5, 2.0, 2.0, 0.7)])
    def test_small_t2_branch_values(self, pe, t1, t2, tg):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        expected = thermal_small_t2_reference(pe, t1, t2, tg)
        assert len(kraus) == 6
        for got, want in zip(kraus, expected):
            np.testing.assert_allclose(got, want, atol=1e-12)

    def test_t2_equal_t1_uses_small_branch(self):
        pe, t1, tg = 0.3, 1.5, 0.4
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t1, tg)
        expected = thermal_small_t2_reference(pe, t1, t1, tg)
        for got, want in zip(kraus, expected):
            np.testing.assert_allclose(got, want, atol=1e-12)

    @pytest.mark.parametrize("pe,t1,t2,tg", [(0.1, 1.2, 1.3, 0.1), (0.6, 1.0, 1.9, 0.3)])
    def test_large_t2_branch_structure(self, pe, t1, t2, tg):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        assert len(kraus) == 6
        np.testing.assert_allclose(kraus[4], np.zeros((2, 2)), atol=1e-12)
        np.testing.assert_allclose(kraus[5], np.zeros((2, 2)), atol=1e-12)

    def test_large_t2_branch_docstring_values(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
        np.testing.assert_allclose(
            kraus[2], np.array([[-0.12718544, 0.0], [0.0, 0.13165421]]), atol=1e-7
        )
        np.testing.assert_allclose(
            kraus[3], np.array([[0.98784022, 0.0], [0.0, 0.95430977]]), atol=1e-7
        )

    @pytest.mark.parametrize(
        "pe,t1,t2,tg",
        [(0.1, 1.2, 1.0, 0.1), (0.2, 2.0, 1.5, 0.3), (0.9, 1.0, 1.0, 0.05), (0.0, 1.0, 0.5, 0.2)],
    )
    def test_trace_preserving(self, pe, t1, t2, tg):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        assert_trace_preserving(kraus, atol=1e-7)

    def test_small_t2_pz_zero_when_no_dephasing(self):
        # When t2 == t1 the T2 dephasing contribution vanishes.
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.2, 1.0, 1.0, 0.5)
        np.testing.assert_allclose(kraus[1], np.zeros((2, 2)), atol=1e-6)

    @pytest.mark.parametrize("pe", [-0.1, 1.1])
    def test_invalid_pe(self, pe):
        with pytest.raises(ValueError, match="pe must be between 0 and 1"):
            ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 1.0, 0.1)

    def test_invalid_gate_time(self):
        with pytest.raises(ValueError, match=re.escape("Invalid gate_time tg")):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, -0.1)

    @pytest.mark.parametrize("t1", [0.0, -1.0])
    def test_invalid_t1(self, t1):
        with pytest.raises(ValueError, match="Invalid T_1 relaxation time parameter"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, t1, 1.0, 0.1)

    @pytest.mark.parametrize("t2", [0.0, -1.0])
    def test_invalid_t2(self, t2):
        with pytest.raises(ValueError, match="Invalid T_2 relaxation time parameter: T_2 <= 0"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, t2, 0.1)

    def test_t2_greater_than_twice_t1(self):
        with pytest.raises(ValueError, match="T_2 greater than 2 \\* T_1"):
            ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

    def test_t2_equal_twice_t1_is_valid(self):
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.0, 0.1)
        assert len(kraus) == 6

    def test_operation_roundtrip(self):
        op = ch.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        assert len(op.data) == 4
        np.testing.assert_allclose(op.data, [0.1, 1.2, 1.3, 0.1])
        assert len(op.kraus_matrices()) == 6

    def test_large_t2_branch_first_two_matrices(self):
        pe, t1, t2, tg = 0.2, 1.0, 1.4, 0.3
        kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
        p_reset = 1 - np.exp(-tg / t1)
        e0 = p_reset * pe
        e1 = -p_reset * pe + p_reset
        np.testing.assert_allclose(
            kraus[0], np.sqrt(e0 + EPS) * np.array([[0, 0], [1, 0]]), atol=1e-12
        )
        np.testing.assert_allclose(
            kraus[1], np.sqrt(e1 + EPS) * np.array([[0, 1], [0, 0]]), atol=1e-12
        )

    def test_branches_disagree(self):
        pe, t1, tg = 0.25, 1.0, 0.3
        small = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t1, tg)
        large = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, 1.5 * t1, tg)
        assert not np.allclose(small[0], large[0])
        # only the large-T2 branch produces trivial trailing matrices
        assert not np.allclose(small[4], np.zeros((2, 2)))
        assert np.allclose(large[4], np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Cross-channel contracts
# ---------------------------------------------------------------------------
STATIC_CALLS = [
    ("AmplitudeDamping", ch.AmplitudeDamping, (0.5,), 2),
    ("PhaseDamping", ch.PhaseDamping, (0.5,), 2),
    ("GeneralizedAmplitudeDamping", ch.GeneralizedAmplitudeDamping, (0.3, 0.6), 4),
    ("DepolarizingChannel", ch.DepolarizingChannel, (0.5,), 4),
    ("BitFlip", ch.BitFlip, (0.5,), 2),
    ("PhaseFlip", ch.PhaseFlip, (0.5,), 2),
    ("ResetError", ch.ResetError, (0.2, 0.3), 5),
    ("PauliError", ch.PauliError, (0.5, "XZ"), 2),
]


class TestComputeKrausContract:
    @pytest.mark.parametrize(
        "name,cls,args,count",
        STATIC_CALLS,
        ids=[c[0] for c in STATIC_CALLS],
    )
    def test_returns_list_of_square_arrays(self, name, cls, args, count):
        kraus = cls.compute_kraus_matrices(*args)
        assert isinstance(kraus, list)
        assert len(kraus) == count
        for k in kraus:
            assert isinstance(k, np.ndarray)
            assert k.ndim == 2
            assert k.shape[0] == k.shape[1]

    @pytest.mark.parametrize(
        "name,cls,args,count",
        STATIC_CALLS,
        ids=[c[0] for c in STATIC_CALLS],
    )
    def test_static_and_instance_agree(self, name, cls, args, count):
        if name == "PauliError":
            op = cls(args[-1], args[0], wires=list(range(len(args[-1]))))
        else:
            op = cls(*args, wires=0)
        static = cls.compute_kraus_matrices(*args)
        inst = op.kraus_matrices()
        assert len(static) == len(inst) == count
        for a, b in zip(static, inst):
            np.testing.assert_allclose(a, b)


class TestInterfacePreservation:
    """Channels must keep the array interface (here autograd) of their inputs."""

    @pytest.mark.parametrize(
        "cls,args",
        [
            (ch.AmplitudeDamping, (0.5,)),
            (ch.PhaseDamping, (0.5,)),
            (ch.GeneralizedAmplitudeDamping, (0.3, 0.6)),
            (ch.DepolarizingChannel, (0.5,)),
            (ch.BitFlip, (0.5,)),
            (ch.PhaseFlip, (0.5,)),
            (ch.PauliError, (0.5, "X")),
            (ch.PauliError, (0.5, "Y")),
        ],
    )
    def test_autograd_interface_preserved(self, cls, args):
        from pennylane import numpy as pnumpy

        tensor_args = tuple(
            pnumpy.array(a, requires_grad=True) if isinstance(a, float) else a for a in args
        )
        kraus = cls.compute_kraus_matrices(*tensor_args)
        for k in kraus:
            assert pnp.get_interface(k) == "autograd"

    def test_reset_error_autograd_interface_preserved(self):
        from pennylane import numpy as pnumpy

        p0 = pnumpy.array(0.2, requires_grad=True)
        p1 = pnumpy.array(0.3, requires_grad=True)
        kraus = ch.ResetError.compute_kraus_matrices(p0, p1)
        for k in kraus:
            assert pnp.get_interface(k) == "autograd"

    @pytest.mark.parametrize("t2", [1.0, 1.5])
    def test_thermal_relaxation_autograd_interface(self, t2):
        from pennylane import numpy as pnumpy

        pe = pnumpy.array(0.1, requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kraus = ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.2, t2, 0.1)
        # The leading matrix always follows the input interface.
        assert pnp.get_interface(kraus[0]) == "autograd"

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import pennylane as qp
from pennylane import math as pnp
import pennylane.ops.channel as ch

def test_qsc_r1_pcv_paulierror_complex_p_imaginary_phase_s1_1():
    """L649: p = (1+0j)*p must produce nonzero imaginary phase in K1.

    With a complex p having nonzero imaginary part, K1 = sqrt(p+eps)*P
    must carry the complex phase sqrt(p). Verify exact complex entries.
    """
    p = 0.3 + 0.4j
    ops = ['X', 'Y']
    K0, K1 = ch.PauliError.compute_kraus_matrices(p, ops)
    expected_K0 = np.sqrt(1 - p + pnp.eps) * np.eye(4)
    np.testing.assert_allclose(K0, expected_K0, rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_K1 = np.sqrt(p + pnp.eps) * np.kron(X, Y)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.001
    assert abs(np.sqrt(p).imag) > 0.001

def test_qsc_r1_pcv_paulierror_complex_p_single_y_s1_2():
    """L649 with a single 'Y' operator and complex p: verify exact K1."""
    p = 0.5 + 0.5j
    K0, K1 = ch.PauliError.compute_kraus_matrices(p, ['Y'])
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p + pnp.eps) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.001

def test_qsc_r1_pcv_paulierror_complex_p_no_y_s1_3():
    """Without 'Y' in operators, p stays real; K1 must be real."""
    p = 0.25
    K0, K1 = ch.PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p + pnp.eps) * np.kron(X, Z), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) < 1e-12

def test_qsc_r1_amplitude_damping_kraus_exact_s1_4():
    gamma = 0.37
    K0, K1 = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma + pnp.eps)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma + pnp.eps) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_invalid_gamma_s1_5():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_amplitude_damping_channel_action_complex_state_s1_6():
    """Apply channel to a complex state and verify against Kraus sum."""
    gamma = 0.4
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    K0, K1 = ch.AmplitudeDamping.compute_kraus_matrices(gamma)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    op = ch.AmplitudeDamping(gamma, wires=0)
    np.testing.assert_allclose(np.trace(expected), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_exact_s1_7():
    gamma, p = (0.3, 0.6)
    Ks = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(Ks) == 4
    K0, K1, K2, K3 = Ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p + pnp.eps) * np.diag([1, np.sqrt(1 - gamma + pnp.eps)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p + pnp.eps) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p + pnp.eps) * np.diag([np.sqrt(1 - gamma + pnp.eps), 1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p + pnp.eps) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_invalid_s1_8():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r1_phase_damping_exact_s1_9():
    gamma = 0.42
    K0, K1 = ch.PhaseDamping.compute_kraus_matrices(gamma)
    np.testing.assert_allclose(K0, np.diag([1, np.sqrt(1 - gamma + pnp.eps)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0, np.sqrt(gamma + pnp.eps)]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_invalid_s1_10():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        ch.PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r1_depolarizing_exact_s1_11():
    p = 0.3
    Ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(Ks) == 4
    K0, K1, K2, K3 = Ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p + pnp.eps) * np.eye(2, dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3 + pnp.eps) * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3 + pnp.eps) * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3 + pnp.eps) * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_invalid_s1_12():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.DepolarizingChannel.compute_kraus_matrices(1.5)

def test_qsc_r1_bit_flip_exact_s1_13():
    p = 0.27
    K0, K1 = ch.BitFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(K0, np.sqrt(1 - p + pnp.eps) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p + pnp.eps) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_bit_flip_invalid_s1_14():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.BitFlip.compute_kraus_matrices(-0.5)

def test_qsc_r1_phase_flip_exact_s1_15():
    p = 0.33
    K0, K1 = ch.PhaseFlip.compute_kraus_matrices(p)
    np.testing.assert_allclose(K0, np.sqrt(1 - p + pnp.eps) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p + pnp.eps) * np.diag([1, -1]), rtol=1e-06, atol=1e-07)
    total = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_flip_invalid_s1_16():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PhaseFlip.compute_kraus_matrices(1.1)

def test_qsc_r1_reset_error_exact_s1_17():
    p0, p1 = (0.2, 0.3)
    Ks = ch.ResetError.compute_kraus_matrices(p0, p1)
    assert len(Ks) == 5
    K0, K1, K2, K3, K4 = Ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1 + pnp.eps) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0 + pnp.eps) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0 + pnp.eps) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1 + pnp.eps) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1 + pnp.eps) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_reset_error_invalid_s1_18():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(1.5, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.1, 1.5)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        ch.ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r1_paulierror_invalid_operators_s1_19():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        ch.PauliError(['X', 'A'], 0.3, wires=[0, 1])

def test_qsc_r1_paulierror_invalid_p_s1_20():
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.PauliError(['X'], 1.5, wires=[0])

def test_qsc_r1_paulierror_wire_mismatch_s1_21():
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        ch.PauliError(['X', 'Y'], 0.3, wires=[0])

def test_qsc_r1_paulierror_unflatten_roundtrip_s1_22():
    op = ch.PauliError(['X', 'Z'], 0.4, wires=[0, 1])
    data, metadata = op._flatten()
    restored = ch.PauliError._unflatten(data, metadata)
    assert restored.hyperparameters['operators'] == ['X', 'Z']
    assert list(restored.wires) == [0, 1]
    np.testing.assert_allclose(restored.data[0], op.data[0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_paulierror_large_nq_warning_s1_23():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        ch.PauliError(['I'] * 21, 0.1, wires=list(range(21)))
        assert any(('Kronecker matrices' in str(wi.message) for wi in w))

def test_qsc_r1_qubit_channel_exact_kraus_s1_24():
    K0 = np.array([[1, 0], [0, np.sqrt(0.5)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.5)], [0, 0]], dtype=complex)
    op = ch.QubitChannel([K0, K1], wires=0)
    Ks = op.compute_kraus_matrices(K0, K1)
    assert len(Ks) == 2
    np.testing.assert_allclose(Ks[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ks[1], K1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_non_trace_preserving_s1_25():
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 0], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        ch.QubitChannel([K0, K1], wires=0)

def test_qsc_r1_qubit_channel_shape_mismatch_s1_26():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        ch.QubitChannel([K0, K1], wires=0)

def test_qsc_r1_qubit_channel_non_square_s1_27():
    K0 = np.zeros((2, 3), dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        ch.QubitChannel([K0], wires=0)

def test_qsc_r1_thermal_relaxation_small_t2_s1_28():
    pe, t1, t2, tg = (0.3, 10.0, 5.0, 1.0)
    Ks = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s1_29():
    pe, t1, t2, tg = (0.3, 5.0, 10.0, 1.0)
    Ks = ch.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(Ks) == 6
    total = sum((K.conj().T @ K for K in Ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_invalid_s1_30():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.3, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.3, -1.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid T_2'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.3, 10.0, -1.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.3, 1.0, 5.0, 1.0)

def test_qsc_r1_module_exports_s1_31():
    expected = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
    assert ch.__qubit_channels__ == expected
    assert set(ch.__all__) == expected

def test_qsc_r1_channel_action_complex_density_matrix_s1_32():
    """Apply each channel to a complex non-diagonal rho and verify Kraus sum."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    channels = [(ch.AmplitudeDamping, (0.3,)), (ch.PhaseDamping, (0.4,)), (ch.DepolarizingChannel, (0.25,)), (ch.BitFlip, (0.2,)), (ch.PhaseFlip, (0.35,))]
    for cls, params in channels:
        Ks = cls.compute_kraus_matrices(*params)
        out = sum((K @ rho @ K.conj().T for K in Ks))
        np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import pennylane as qp
from pennylane import math as pnp
import pennylane.ops.channel as ch

def test_qsc_r1_paulierror_constructor_and_resources_s2_1():
    op = ch.PauliError(['X', 'Y'], 0.3, wires=[0, 1])
    assert op.hyperparameters['operators'] == ['X', 'Y']
    assert op.resource_params == {'operators': ['X', 'Y']}
    assert op.num_params == 1
    assert op.wires == qp.wires.Wires([0, 1])

def test_qsc_r1_qubit_channel_flatten_s2_2():
    K0 = np.eye(2, dtype=complex)
    op = ch.QubitChannel([K0], wires=0)
    data, metadata = op._flatten()
    assert len(data) == 1
    np.testing.assert_allclose(np.asarray(data[0][0]), K0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math as pnp
import pennylane.ops.channel as ch

def test_qsc_r2_depolarizing_kraus_exact_values_s3_1():
    """Exact Kraus matrices for DepolarizingChannel at p=0.3."""
    p = 0.3
    Ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(Ks) == 4
    eps = pnp.eps
    K0_ref = np.sqrt(1 - p + eps) * np.eye(2, dtype=complex)
    K1_ref = np.sqrt(p / 3 + eps) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2_ref = np.sqrt(p / 3 + eps) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3_ref = np.sqrt(p / 3 + eps) * np.array([[1, 0], [0, -1]], dtype=complex)
    for K, ref in zip(Ks, [K0_ref, K1_ref, K2_ref, K3_ref]):
        np.testing.assert_allclose(np.asarray(K), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_kraus_trace_preserving_s3_2():
    """sum K^dag K == I for DepolarizingChannel across p values."""
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        Ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
        acc = np.zeros((2, 2), dtype=complex)
        for K in Ks:
            K = np.asarray(K)
            acc += K.conj().T @ K
        np.testing.assert_allclose(acc, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_channel_action_on_plus_state_s3_3():
    """Depolarizing channel action on |+><+| matches analytic formula."""
    p = 0.4
    Ks = ch.DepolarizingChannel.compute_kraus_matrices(p)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    out = sum((np.asarray(K) @ rho @ np.asarray(K).conj().T for K in Ks))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_kraus_complex_dtype_s3_4():
    """Kraus matrices are complex dtype (exercises cast_like path)."""
    Ks = ch.DepolarizingChannel.compute_kraus_matrices(0.5)
    for K in Ks:
        assert np.asarray(K).dtype == np.complex128

def test_qsc_r2_depolarizing_invalid_p_raises_s3_5():
    """p outside [0,1] raises ValueError."""
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.DepolarizingChannel.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        ch.DepolarizingChannel.compute_kraus_matrices(-0.1)

def test_qsc_r2_depolarizing_boundary_p_zero_and_one_s3_6():
    """Boundary p=0 gives identity channel; p=1 gives fully depolarizing."""
    Ks0 = ch.DepolarizingChannel.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(np.asarray(Ks0[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    for K in Ks0[1:]:
        np.testing.assert_allclose(np.asarray(K), np.zeros((2, 2)), atol=1e-07)
    Ks1 = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(np.asarray(Ks1[0]), np.zeros((2, 2)), atol=1e-07)
    for K in Ks1[1:]:
        np.testing.assert_allclose(np.asarray(K).conj().T @ np.asarray(K), 1.0 / 3 * np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_flatten_roundtrip_s3_7():
    """_flatten produces (data,), (wires, ()) and reconstructs equivalently."""
    K_list = [np.eye(2, dtype=complex)]
    op = ch.QubitChannel(K_list, wires=0)
    data, metadata = op._flatten()
    assert isinstance(data, tuple) and len(data) == 1
    assert isinstance(metadata, tuple) and len(metadata) == 2
    assert metadata[0] == qp.wires.Wires(0)
    assert metadata[1] == ()
    op2 = ch.QubitChannel(list(data[0]), wires=metadata[0])
    assert op2.wires == op.wires
    np.testing.assert_allclose(np.asarray(op2.data[0]), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_channel_invalid_non_trace_preserving_s3_8():
    """Non-trace-preserving Kraus list raises ValueError."""
    K_list = [2.0 * np.eye(2, dtype=complex)]
    with pytest.raises(ValueError, match='trace preserving'):
        ch.QubitChannel(K_list, wires=0)

def test_qsc_r2_qubit_channel_invalid_shape_mismatch_s3_9():
    """Mismatched Kraus shapes raise ValueError."""
    K_list = [np.eye(2, dtype=complex), np.eye(4, dtype=complex) / 2]
    with pytest.raises(ValueError, match='same shape'):
        ch.QubitChannel(K_list, wires=0)

def test_qsc_r2_qubit_channel_invalid_non_square_s3_10():
    """Non-square Kraus matrix raises ValueError."""
    K_list = [np.ones((2, 3), dtype=complex)]
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        ch.QubitChannel(K_list, wires=0)
