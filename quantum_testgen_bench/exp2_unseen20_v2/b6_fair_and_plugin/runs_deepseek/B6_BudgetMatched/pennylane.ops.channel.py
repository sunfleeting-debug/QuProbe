"""Deterministic pytest suite for the installed ``pennylane.ops.channel`` module.

All symbols are imported from the real installed package (never from
``target_source_readonly``).
"""

import re
import warnings

import numpy as np
import pytest

import pennylane as qml
from pennylane.ops import channel as ch
from pennylane.wires import Wires

EPS = qml.math.eps
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])

ALL_CHANNELS = [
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
]


# ---------------------------------------------------------------------------
# module level
# ---------------------------------------------------------------------------
def test_qubit_channels_set_contents():
    assert isinstance(ch.__qubit_channels__, set)
    assert ch.__qubit_channels__ == set(ALL_CHANNELS)


def test_dunder_all_matches_qubit_channels():
    assert isinstance(ch.__all__, list)
    assert set(ch.__all__) == ch.__qubit_channels__
    assert len(ch.__all__) == len(ch.__qubit_channels__)


@pytest.mark.parametrize("name", ALL_CHANNELS)
def test_classes_importable_from_installed_package(name):
    cls = getattr(ch, name)
    assert isinstance(cls, type)
    # channel classes must be real PennyLane channels
    assert issubclass(cls, qml.operation.Channel)


def test_module_not_from_readonly_target():
    assert "target_source_readonly" not in ch.__name__
    assert ch.__name__ == "pennylane.ops.channel"


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "cls, num_params, grad",
    [
        (ch.AmplitudeDamping, 1, "F"),
        (ch.GeneralizedAmplitudeDamping, 2, "F"),
        (ch.PhaseDamping, 1, "F"),
        (ch.DepolarizingChannel, 1, "A"),
        (ch.BitFlip, 1, "A"),
        (ch.PhaseFlip, 1, "A"),
        (ch.ResetError, 2, "F"),
        (ch.ThermalRelaxationError, 4, "F"),
        (ch.PauliError, 1, None),
    ],
)
def test_num_params_and_grad_method(cls, num_params, grad):
    assert cls.num_params == num_params
    if grad is not None:
        assert cls.grad_method == grad


@pytest.mark.parametrize(
    "cls",
    [
        ch.AmplitudeDamping,
        ch.GeneralizedAmplitudeDamping,
        ch.PhaseDamping,
        ch.DepolarizingChannel,
        ch.BitFlip,
        ch.PhaseFlip,
        ch.ResetError,
        ch.ThermalRelaxationError,
    ],
)
def test_single_wire_channels(cls):
    assert cls.num_wires == 1


@pytest.mark.parametrize("cls", [ch.DepolarizingChannel, ch.BitFlip, ch.PhaseFlip])
def test_pauli_grad_recipe(cls):
    assert cls.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)


def test_qubit_channel_grad_method_none():
    assert ch.QubitChannel.grad_method is None


# ---------------------------------------------------------------------------
# helper
# ---------------------------------------------------------------------------
def assert_complete(kraus, atol=1e-6):
    """sum_a K_a^dagger K_a == I."""
    n = kraus[0].shape[0]
    total = np.zeros((n, n), dtype=complex)
    for k in kraus:
        k = np.asarray(k, dtype=complex)
        total += k.conj().T @ k
    assert np.allclose(total, np.eye(n), atol=atol)


# ---------------------------------------------------------------------------
# AmplitudeDamping
# ---------------------------------------------------------------------------
def test_amplitude_damping_values():
    k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.5)
    np.testing.assert_allclose(k0, np.diag([1.0, np.sqrt(0.5)]), atol=1e-6)
    np.testing.assert_allclose(k1, np.array([[0.0, np.sqrt(0.5)], [0.0, 0.0]]), atol=1e-6)
    assert_complete([k0, k1])


@pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 1.0])
def test_amplitude_damping_complete(gamma):
    assert_complete(ch.AmplitudeDamping.compute_kraus_matrices(gamma))


def test_amplitude_damping_gamma_zero_is_identity():
    k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(k0, I2, atol=1e-6)
    np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)


def test_amplitude_damping_gamma_one():
    k0, k1 = ch.AmplitudeDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(k0, np.diag([1.0, 0.0]), atol=1e-6)
    np.testing.assert_allclose(k1, np.array([[0.0, 1.0], [0.0, 0.0]]), atol=1e-6)


@pytest.mark.parametrize("gamma", [-0.1, 1.1, -1.0, 2.0])
def test_amplitude_damping_invalid_gamma(gamma):
    with pytest.raises(ValueError, match=re.escape("gamma must be in the interval [0,1].")):
        ch.AmplitudeDamping.compute_kraus_matrices(gamma)


def test_amplitude_damping_instance():
    op = ch.AmplitudeDamping(0.3, wires=0)
    assert op.wires == Wires([0])
    assert op.parameters == [0.3]
    for a, b in zip(op.kraus_matrices(), ch.AmplitudeDamping.compute_kraus_matrices(0.3)):
        np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------
def test_generalized_amplitude_damping_docstring_values():
    k = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.3, 0.6)
    assert len(k) == 4
    np.testing.assert_allclose(k[0], np.diag([0.63245553, 0.52915026]), atol=1e-6)
    np.testing.assert_allclose(k[1], np.array([[0, 0.34641016], [0, 0]]), atol=1e-6)
    np.testing.assert_allclose(k[2], np.diag([0.64807407, 0.77459667]), atol=1e-6)
    np.testing.assert_allclose(k[3], np.array([[0, 0], [0.42426407, 0]]), atol=1e-6)


@pytest.mark.parametrize("gamma", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("p", [0.0, 0.6, 1.0])
def test_generalized_amplitude_damping_complete(gamma, p):
    assert_complete(ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p), atol=1e-5)


def test_generalized_amplitude_damping_reduces_to_amplitude_damping_structure():
    # with p = 0 the generalized channel's first two Kraus operators equal the
    # amplitude damping ones.
    g = 0.4
    gk = ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(g, 0.0)
    ak = ch.AmplitudeDamping.compute_kraus_matrices(g)
    np.testing.assert_allclose(gk[0], ak[0], atol=1e-6)
    np.testing.assert_allclose(gk[1], ak[1], atol=1e-6)
    np.testing.assert_allclose(gk[2], np.zeros((2, 2)), atol=1e-6)
    np.testing.assert_allclose(gk[3], np.zeros((2, 2)), atol=1e-6)


@pytest.mark.parametrize("gamma", [-0.5, 1.5])
def test_generalized_amplitude_damping_invalid_gamma(gamma):
    with pytest.raises(ValueError, match=re.escape("gamma must be in the interval [0,1].")):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.5)


@pytest.mark.parametrize("p", [-0.5, 1.5])
def test_generalized_amplitude_damping_invalid_p(p):
    with pytest.raises(ValueError, match=re.escape("p must be in the interval [0,1].")):
        ch.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, p)


def test_generalized_amplitude_damping_instance():
    op = ch.GeneralizedAmplitudeDamping(0.2, 0.7, wires=1)
    assert op.wires == Wires([1])
    assert op.parameters == [0.2, 0.7]
    assert len(op.kraus_matrices()) == 4


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------
def test_phase_damping_values():
    k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.5)
    np.testing.assert_allclose(k0, np.diag([1.0, np.sqrt(0.5)]), atol=1e-6)
    np.testing.assert_allclose(k1, np.diag([0.0, np.sqrt(0.5)]), atol=1e-6)
    assert_complete([k0, k1])


@pytest.mark.parametrize("gamma", [0.0, 0.4, 1.0])
def test_phase_damping_complete(gamma):
    assert_complete(ch.PhaseDamping.compute_kraus_matrices(gamma))


def test_phase_damping_extremes():
    k0, k1 = ch.PhaseDamping.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(k0, I2, atol=1e-6)
    np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)

    k0, k1 = ch.PhaseDamping.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(k0, np.diag([1.0, 0.0]), atol=1e-6)
    np.testing.assert_allclose(k1, np.diag([0.0, 1.0]), atol=1e-6)


@pytest.mark.parametrize("gamma", [-1.0, 1.01])
def test_phase_damping_invalid(gamma):
    with pytest.raises(ValueError, match=re.escape("gamma must be in the interval [0,1].")):
        ch.PhaseDamping.compute_kraus_matrices(gamma)


def test_phase_damping_instance():
    op = ch.PhaseDamping(0.25, wires="a")
    assert op.wires == Wires(["a"])
    assert len(op.kraus_matrices()) == 2


# ---------------------------------------------------------------------------
# DepolarizingChannel
# ---------------------------------------------------------------------------
def test_depolarizing_values():
    k = ch.DepolarizingChannel.compute_kraus_matrices(0.5)
    assert len(k) == 4
    s = np.sqrt(0.5)
    sp = np.sqrt(0.5 / 3)
    np.testing.assert_allclose(k[0], s * I2, atol=1e-6)
    np.testing.assert_allclose(k[1], sp * X, atol=1e-6)
    np.testing.assert_allclose(k[2], sp * np.array([[0, -1j], [1j, 0]]), atol=1e-6)
    np.testing.assert_allclose(k[3], sp * Z, atol=1e-6)
    assert_complete(k)


@pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.75, 1.0])
def test_depolarizing_complete(p):
    assert_complete(ch.DepolarizingChannel.compute_kraus_matrices(p))


def test_depolarizing_p_zero_identity():
    k = ch.DepolarizingChannel.compute_kraus_matrices(0.0)
    np.testing.assert_allclose(k[0], I2, atol=1e-6)
    for mat in k[1:]:
        np.testing.assert_allclose(mat, np.zeros((2, 2)), atol=1e-6)


def test_depolarizing_fully_depolarizing_uniform_pauli_weights():
    # p = 3/4 => each non-identity Pauli carries probability 1/4
    k = ch.DepolarizingChannel.compute_kraus_matrices(0.75)
    # probability weight of each Kraus operator = trace(K^dag K) / 2
    weights = [np.real(np.trace(m.conj().T @ m)) / 2 for m in k]
    np.testing.assert_allclose(weights[0], 1 / 4, atol=1e-6)
    np.testing.assert_allclose(weights[1:], [1 / 4, 1 / 4, 1 / 4], atol=1e-6)


@pytest.mark.parametrize("p", [-0.2, 1.2])
def test_depolarizing_invalid(p):
    with pytest.raises(ValueError, match=re.escape("p must be in the interval [0,1]")):
        ch.DepolarizingChannel.compute_kraus_matrices(p)


def test_depolarizing_instance():
    op = ch.DepolarizingChannel(0.4, wires=2)
    assert op.parameters == [0.4]
    assert len(op.kraus_matrices()) == 4


# ---------------------------------------------------------------------------
# BitFlip
# ---------------------------------------------------------------------------
def test_bit_flip_values():
    k0, k1 = ch.BitFlip.compute_kraus_matrices(0.5)
    np.testing.assert_allclose(k0, np.sqrt(0.5) * I2, atol=1e-6)
    np.testing.assert_allclose(k1, np.sqrt(0.5) * X, atol=1e-6)
    assert_complete([k0, k1])


@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_bit_flip_complete(p):
    assert_complete(ch.BitFlip.compute_kraus_matrices(p))


@pytest.mark.parametrize("p", [-0.5, 1.5])
def test_bit_flip_invalid(p):
    with pytest.raises(ValueError, match=re.escape("p must be in the interval [0,1]")):
        ch.BitFlip.compute_kraus_matrices(p)


def test_bit_flip_instance():
    op = ch.BitFlip(0.9, wires=0)
    assert op.parameters == [0.9]
    for a, b in zip(op.kraus_matrices(), ch.BitFlip.compute_kraus_matrices(0.9)):
        np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------------------
# PhaseFlip
# ---------------------------------------------------------------------------
def test_phase_flip_values():
    k0, k1 = ch.PhaseFlip.compute_kraus_matrices(0.5)
    np.testing.assert_allclose(k0, np.sqrt(0.5) * I2, atol=1e-6)
    np.testing.assert_allclose(k1, np.sqrt(0.5) * Z, atol=1e-6)
    assert_complete([k0, k1])


@pytest.mark.parametrize("p", [0.0, 0.6, 1.0])
def test_phase_flip_complete(p):
    assert_complete(ch.PhaseFlip.compute_kraus_matrices(p))


@pytest.mark.parametrize("p", [-1.0, 1.0001])
def test_phase_flip_invalid(p):
    with pytest.raises(ValueError, match=re.escape("p must be in the interval [0,1]")):
        ch.PhaseFlip.compute_kraus_matrices(p)


def test_phase_flip_instance():
    op = ch.PhaseFlip(0.1, wires=3)
    assert len(op.kraus_matrices()) == 2


# ---------------------------------------------------------------------------
# ResetError
# ---------------------------------------------------------------------------
def test_reset_error_docstring_values():
    k = ch.ResetError.compute_kraus_matrices(0.2, 0.3)
    assert len(k) == 5
    np.testing.assert_allclose(k[0], np.sqrt(0.5) * I2, atol=1e-6)
    np.testing.assert_allclose(k[1], np.sqrt(0.2) * np.array([[1, 0], [0, 0]]), atol=1e-6)
    np.testing.assert_allclose(k[2], np.sqrt(0.2) * np.array([[0, 1], [0, 0]]), atol=1e-6)
    np.testing.assert_allclose(k[3], np.sqrt(0.3) * np.array([[0, 0], [1, 0]]), atol=1e-6)
    np.testing.assert_allclose(k[4], np.sqrt(0.3) * np.array([[0, 0], [0, 1]]), atol=1e-6)
    assert_complete(k)


@pytest.mark.parametrize("p0, p1", [(0.0, 0.0), (0.1, 0.2), (0.5, 0.5), (1.0, 0.0)])
def test_reset_error_complete(p0, p1):
    assert_complete(ch.ResetError.compute_kraus_matrices(p0, p1), atol=1e-6)


@pytest.mark.parametrize("p0", [-0.1, 1.1])
def test_reset_error_invalid_p0(p0):
    with pytest.raises(ValueError, match=re.escape("p_0 must be in the interval [0,1]")):
        ch.ResetError.compute_kraus_matrices(p0, 0.0)


@pytest.mark.parametrize("p1", [-0.1, 1.1])
def test_reset_error_invalid_p1(p1):
    with pytest.raises(ValueError, match=re.escape("p_1 must be in the interval [0,1]")):
        ch.ResetError.compute_kraus_matrices(0.0, p1)


@pytest.mark.parametrize("p0, p1", [(0.6, 0.5), (1.0, 1.0)])
def test_reset_error_invalid_sum(p0, p1):
    with pytest.raises(ValueError, match=re.escape("p_0 + p_1 must be in the interval [0,1]")):
        ch.ResetError.compute_kraus_matrices(p0, p1)


def test_reset_error_instance():
    op = ch.ResetError(0.1, 0.2, wires=0)
    assert op.parameters == [0.1, 0.2]
    assert len(op.kraus_matrices()) == 5


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------
def test_pauli_error_single_x_values():
    k0, k1 = ch.PauliError.compute_kraus_matrices(0.5, "X")
    np.testing.assert_allclose(k0, np.sqrt(0.5) * I2, atol=1e-6)
    np.testing.assert_allclose(k1, np.sqrt(0.5) * X, atol=1e-6)
    assert_complete([k0, k1])


def test_pauli_error_single_z_values():
    k0, k1 = ch.PauliError.compute_kraus_matrices(0.5, "Z")
    np.testing.assert_allclose(k1, np.sqrt(0.5) * Z, atol=1e-6)


def test_pauli_error_identity_operator():
    k0, k1 = ch.PauliError.compute_kraus_matrices(0.25, "I")
    np.testing.assert_allclose(k0, np.sqrt(0.75) * I2, atol=1e-6)
    np.testing.assert_allclose(k1, np.sqrt(0.25) * I2, atol=1e-6)


def test_pauli_error_y_is_complex():
    k0, k1 = ch.PauliError.compute_kraus_matrices(0.5, "Y")
    np.testing.assert_allclose(k1, np.sqrt(0.5) * Y, atol=1e-6)
    assert np.iscomplexobj(k1)


def test_pauli_error_two_qubit_order():
    # operators "XY" -> X (x) Y
    k0, k1 = ch.PauliError.compute_kraus_matrices(1.0, "XY")
    np.testing.assert_allclose(k1, np.kron(X, Y), atol=1e-6)
    np.testing.assert_allclose(k0, np.zeros((4, 4)), atol=1e-6)


def test_pauli_error_three_qubit_kron():
    k0, k1 = ch.PauliError.compute_kraus_matrices(0.5, "XZI")
    np.testing.assert_allclose(k1, np.sqrt(0.5) * np.kron(np.kron(X, Z), I2), atol=1e-6)


@pytest.mark.parametrize("ops", ["X", "Y", "Z", "I", "XY", "XYZ", "II", "ZI"])
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_pauli_error_complete(ops, p):
    k = ch.PauliError.compute_kraus_matrices(p, ops)
    assert_complete(k, atol=1e-5)


def test_pauli_error_invalid_operators():
    with pytest.raises(
        ValueError,
        match=re.escape("The specified operators need to be either of 'I', 'X', 'Y' or 'Z'."),
    ):
        ch.PauliError("A", 0.5, wires=0)


def test_pauli_error_invalid_operators_partial():
    with pytest.raises(ValueError):
        ch.PauliError("XA", 0.5, wires=[0, 1])


def test_pauli_error_invalid_probability():
    with pytest.raises(ValueError, match=re.escape("p must be in the interval [0,1]")):
        ch.PauliError("X", 1.5, wires=0)


def test_pauli_error_wire_count_mismatch():
    with pytest.raises(
        ValueError, match=re.escape("The number of operators must match the number of wires")
    ):
        ch.PauliError("XY", 0.5, wires=0)


def test_pauli_error_instance_hyperparameters_and_params():
    op = ch.PauliError("X", 0.3, wires=0)
    assert op.parameters == [0.3]
    assert op.hyperparameters["operators"] == "X"
    assert op.resource_keys == {"operators"}
    assert op.resource_params == {"operators": "X"}


def test_pauli_error_multi_wire_resource_params():
    op = ch.PauliError("XYZ", 0.7, wires=[0, 1, 2])
    assert op.resource_params == {"operators": "XYZ"}
    assert op.wires == Wires([0, 1, 2])


def test_pauli_error_unflatten_roundtrip():
    op = ch.PauliError("X", 0.4, wires=0)
    data, metadata = op._flatten()
    rebuilt = ch.PauliError._unflatten(data, metadata)
    assert isinstance(rebuilt, ch.PauliError)
    assert rebuilt.parameters == op.parameters
    assert rebuilt.hyperparameters["operators"] == "X"
    assert rebuilt.wires == op.wires


def test_pauli_error_unflatten_explicit():
    rebuilt = ch.PauliError._unflatten((0.25,), (Wires([1]), (("operators", "Z"),)))
    assert isinstance(rebuilt, ch.PauliError)
    assert rebuilt.parameters == [0.25]
    assert rebuilt.hyperparameters["operators"] == "Z"
    assert rebuilt.wires == Wires([1])


def test_pauli_error_large_wire_warning():
    with pytest.warns(UserWarning, match="Kronecker matrices will have dimensions"):
        ch.PauliError("X" * 21, 0.5, wires=list(range(21)))


def test_pauli_error_no_warning_small():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ch.PauliError("XY", 0.5, wires=[0, 1])


def test_pauli_error_instance_kraus_matches_static():
    op = ch.PauliError("XZ", 0.6, wires=[0, 1])
    for a, b in zip(op.kraus_matrices(), ch.PauliError.compute_kraus_matrices(0.6, "XZ")):
        np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------
@pytest.fixture
def valid_kraus():
    return ch.PhaseFlip(0.4, wires=0).kraus_matrices()


def test_qubit_channel_compute_returns_list():
    mats = [I2, X]
    out = ch.QubitChannel.compute_kraus_matrices(*mats)
    assert isinstance(out, list)
    assert len(out) == len(mats)
    for a, b in zip(out, mats):
        np.testing.assert_allclose(a, b)


def test_qubit_channel_accepts_valid_kraus(valid_kraus):
    op = ch.QubitChannel(valid_kraus, wires=0)
    assert op.wires == Wires([0])
    out = op.kraus_matrices()
    assert len(out) == len(valid_kraus)
    for a, b in zip(out, valid_kraus):
        np.testing.assert_allclose(a, b)


def test_qubit_channel_data_holds_kraus(valid_kraus):
    op = ch.QubitChannel(valid_kraus, wires=0)
    assert len(op.data) == len(valid_kraus)


def test_qubit_channel_non_square_raises():
    bad = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Only channels with the same input and output Hilbert space dimensions can be applied."
        ),
    ):
        ch.QubitChannel([bad], wires=0)


def test_qubit_channel_different_shapes_raises():
    with pytest.raises(ValueError, match=re.escape("All Kraus matrices must have the same shape.")):
        ch.QubitChannel([I2, np.eye(4)], wires=[0, 1])


def test_qubit_channel_bad_ndim_raises():
    bad = np.zeros((2, 2, 2))
    with pytest.raises(
        ValueError,
        match=re.escape("Dimension of all Kraus matrices must be (2**num_wires, 2**num_wires)."),
    ):
        ch.QubitChannel([bad], wires=0)


def test_qubit_channel_non_trace_preserving_raises():
    bad = np.array([[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(
        ValueError, match=re.escape("Only trace preserving channels can be applied.")
    ):
        ch.QubitChannel([bad], wires=0)


def test_qubit_channel_trace_preserving_with_two_operators():
    k0 = np.diag([1.0, np.sqrt(0.5)])
    k1 = np.diag([0.0, np.sqrt(0.5)])
    op = ch.QubitChannel([k0, k1], wires=0)
    assert len(op.kraus_matrices()) == 2


def test_qubit_channel_flatten():
    mats = [I2, np.zeros((2, 2))]
    op = ch.QubitChannel(mats, wires=2)
    data, metadata = op._flatten()
    assert metadata == (op.wires, ())
    assert len(data[0]) == 2


def test_qubit_channel_compute_kraus_matrices_roundtrip(valid_kraus):
    out = ch.QubitChannel.compute_kraus_matrices(*valid_kraus)
    assert len(out) == len(valid_kraus)
    for a, b in zip(out, valid_kraus):
        np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------------------
# ThermalRelaxationError
# ---------------------------------------------------------------------------
def test_thermal_relaxation_small_t2():
    k = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.0, 0.1)
    assert len(k) == 6
    assert_complete(k, atol=1e-5)


def test_thermal_relaxation_large_t2():
    k = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.5, 0.1)
    assert len(k) == 6
    np.testing.assert_allclose(k[4], np.zeros((2, 2)), atol=1e-6)
    np.testing.assert_allclose(k[5], np.zeros((2, 2)), atol=1e-6)
    assert_complete(k, atol=1e-5)


def test_thermal_relaxation_t2_equal_t1_uses_small_branch():
    k = ch.ThermalRelaxationError.compute_kraus_matrices(0.2, 1.0, 1.0, 0.2)
    assert len(k) == 6
    assert_complete(k, atol=1e-5)


def test_thermal_relaxation_docstring_large_t2_values():
    k = ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, 0.1)
    assert len(k) == 6
    # all Kraus operators are finite and completeness holds
    for mat in k:
        assert np.all(np.isfinite(mat))
    assert_complete(k, atol=1e-5)


@pytest.mark.parametrize("pe", [-0.1, 1.1])
def test_thermal_relaxation_invalid_pe(pe):
    with pytest.raises(ValueError, match=re.escape("pe must be between 0 and 1.")):
        ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 1.0, 0.1)


def test_thermal_relaxation_invalid_tg():
    with pytest.raises(ValueError, match=re.escape("Invalid gate_time tg (-0.1 < 0)")):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, -0.1)


@pytest.mark.parametrize("t1", [0.0, -1.0])
def test_thermal_relaxation_invalid_t1(t1):
    with pytest.raises(
        ValueError, match=re.escape("Invalid T_1 relaxation time parameter: T_1 <= 0.")
    ):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, t1, 1.0, 0.1)


@pytest.mark.parametrize("t2", [0.0, -1.0])
def test_thermal_relaxation_invalid_t2(t2):
    with pytest.raises(
        ValueError, match=re.escape("Invalid T_2 relaxation time parameter: T_2 <= 0.")
    ):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, t2, 0.1)


def test_thermal_relaxation_t2_greater_than_2t1():
    with pytest.raises(
        ValueError,
        match=re.escape("Invalid T_2 relaxation time parameter: T_2 greater than 2 * T_1."),
    ):
        ch.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)


def test_thermal_relaxation_instance():
    op = ch.ThermalRelaxationError(0.1, 1.0, 1.0, 0.1, wires=0)
    assert op.parameters == [0.1, 1.0, 1.0, 0.1]
    assert len(op.kraus_matrices()) == 6


# ---------------------------------------------------------------------------
# Additional edge-case / invariant refinement
# ---------------------------------------------------------------------------
def test_qubit_channel_single_identity_kraus():
    op = ch.QubitChannel([I2], wires=0)
    (k0,) = op.kraus_matrices()
    np.testing.assert_allclose(k0, I2)


def test_reset_error_sum_one_boundary():
    k = ch.ResetError.compute_kraus_matrices(0.5, 0.5)
    # identity Kraus operator vanishes when p_0 + p_1 == 1
    np.testing.assert_allclose(k[0], np.zeros((2, 2)), atol=1e-6)
    assert_complete(k)


def test_depolarizing_p_one_identity_kraus_vanishes():
    k = ch.DepolarizingChannel.compute_kraus_matrices(1.0)
    np.testing.assert_allclose(k[0], np.zeros((2, 2)), atol=1e-6)
    for mat in k[1:]:
        np.testing.assert_allclose(mat.conj().T @ mat, (1 / 3) * I2, atol=1e-6)


def test_bit_flip_and_phase_flip_p_zero_identity_kraus():
    for cls in (ch.BitFlip, ch.PhaseFlip):
        k0, k1 = cls.compute_kraus_matrices(0.0)
        np.testing.assert_allclose(k0, I2, atol=1e-6)
        np.testing.assert_allclose(k1, np.zeros((2, 2)), atol=1e-6)


def test_pauli_error_all_four_operators_kron_order():
    k0, k1 = ch.PauliError.compute_kraus_matrices(0.5, "IXYZ")
    expected = np.kron(np.kron(np.kron(I2, X), Y), Z)
    np.testing.assert_allclose(k1, np.sqrt(0.5) * expected, atol=1e-6)
    assert_complete([k0, k1], atol=1e-5)


@pytest.mark.parametrize(
    "factory, expected_len",
    [
        (lambda: ch.AmplitudeDamping(0.1, wires=0), 2),
        (lambda: ch.GeneralizedAmplitudeDamping(0.1, 0.2, wires=0), 4),
        (lambda: ch.PhaseDamping(0.1, wires=0), 2),
        (lambda: ch.DepolarizingChannel(0.1, wires=0), 4),
        (lambda: ch.BitFlip(0.1, wires=0), 2),
        (lambda: ch.PhaseFlip(0.1, wires=0), 2),
        (lambda: ch.ResetError(0.1, 0.2, wires=0), 5),
        (lambda: ch.PauliError("X", 0.1, wires=0), 2),
        (lambda: ch.QubitChannel([I2], wires=0), 1),
        (lambda: ch.ThermalRelaxationError(0.1, 1.0, 1.0, 0.1, wires=0), 6),
    ],
)
def test_kraus_matrix_counts_for_instances(factory, expected_len):
    op = factory()
    assert isinstance(op, qml.operation.Channel)
    assert len(op.kraus_matrices()) == expected_len


@pytest.mark.parametrize("pe", [0.0, 0.5, 1.0])
def test_thermal_relaxation_large_t2_complete(pe):
    k = ch.ThermalRelaxationError.compute_kraus_matrices(pe, 1.0, 1.9, 0.2)
    assert_complete(k, atol=1e-5)


def test_static_compute_kraus_callable_via_instance():
    op = ch.AmplitudeDamping(0.4, wires=0)
    k0, k1 = op.compute_kraus_matrices(0.4)
    np.testing.assert_allclose(k0, np.diag([1.0, np.sqrt(0.6)]), atol=1e-6)
    np.testing.assert_allclose(k1, np.array([[0.0, np.sqrt(0.4)], [0.0, 0.0]]), atol=1e-6)


def test_pauli_error_repr_contains_class_and_data():
    op = ch.PauliError("Z", 0.5, wires=0)
    text = repr(op)
    assert "PauliError" in text
    assert "0.5" in text
    # operators are stored as a hyperparameter, not part of the base repr
    assert op.hyperparameters["operators"] == "Z"
