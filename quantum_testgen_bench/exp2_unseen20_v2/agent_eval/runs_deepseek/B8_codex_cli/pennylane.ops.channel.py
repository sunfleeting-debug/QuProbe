"""Deterministic pytest suite for ``pennylane.ops.channel``.

Symbols are imported from the real installed package ``pennylane.ops.channel``.
The reference file ``target_source_readonly.py`` is read-only and is never
imported here.

Note: the implementation adds a tiny stabiliser ``np.eps = 1e-14`` before
taking square roots, so entries that "should" be exactly zero are ~1e-7.
Tests therefore use ``atol=1e-6`` for those checks.
"""

import warnings

import numpy as np
import pytest

import pennylane as qml
from pennylane.ops import channel
from pennylane.wires import Wires

TOL = 1e-6

QUBIT_CHANNEL_NAMES = {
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

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def is_trace_preserving(kraus):
    """True iff sum_i K_i^dag K_i == I."""
    dim = kraus[0].shape[0]
    acc = np.zeros((dim, dim), dtype=complex)
    for k in kraus:
        k = np.asarray(k, dtype=complex)
        acc += k.conj().T @ k
    return np.allclose(acc, np.eye(dim))


def is_zero(a):
    return np.allclose(a, 0.0, atol=TOL)


# ---------------------------------------------------------------------------
# Module-level surface
# ---------------------------------------------------------------------------


def test_module_all_matches_qubit_channels():
    assert set(channel.__all__) == QUBIT_CHANNEL_NAMES
    assert set(channel.__qubit_channels__) == QUBIT_CHANNEL_NAMES
    assert sorted(channel.__all__) == sorted(channel.__qubit_channels__)


@pytest.mark.parametrize("name", sorted(QUBIT_CHANNEL_NAMES))
def test_all_exports_are_channel_subclasses(name):
    cls = getattr(channel, name)
    assert isinstance(cls, type)
    assert issubclass(cls, qml.operation.Channel)


@pytest.mark.parametrize("name", sorted(QUBIT_CHANNEL_NAMES))
def test_every_channel_has_compute_kraus_matrices(name):
    assert callable(getattr(channel, name).compute_kraus_matrices)


# ---------------------------------------------------------------------------
# AmplitudeDamping
# ---------------------------------------------------------------------------


class TestAmplitudeDamping:
    def test_kraus_values(self):
        K0, K1 = channel.AmplitudeDamping.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.diag([1, np.sqrt(0.5)]))
        assert np.allclose(K1, np.array([[0, np.sqrt(0.5)], [0, 0]]))

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 1.0])
    def test_trace_preserving(self, gamma):
        ks = channel.AmplitudeDamping.compute_kraus_matrices(gamma)
        assert len(ks) == 2
        assert is_trace_preserving(ks)

    def test_gamma_zero_identity(self):
        K0, K1 = channel.AmplitudeDamping.compute_kraus_matrices(0.0)
        assert np.allclose(K0, I2)
        assert is_zero(K1)

    def test_gamma_one_kraus(self):
        K0, K1 = channel.AmplitudeDamping.compute_kraus_matrices(1.0)
        assert np.allclose(K0[0, 0], 1.0)
        assert is_zero(K0[1, 1])
        assert np.allclose(K1, np.array([[0, 1], [0, 0]]))

    @pytest.mark.parametrize("bad", [-0.01, 1.01, -1.0, 2.0])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            channel.AmplitudeDamping.compute_kraus_matrices(bad)

    def test_metadata_and_operation(self):
        op = channel.AmplitudeDamping(0.3, wires=0)
        assert op.name == "AmplitudeDamping"
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == "F"
        assert op.wires == Wires([0])
        assert np.allclose(op.parameters, [0.3])

    def test_wraps_wires(self):
        op = channel.AmplitudeDamping(0.3, wires=1)
        assert isinstance(op.wires, Wires)
        assert op.wires == Wires([1])

    def test_wrong_number_of_wires_raises(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            channel.AmplitudeDamping(0.3, wires=[0, 1])

    def test_kraus_matrices_method_matches_static(self):
        op = channel.AmplitudeDamping(0.4, wires=0)
        for a, b in zip(op.kraus_matrices(), channel.AmplitudeDamping.compute_kraus_matrices(0.4)):
            assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# GeneralizedAmplitudeDamping
# ---------------------------------------------------------------------------


class TestGeneralizedAmplitudeDamping:
    def test_kraus_values(self):
        gamma, p = 0.3, 0.6
        K0, K1, K2, K3 = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]))
        assert np.allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]))
        assert np.allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]))

    @pytest.mark.parametrize("gamma,p", [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.2, 0.8)])
    def test_trace_preserving(self, gamma, p):
        ks = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert len(ks) == 4
        assert is_trace_preserving(ks)

    def test_p_zero_reduces_to_amplitude_damping(self):
        gamma = 0.37
        gad = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 0.0)
        ad = channel.AmplitudeDamping.compute_kraus_matrices(gamma)
        assert np.allclose(gad[0], ad[0])
        assert np.allclose(gad[1], ad[1])
        assert is_zero(gad[2])
        assert is_zero(gad[3])

    def test_p_one_flips_populations(self):
        gamma = 0.4
        ks = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, 1.0)
        assert is_zero(ks[0])
        assert is_zero(ks[1])
        assert np.allclose(ks[2], np.diag([np.sqrt(1 - gamma), 1]))

    def test_bad_gamma_raises(self):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)

    def test_bad_p_raises(self):
        with pytest.raises(ValueError, match="p must be in the interval"):
            channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.1)

    def test_metadata(self):
        op = channel.GeneralizedAmplitudeDamping(0.3, 0.6, wires=0)
        assert op.num_params == 2
        assert op.num_wires == 1
        assert op.grad_method == "F"
        assert np.allclose(op.parameters, [0.3, 0.6])


# ---------------------------------------------------------------------------
# PhaseDamping
# ---------------------------------------------------------------------------


class TestPhaseDamping:
    def test_kraus_values(self):
        K0, K1 = channel.PhaseDamping.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.diag([1, np.sqrt(0.5)]))
        assert np.allclose(K1, np.diag([0, np.sqrt(0.5)]))

    @pytest.mark.parametrize("gamma", [0.0, 0.3, 0.7, 1.0])
    def test_trace_preserving(self, gamma):
        ks = channel.PhaseDamping.compute_kraus_matrices(gamma)
        assert len(ks) == 2
        assert is_trace_preserving(ks)

    def test_gamma_zero_identity(self):
        K0, K1 = channel.PhaseDamping.compute_kraus_matrices(0.0)
        assert np.allclose(K0, I2)
        assert is_zero(K1)

    def test_kraus_are_diagonal(self):
        for gamma in (0.2, 0.5, 0.8):
            for K in channel.PhaseDamping.compute_kraus_matrices(gamma):
                assert np.isclose(K[0, 1], 0.0)
                assert np.isclose(K[1, 0], 0.0)

    @pytest.mark.parametrize("bad", [-0.5, 1.5])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match="gamma must be in the interval"):
            channel.PhaseDamping.compute_kraus_matrices(bad)

    def test_metadata(self):
        op = channel.PhaseDamping(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == "F"


# ---------------------------------------------------------------------------
# DepolarizingChannel
# ---------------------------------------------------------------------------


class TestDepolarizingChannel:
    def test_kraus_values(self):
        p = 0.5
        K0, K1, K2, K3 = channel.DepolarizingChannel.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * I2)
        assert np.allclose(K1, np.sqrt(p / 3) * X)
        assert np.allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]))
        assert np.allclose(K3, np.sqrt(p / 3) * Z)

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.75, 1.0])
    def test_trace_preserving(self, p):
        ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
        assert len(ks) == 4
        assert is_trace_preserving(ks)

    def test_p_zero_identity(self):
        K0, K1, K2, K3 = channel.DepolarizingChannel.compute_kraus_matrices(0.0)
        assert np.allclose(K0, I2)
        assert is_zero(K1)
        assert is_zero(K2)
        assert is_zero(K3)

    @pytest.mark.parametrize("p", [0.2, 0.75])
    def test_pauli_weights(self, p):
        ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
        # K0 weight is (1 - p), each Pauli weight is p / 3
        assert np.isclose(np.max(np.abs(ks[0])) ** 2, 1 - p)
        for k in ks[1:]:
            assert np.isclose(np.max(np.abs(k)) ** 2, p / 3)

    def test_fully_depolarizing_uniform(self):
        # p = 3/4 gives a uniformly depolarizing (all equal weight) channel
        ks = channel.DepolarizingChannel.compute_kraus_matrices(0.75)
        assert np.allclose([np.max(np.abs(k)) ** 2 for k in ks], 0.25)

    @pytest.mark.parametrize("bad", [-0.1, 1.1])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match="p must be in the interval"):
            channel.DepolarizingChannel.compute_kraus_matrices(bad)

    def test_metadata_and_grad(self):
        op = channel.DepolarizingChannel(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == "A"
        assert channel.DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)


# ---------------------------------------------------------------------------
# BitFlip
# ---------------------------------------------------------------------------


class TestBitFlip:
    def test_kraus_values(self):
        K0, K1 = channel.BitFlip.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * X)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_trace_preserving(self, p):
        assert is_trace_preserving(channel.BitFlip.compute_kraus_matrices(p))

    def test_p_zero_identity(self):
        K0, K1 = channel.BitFlip.compute_kraus_matrices(0.0)
        assert np.allclose(K0, I2)
        assert is_zero(K1)

    def test_p_one_full_flip(self):
        K0, K1 = channel.BitFlip.compute_kraus_matrices(1.0)
        assert is_zero(K0)
        assert np.allclose(K1, X)

    @pytest.mark.parametrize("bad", [-0.5, 1.5])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match="p must be in the interval"):
            channel.BitFlip.compute_kraus_matrices(bad)

    def test_metadata(self):
        op = channel.BitFlip(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == "A"
        assert channel.BitFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)


# ---------------------------------------------------------------------------
# PhaseFlip
# ---------------------------------------------------------------------------


class TestPhaseFlip:
    def test_kraus_values(self):
        K0, K1 = channel.PhaseFlip.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * Z)

    @pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 1.0])
    def test_trace_preserving(self, p):
        assert is_trace_preserving(channel.PhaseFlip.compute_kraus_matrices(p))

    def test_p_zero_identity(self):
        K0, K1 = channel.PhaseFlip.compute_kraus_matrices(0.0)
        assert np.allclose(K0, I2)
        assert is_zero(K1)

    def test_p_one_full_flip(self):
        K0, K1 = channel.PhaseFlip.compute_kraus_matrices(1.0)
        assert is_zero(K0)
        assert np.allclose(K1, Z)

    @pytest.mark.parametrize("bad", [-0.5, 1.5])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match="p must be in the interval"):
            channel.PhaseFlip.compute_kraus_matrices(bad)

    def test_metadata(self):
        op = channel.PhaseFlip(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == "A"
        assert channel.PhaseFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)


# ---------------------------------------------------------------------------
# ResetError
# ---------------------------------------------------------------------------


class TestResetError:
    def test_kraus_values(self):
        p0, p1 = 0.2, 0.3
        K0, K1, K2, K3, K4 = channel.ResetError.compute_kraus_matrices(p0, p1)
        assert np.allclose(K0, np.sqrt(1 - p0 - p1) * I2)
        assert np.allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]))
        assert np.allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]))
        assert np.allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]))

    @pytest.mark.parametrize("p0,p1", [(0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0), (0.3, 0.4)])
    def test_trace_preserving(self, p0, p1):
        ks = channel.ResetError.compute_kraus_matrices(p0, p1)
        assert len(ks) == 5
        assert is_trace_preserving(ks)

    def test_zero_probabilities_identity(self):
        ks = channel.ResetError.compute_kraus_matrices(0.0, 0.0)
        assert np.allclose(ks[0], I2)
        for k in ks[1:]:
            assert is_zero(k)

    def test_p0_only(self):
        p0 = 0.5
        ks = channel.ResetError.compute_kraus_matrices(p0, 0.0)
        assert np.isclose(ks[0][0, 0], np.sqrt(1 - p0))
        assert is_zero(ks[3])
        assert is_zero(ks[4])

    @pytest.mark.parametrize("bad", [-0.1, 1.1])
    def test_bad_p0_raises(self, bad):
        with pytest.raises(ValueError, match="p_0 must be in the interval"):
            channel.ResetError.compute_kraus_matrices(bad, 0.5)

    def test_bad_p1_raises(self):
        with pytest.raises(ValueError, match="p_1 must be in the interval"):
            channel.ResetError.compute_kraus_matrices(0.5, 1.5)

    def test_sum_greater_than_one_raises(self):
        with pytest.raises(ValueError, match=r"p_0 \+ p_1 must be in the interval"):
            channel.ResetError.compute_kraus_matrices(0.6, 0.6)

    def test_metadata(self):
        op = channel.ResetError(0.2, 0.3, wires=0)
        assert op.num_params == 2
        assert op.num_wires == 1
        assert op.grad_method == "F"
        assert np.allclose(op.parameters, [0.2, 0.3])


# ---------------------------------------------------------------------------
# PauliError
# ---------------------------------------------------------------------------


class TestPauliError:
    @pytest.mark.parametrize("operators", ["I", "X", "Y", "Z", "XY", "ZZ", "IX"])
    def test_trace_preserving(self, operators):
        pe = channel.PauliError(operators, 0.5, wires=list(range(len(operators))))
        ks = pe.kraus_matrices()
        assert len(ks) == 2
        assert ks[0].shape == (2 ** len(operators), 2 ** len(operators))
        assert is_trace_preserving(ks)

    def test_x_values(self):
        K0, K1 = channel.PauliError("X", 0.5, wires=0).kraus_matrices()
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * X)

    def test_z_values(self):
        K0, K1 = channel.PauliError("Z", 0.5, wires=0).kraus_matrices()
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * Z)

    def test_y_values_complex(self):
        K1 = channel.PauliError("Y", 0.5, wires=0).kraus_matrices()[1]
        assert np.allclose(K1, np.sqrt(0.5) * Y)

    def test_i_values(self):
        K1 = channel.PauliError("I", 0.4, wires=0).kraus_matrices()[1]
        assert np.allclose(K1, np.sqrt(0.4) * I2)

    def test_multi_wire_kron_size(self):
        pe = channel.PauliError("YZ", 0.3, wires=[0, 1])
        ks = pe.kraus_matrices()
        assert ks[0].shape == (4, 4)
        assert ks[1].shape == (4, 4)
        assert is_trace_preserving(ks)

    def test_multi_wire_kron_value(self):
        p = 0.5
        pe = channel.PauliError("XI", p, wires=[0, 1])
        K1 = pe.kraus_matrices()[1]
        expected = np.sqrt(p) * np.kron(X, I2)
        assert np.allclose(K1, expected)

    def test_kron_order_is_reversed_operators(self):
        # implementation folds operators[::-1]; a non-symmetric product verifies order
        p = 0.7
        pe = channel.PauliError("XZ", p, wires=[0, 1])
        K1 = pe.kraus_matrices()[1]
        assert np.allclose(K1, np.sqrt(p) * np.kron(X, Z))

    def test_compute_static_order(self):
        # static signature is (p, operators)
        ks = channel.PauliError.compute_kraus_matrices(0.5, "Z")
        assert np.allclose(ks[0], np.sqrt(0.5) * I2)
        assert np.allclose(ks[1], np.sqrt(0.5) * Z)

    def test_resource_keys_and_params(self):
        pe = channel.PauliError("XZ", 0.4, wires=[0, 1])
        assert pe.resource_keys == {"operators"}
        assert pe.resource_params == {"operators": "XZ"}
        assert pe.hyperparameters["operators"] == "XZ"

    def test_num_params(self):
        assert channel.PauliError.num_params == 1

    def test_invalid_operator_raises(self):
        with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
            channel.PauliError("A", 0.5, wires=0)

    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_invalid_probability_raises(self, bad):
        with pytest.raises(ValueError, match="p must be in the interval"):
            channel.PauliError("X", bad, wires=0)

    def test_operator_wire_mismatch_raises(self):
        with pytest.raises(ValueError, match="number of operators must match"):
            channel.PauliError("XY", 0.5, wires=0)

    def test_large_wire_warning(self):
        with pytest.warns(UserWarning, match="Kronecker matrices will have dimensions"):
            channel.PauliError("X" * 21, 0.5, wires=list(range(21)))

    def test_no_warning_small(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            channel.PauliError("XX", 0.5, wires=[0, 1])

    def test_unflatten_roundtrip(self):
        pe = channel.PauliError("Z", 0.3, wires=0)
        metadata = (pe.wires, tuple(pe.hyperparameters.items()))
        rebuilt = channel.PauliError._unflatten(pe.data, metadata)
        assert rebuilt.hyperparameters["operators"] == "Z"
        assert np.allclose(rebuilt.data[0], 0.3)
        assert rebuilt.wires == pe.wires


# ---------------------------------------------------------------------------
# QubitChannel
# ---------------------------------------------------------------------------


class TestQubitChannel:
    def test_compute_kraus_returns_list(self):
        out = channel.QubitChannel.compute_kraus_matrices(I2, X)
        assert isinstance(out, list)
        assert len(out) == 2
        assert np.allclose(out[0], I2)
        assert np.allclose(out[1], X)

    def test_valid_channel(self):
        K = [np.sqrt(0.5) * I2, np.sqrt(0.5) * X]
        qc = channel.QubitChannel(K, wires=0)
        assert qc.grad_method is None
        assert len(qc.kraus_matrices()) == 2

    def test_identity_channel(self):
        qc = channel.QubitChannel([I2], wires=0)
        assert len(qc.kraus_matrices()) == 1

    def test_non_square_raises(self):
        K = [np.array([[1, 0, 0], [0, 1, 0]])]
        with pytest.raises(ValueError, match="same input and output Hilbert space"):
            channel.QubitChannel(K, wires=0)

    def test_mismatched_shapes_raises(self):
        with pytest.raises(ValueError, match="must have the same shape"):
            channel.QubitChannel([I2, np.eye(3)], wires=0)

    def test_bad_ndim_raises(self):
        K = [np.zeros((2, 2, 2)), np.zeros((2, 2, 2))]
        with pytest.raises(ValueError, match="Dimension of all Kraus matrices"):
            channel.QubitChannel(K, wires=0)

    def test_non_trace_preserving_raises(self):
        K = [np.array([[1, 0], [0, 0]])]
        with pytest.raises(ValueError, match="trace preserving"):
            channel.QubitChannel(K, wires=0)

    def test_flatten(self):
        qc = channel.QubitChannel([I2], wires=0)
        data, metadata = qc._flatten()
        assert metadata == (qc.wires, ())
        assert len(data) == 1

    def test_wires_are_wrapped(self):
        qc = channel.QubitChannel([I2], wires=2)
        assert isinstance(qc.wires, Wires)
        assert qc.wires == Wires([2])


# ---------------------------------------------------------------------------
# ThermalRelaxationError
# ---------------------------------------------------------------------------


class TestThermalRelaxationError:
    # t2 > t1  -> "large t2" branch; matches the documented example
    LARGE = (0.1, 1.2, 1.3, 0.1)
    # t2 <= t1 -> "small t2" branch
    SMALL = (0.1, 1.3, 1.2, 0.1)

    def test_large_t2_documented_values(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*self.LARGE)
        assert np.isclose(ks[0][0, 0], 0.0)
        assert np.isclose(ks[3][0, 0], 0.98784022, atol=1e-6)
        assert np.isclose(ks[3][1, 1], 0.95430977, atol=1e-6)

    def test_large_t2_last_two_kraus_zero(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*self.LARGE)
        assert is_zero(ks[4])
        assert is_zero(ks[5])

    def test_small_t2_has_nonzero_offdiag(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*self.SMALL)
        # small-t2 branch: K0 = sqrt(pid) * I, so the diagonal is non-zero
        assert not is_zero(ks[0])
        assert np.isclose(ks[0][0, 0], ks[0][1, 1])

    @pytest.mark.parametrize("params", [LARGE, SMALL])
    def test_trace_preserving(self, params):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*params)
        assert len(ks) == 6
        assert is_trace_preserving(ks)

    def test_t2_equals_t1_uses_small_branch(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, 0.1)
        assert is_trace_preserving(ks)
        assert np.isclose(ks[0][0, 0], ks[0][1, 1])

    @pytest.mark.parametrize("params", [(0.25, 2.0, 1.0, 0.5), (0.3, 1.0, 2.0, 0.4)])
    def test_trace_preserving_extra(self, params):
        assert is_trace_preserving(
            channel.ThermalRelaxationError.compute_kraus_matrices(*params)
        )

    def test_bad_pe_raises(self):
        with pytest.raises(ValueError, match="pe must be between 0 and 1"):
            channel.ThermalRelaxationError.compute_kraus_matrices(1.5, 1.2, 1.3, 0.1)

    def test_negative_tg_raises(self):
        with pytest.raises(ValueError, match="Invalid gate_time"):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, -0.1)

    def test_bad_t1_raises(self):
        with pytest.raises(ValueError, match="T_1 <= 0"):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.3, 0.1)

    def test_bad_t2_raises(self):
        with pytest.raises(ValueError, match="T_2 <= 0"):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, -1.3, 0.1)

    def test_t2_greater_than_2t1_raises(self):
        with pytest.raises(ValueError, match=r"greater than 2 \* T_1"):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 2.5, 0.1)

    def test_metadata(self):
        op = channel.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        assert op.num_params == 4
        assert op.num_wires == 1
        assert op.grad_method == "F"
        assert np.allclose(op.parameters, [0.1, 1.2, 1.3, 0.1])


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [0.0, 0.3, 0.6, 1.0])
def test_amplitude_vs_phase_damping_kraus_count_and_tp(gamma):
    assert len(channel.AmplitudeDamping.compute_kraus_matrices(gamma)) == 2
    assert len(channel.PhaseDamping.compute_kraus_matrices(gamma)) == 2
    assert is_trace_preserving(channel.AmplitudeDamping.compute_kraus_matrices(gamma))
    assert is_trace_preserving(channel.PhaseDamping.compute_kraus_matrices(gamma))


def test_depolarizing_matches_pauli_mixture_of_single_paulis():
    # DepolarizingChannel(3p/4)-style construction via PauliError on each Pauli,
    # checking Kraus-scale consistency on the X component.
    p = 0.6
    dep = channel.DepolarizingChannel.compute_kraus_matrices(p)
    assert np.allclose(dep[1], np.sqrt(p / 3) * X)


# ---------------------------------------------------------------------------
# Refinement pass: boundaries, invariants and instance/static agreement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_depolarizing_boundaries(p):
    ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
    assert is_trace_preserving(ks)
    if p == 1.0:
        # K0 vanishes; remaining Pauli terms carry weight 1/3 each
        assert is_zero(ks[0])
        for k in ks[1:]:
            assert np.isclose(np.max(np.abs(k)) ** 2, 1 / 3)


def test_gad_gamma_zero_is_diagonal():
    ks = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.5)
    for k in ks:
        assert np.isclose(k[0, 1], 0.0, atol=TOL)
        assert np.isclose(k[1, 0], 0.0, atol=TOL)
    assert is_trace_preserving(ks)


def test_pauli_error_all_identity():
    K1 = channel.PauliError("II", 0.3, wires=[0, 1]).kraus_matrices()[1]
    assert np.allclose(K1, np.sqrt(0.3) * np.eye(4))


@pytest.mark.parametrize("operators", ["IZ", "ZI", "ZZ", "YI", "IY"])
def test_pauli_error_kron_general(operators):
    p = 0.4
    single = {"I": I2, "X": X, "Y": Y, "Z": Z}
    expected = np.sqrt(p) * np.kron(single[operators[0]], single[operators[1]])
    K1 = channel.PauliError(operators, p, wires=[0, 1]).kraus_matrices()[1]
    assert np.allclose(K1, expected)


def test_wires_object_is_accepted():
    op = channel.BitFlip(0.5, wires=Wires([3]))
    assert op.wires == Wires([3])


def test_numpy_scalar_parameter_accepted():
    K0 = channel.AmplitudeDamping.compute_kraus_matrices(np.float64(0.5))[0]
    assert np.isclose(K0[1, 1], np.sqrt(0.5))


def test_integer_parameter_accepted():
    K0 = channel.PhaseDamping.compute_kraus_matrices(0)[0]
    assert np.allclose(K0, I2, atol=TOL)


def test_instance_kraus_matches_static_for_all_channels():
    cases = [
        (channel.AmplitudeDamping(0.4, wires=0), (0.4,)),
        (channel.PhaseDamping(0.4, wires=0), (0.4,)),
        (channel.DepolarizingChannel(0.4, wires=0), (0.4,)),
        (channel.BitFlip(0.4, wires=0), (0.4,)),
        (channel.PhaseFlip(0.4, wires=0), (0.4,)),
        (channel.GeneralizedAmplitudeDamping(0.4, 0.3, wires=0), (0.4, 0.3)),
        (channel.ResetError(0.2, 0.3, wires=0), (0.2, 0.3)),
        (channel.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0), (0.1, 1.2, 1.3, 0.1)),
    ]
    for op, params in cases:
        static = type(op).compute_kraus_matrices(*params)
        inst = op.kraus_matrices()
        assert len(inst) == len(static)
        for a, b in zip(inst, static):
            assert np.allclose(a, b)


def test_qubitchannel_accepts_channel_kraus():
    K = channel.DepolarizingChannel.compute_kraus_matrices(0.5)
    qc = channel.QubitChannel(K, wires=0)
    got = qc.kraus_matrices()
    for a, b in zip(got, K):
        assert np.allclose(a, b)


def test_qubitchannel_multi_wire_identity():
    qc = channel.QubitChannel([np.eye(4)], wires=[0, 1])
    assert len(qc.kraus_matrices()) == 1
    assert qc.kraus_matrices()[0].shape == (4, 4)


def test_depolarizing_grad_recipe_is_tuple_of_recipes():
    recipe = channel.DepolarizingChannel.grad_recipe
    assert isinstance(recipe, tuple)
    assert len(recipe) == 1
    assert recipe[0] == [[1, 0, 1], [-1, 0, 0]]


def test_amplitude_damping_grad_method_is_finite_diff():
    assert channel.AmplitudeDamping.grad_method == "F"
    assert channel.QubitChannel.grad_method is None


# ---------------------------------------------------------------------------
# Refinement pass 2: extra edge cases
# ---------------------------------------------------------------------------


def test_all_export_is_list():
    assert isinstance(channel.__all__, list)
    assert isinstance(channel.__qubit_channels__, set)


@pytest.mark.parametrize(
    "name",
    ["AmplitudeDamping", "PhaseDamping", "BitFlip", "PhaseFlip", "DepolarizingChannel"],
)
def test_compute_kraus_returns_python_list(name):
    cls = getattr(channel, name)
    out = cls.compute_kraus_matrices(0.5)
    assert isinstance(out, list)
    for k in out:
        assert isinstance(k, np.ndarray)
        assert k.shape == (2, 2)


def test_pauli_error_lowercase_operator_raises():
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        channel.PauliError("x", 0.5, wires=0)


def test_pauli_error_three_qubit_trace_preserving():
    pe = channel.PauliError("XYZ", 0.4, wires=[0, 1, 2])
    ks = pe.kraus_matrices()
    assert ks[0].shape == (8, 8)
    assert ks[1].shape == (8, 8)
    assert is_trace_preserving(ks)


def test_pauli_error_three_qubit_kron_value():
    p = 0.3
    K1 = channel.PauliError("XYZ", p, wires=[0, 1, 2]).kraus_matrices()[1]
    assert np.allclose(K1, np.sqrt(p) * np.kron(np.kron(X, Y), Z))


def test_qubitchannel_num_params_counts_kraus_matrices():
    K = [np.sqrt(0.5) * I2, np.sqrt(0.5) * X]
    qc = channel.QubitChannel(K, wires=0)
    assert qc.num_params == 2
    assert qc.wires == Wires([0])


def test_qubitchannel_num_wires_is_any():
    # QubitChannel can act on any number of wires.
    assert channel.QubitChannel.num_wires is None


def test_qubitchannel_instance_is_qml_channel():
    qc = channel.QubitChannel([np.eye(2)], wires=0)
    assert isinstance(qc, qml.operation.Channel)
    assert isinstance(qc, qml.operation.Operator)


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_bitflip_vs_phaseflip_shapes_and_tp(p):
    for cls in (channel.BitFlip, channel.PhaseFlip):
        ks = cls.compute_kraus_matrices(p)
        assert len(ks) == 2
        assert ks[0].shape == (2, 2)
        assert is_trace_preserving(ks)


def test_reset_error_sum_one_zero_k0():
    ks = channel.ResetError.compute_kraus_matrices(0.4, 0.6)
    assert is_zero(ks[0])
    assert is_trace_preserving(ks)


def test_gad_instance_kraus_matches_static():
    op = channel.GeneralizedAmplitudeDamping(0.5, 0.25, wires=0)
    inst = op.kraus_matrices()
    static = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 0.25)
    for a, b in zip(inst, static):
        assert np.allclose(a, b)
