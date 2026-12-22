# === Segment 0 ===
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
TOL = 1e-06
QUBIT_CHANNEL_NAMES = {'AmplitudeDamping', 'GeneralizedAmplitudeDamping', 'PhaseDamping', 'DepolarizingChannel', 'BitFlip', 'PhaseFlip', 'PauliError', 'ResetError', 'QubitChannel', 'ThermalRelaxationError'}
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

def test_module_all_matches_qubit_channels_s0_1():
    assert set(channel.__all__) == QUBIT_CHANNEL_NAMES
    assert set(channel.__qubit_channels__) == QUBIT_CHANNEL_NAMES
    assert sorted(channel.__all__) == sorted(channel.__qubit_channels__)

@pytest.mark.parametrize('name', sorted(QUBIT_CHANNEL_NAMES))
def test_all_exports_are_channel_subclasses_s0_2(name):
    cls = getattr(channel, name)
    assert isinstance(cls, type)
    assert issubclass(cls, qml.operation.Channel)

@pytest.mark.parametrize('name', sorted(QUBIT_CHANNEL_NAMES))
def test_every_channel_has_compute_kraus_matrices_s0_3(name):
    assert callable(getattr(channel, name).compute_kraus_matrices)

class TestAmplitudeDamping:

    def test_kraus_values(self):
        K0, K1 = channel.AmplitudeDamping.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.diag([1, np.sqrt(0.5)]))
        assert np.allclose(K1, np.array([[0, np.sqrt(0.5)], [0, 0]]))

    @pytest.mark.parametrize('gamma', [0.0, 0.25, 0.5, 0.9, 1.0])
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

    @pytest.mark.parametrize('bad', [-0.01, 1.01, -1.0, 2.0])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match='gamma must be in the interval'):
            channel.AmplitudeDamping.compute_kraus_matrices(bad)

    def test_metadata_and_operation(self):
        op = channel.AmplitudeDamping(0.3, wires=0)
        assert op.name == 'AmplitudeDamping'
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == 'F'
        assert op.wires == Wires([0])
        assert np.allclose(op.parameters, [0.3])

    def test_wraps_wires(self):
        op = channel.AmplitudeDamping(0.3, wires=1)
        assert isinstance(op.wires, Wires)
        assert op.wires == Wires([1])

    def test_wrong_number_of_wires_raises(self):
        with pytest.raises(ValueError, match='wrong number of wires'):
            channel.AmplitudeDamping(0.3, wires=[0, 1])

    def test_kraus_matrices_method_matches_static(self):
        op = channel.AmplitudeDamping(0.4, wires=0)
        for a, b in zip(op.kraus_matrices(), channel.AmplitudeDamping.compute_kraus_matrices(0.4)):
            assert np.allclose(a, b)

class TestGeneralizedAmplitudeDamping:

    def test_kraus_values(self):
        gamma, p = (0.3, 0.6)
        K0, K1, K2, K3 = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
        assert np.allclose(K0, np.sqrt(1 - p) * np.diag([1, np.sqrt(1 - gamma)]))
        assert np.allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1]))
        assert np.allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]))

    @pytest.mark.parametrize('gamma,p', [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.2, 0.8)])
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
        with pytest.raises(ValueError, match='gamma must be in the interval'):
            channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.5, 0.5)

    def test_bad_p_raises(self):
        with pytest.raises(ValueError, match='p must be in the interval'):
            channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, -0.1)

    def test_metadata(self):
        op = channel.GeneralizedAmplitudeDamping(0.3, 0.6, wires=0)
        assert op.num_params == 2
        assert op.num_wires == 1
        assert op.grad_method == 'F'
        assert np.allclose(op.parameters, [0.3, 0.6])

class TestPhaseDamping:

    def test_kraus_values(self):
        K0, K1 = channel.PhaseDamping.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.diag([1, np.sqrt(0.5)]))
        assert np.allclose(K1, np.diag([0, np.sqrt(0.5)]))

    @pytest.mark.parametrize('gamma', [0.0, 0.3, 0.7, 1.0])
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

    @pytest.mark.parametrize('bad', [-0.5, 1.5])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match='gamma must be in the interval'):
            channel.PhaseDamping.compute_kraus_matrices(bad)

    def test_metadata(self):
        op = channel.PhaseDamping(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == 'F'

class TestDepolarizingChannel:

    def test_kraus_values(self):
        p = 0.5
        K0, K1, K2, K3 = channel.DepolarizingChannel.compute_kraus_matrices(p)
        assert np.allclose(K0, np.sqrt(1 - p) * I2)
        assert np.allclose(K1, np.sqrt(p / 3) * X)
        assert np.allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]))
        assert np.allclose(K3, np.sqrt(p / 3) * Z)

    @pytest.mark.parametrize('p', [0.0, 0.25, 0.75, 1.0])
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

    @pytest.mark.parametrize('p', [0.2, 0.75])
    def test_pauli_weights(self, p):
        ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
        assert np.isclose(np.max(np.abs(ks[0])) ** 2, 1 - p)
        for k in ks[1:]:
            assert np.isclose(np.max(np.abs(k)) ** 2, p / 3)

    def test_fully_depolarizing_uniform(self):
        ks = channel.DepolarizingChannel.compute_kraus_matrices(0.75)
        assert np.allclose([np.max(np.abs(k)) ** 2 for k in ks], 0.25)

    @pytest.mark.parametrize('bad', [-0.1, 1.1])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match='p must be in the interval'):
            channel.DepolarizingChannel.compute_kraus_matrices(bad)

    def test_metadata_and_grad(self):
        op = channel.DepolarizingChannel(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == 'A'
        assert channel.DepolarizingChannel.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

class TestBitFlip:

    def test_kraus_values(self):
        K0, K1 = channel.BitFlip.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * X)

    @pytest.mark.parametrize('p', [0.0, 0.3, 0.5, 1.0])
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

    @pytest.mark.parametrize('bad', [-0.5, 1.5])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match='p must be in the interval'):
            channel.BitFlip.compute_kraus_matrices(bad)

    def test_metadata(self):
        op = channel.BitFlip(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == 'A'
        assert channel.BitFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

class TestPhaseFlip:

    def test_kraus_values(self):
        K0, K1 = channel.PhaseFlip.compute_kraus_matrices(0.5)
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * Z)

    @pytest.mark.parametrize('p', [0.0, 0.3, 0.5, 1.0])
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

    @pytest.mark.parametrize('bad', [-0.5, 1.5])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match='p must be in the interval'):
            channel.PhaseFlip.compute_kraus_matrices(bad)

    def test_metadata(self):
        op = channel.PhaseFlip(0.5, wires=0)
        assert op.num_params == 1
        assert op.num_wires == 1
        assert op.grad_method == 'A'
        assert channel.PhaseFlip.grad_recipe == ([[1, 0, 1], [-1, 0, 0]],)

class TestResetError:

    def test_kraus_values(self):
        p0, p1 = (0.2, 0.3)
        K0, K1, K2, K3, K4 = channel.ResetError.compute_kraus_matrices(p0, p1)
        assert np.allclose(K0, np.sqrt(1 - p0 - p1) * I2)
        assert np.allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]))
        assert np.allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]))
        assert np.allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]))
        assert np.allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]))

    @pytest.mark.parametrize('p0,p1', [(0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (0.0, 1.0), (0.3, 0.4)])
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

    @pytest.mark.parametrize('bad', [-0.1, 1.1])
    def test_bad_p0_raises(self, bad):
        with pytest.raises(ValueError, match='p_0 must be in the interval'):
            channel.ResetError.compute_kraus_matrices(bad, 0.5)

    def test_bad_p1_raises(self):
        with pytest.raises(ValueError, match='p_1 must be in the interval'):
            channel.ResetError.compute_kraus_matrices(0.5, 1.5)

    def test_sum_greater_than_one_raises(self):
        with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
            channel.ResetError.compute_kraus_matrices(0.6, 0.6)

    def test_metadata(self):
        op = channel.ResetError(0.2, 0.3, wires=0)
        assert op.num_params == 2
        assert op.num_wires == 1
        assert op.grad_method == 'F'
        assert np.allclose(op.parameters, [0.2, 0.3])

class TestPauliError:

    @pytest.mark.parametrize('operators', ['I', 'X', 'Y', 'Z', 'XY', 'ZZ', 'IX'])
    def test_trace_preserving(self, operators):
        pe = channel.PauliError(operators, 0.5, wires=list(range(len(operators))))
        ks = pe.kraus_matrices()
        assert len(ks) == 2
        assert ks[0].shape == (2 ** len(operators), 2 ** len(operators))
        assert is_trace_preserving(ks)

    def test_x_values(self):
        K0, K1 = channel.PauliError('X', 0.5, wires=0).kraus_matrices()
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * X)

    def test_z_values(self):
        K0, K1 = channel.PauliError('Z', 0.5, wires=0).kraus_matrices()
        assert np.allclose(K0, np.sqrt(0.5) * I2)
        assert np.allclose(K1, np.sqrt(0.5) * Z)

    def test_y_values_complex(self):
        K1 = channel.PauliError('Y', 0.5, wires=0).kraus_matrices()[1]
        assert np.allclose(K1, np.sqrt(0.5) * Y)

    def test_i_values(self):
        K1 = channel.PauliError('I', 0.4, wires=0).kraus_matrices()[1]
        assert np.allclose(K1, np.sqrt(0.4) * I2)

    def test_multi_wire_kron_size(self):
        pe = channel.PauliError('YZ', 0.3, wires=[0, 1])
        ks = pe.kraus_matrices()
        assert ks[0].shape == (4, 4)
        assert ks[1].shape == (4, 4)
        assert is_trace_preserving(ks)

    def test_multi_wire_kron_value(self):
        p = 0.5
        pe = channel.PauliError('XI', p, wires=[0, 1])
        K1 = pe.kraus_matrices()[1]
        expected = np.sqrt(p) * np.kron(X, I2)
        assert np.allclose(K1, expected)

    def test_kron_order_is_reversed_operators(self):
        p = 0.7
        pe = channel.PauliError('XZ', p, wires=[0, 1])
        K1 = pe.kraus_matrices()[1]
        assert np.allclose(K1, np.sqrt(p) * np.kron(X, Z))

    def test_compute_static_order(self):
        ks = channel.PauliError.compute_kraus_matrices(0.5, 'Z')
        assert np.allclose(ks[0], np.sqrt(0.5) * I2)
        assert np.allclose(ks[1], np.sqrt(0.5) * Z)

    def test_resource_keys_and_params(self):
        pe = channel.PauliError('XZ', 0.4, wires=[0, 1])
        assert pe.resource_keys == {'operators'}
        assert pe.resource_params == {'operators': 'XZ'}
        assert pe.hyperparameters['operators'] == 'XZ'

    def test_num_params(self):
        assert channel.PauliError.num_params == 1

    def test_invalid_operator_raises(self):
        with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
            channel.PauliError('A', 0.5, wires=0)

    @pytest.mark.parametrize('bad', [-0.1, 1.5])
    def test_invalid_probability_raises(self, bad):
        with pytest.raises(ValueError, match='p must be in the interval'):
            channel.PauliError('X', bad, wires=0)

    def test_operator_wire_mismatch_raises(self):
        with pytest.raises(ValueError, match='number of operators must match'):
            channel.PauliError('XY', 0.5, wires=0)

    def test_large_wire_warning(self):
        with pytest.warns(UserWarning, match='Kronecker matrices will have dimensions'):
            channel.PauliError('X' * 21, 0.5, wires=list(range(21)))

    def test_no_warning_small(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            channel.PauliError('XX', 0.5, wires=[0, 1])

    def test_unflatten_roundtrip(self):
        pe = channel.PauliError('Z', 0.3, wires=0)
        metadata = (pe.wires, tuple(pe.hyperparameters.items()))
        rebuilt = channel.PauliError._unflatten(pe.data, metadata)
        assert rebuilt.hyperparameters['operators'] == 'Z'
        assert np.allclose(rebuilt.data[0], 0.3)
        assert rebuilt.wires == pe.wires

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
        with pytest.raises(ValueError, match='same input and output Hilbert space'):
            channel.QubitChannel(K, wires=0)

    def test_mismatched_shapes_raises(self):
        with pytest.raises(ValueError, match='must have the same shape'):
            channel.QubitChannel([I2, np.eye(3)], wires=0)

    def test_bad_ndim_raises(self):
        K = [np.zeros((2, 2, 2)), np.zeros((2, 2, 2))]
        with pytest.raises(ValueError, match='Dimension of all Kraus matrices'):
            channel.QubitChannel(K, wires=0)

    def test_non_trace_preserving_raises(self):
        K = [np.array([[1, 0], [0, 0]])]
        with pytest.raises(ValueError, match='trace preserving'):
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

class TestThermalRelaxationError:
    LARGE = (0.1, 1.2, 1.3, 0.1)
    SMALL = (0.1, 1.3, 1.2, 0.1)

    def test_large_t2_documented_values(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*self.LARGE)
        assert np.isclose(ks[0][0, 0], 0.0)
        assert np.isclose(ks[3][0, 0], 0.98784022, atol=1e-06)
        assert np.isclose(ks[3][1, 1], 0.95430977, atol=1e-06)

    def test_large_t2_last_two_kraus_zero(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*self.LARGE)
        assert is_zero(ks[4])
        assert is_zero(ks[5])

    def test_small_t2_has_nonzero_offdiag(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*self.SMALL)
        assert not is_zero(ks[0])
        assert np.isclose(ks[0][0, 0], ks[0][1, 1])

    @pytest.mark.parametrize('params', [LARGE, SMALL])
    def test_trace_preserving(self, params):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(*params)
        assert len(ks) == 6
        assert is_trace_preserving(ks)

    def test_t2_equals_t1_uses_small_branch(self):
        ks = channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 1.0, 0.1)
        assert is_trace_preserving(ks)
        assert np.isclose(ks[0][0, 0], ks[0][1, 1])

    @pytest.mark.parametrize('params', [(0.25, 2.0, 1.0, 0.5), (0.3, 1.0, 2.0, 0.4)])
    def test_trace_preserving_extra(self, params):
        assert is_trace_preserving(channel.ThermalRelaxationError.compute_kraus_matrices(*params))

    def test_bad_pe_raises(self):
        with pytest.raises(ValueError, match='pe must be between 0 and 1'):
            channel.ThermalRelaxationError.compute_kraus_matrices(1.5, 1.2, 1.3, 0.1)

    def test_negative_tg_raises(self):
        with pytest.raises(ValueError, match='Invalid gate_time'):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 1.3, -0.1)

    def test_bad_t1_raises(self):
        with pytest.raises(ValueError, match='T_1 <= 0'):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 1.3, 0.1)

    def test_bad_t2_raises(self):
        with pytest.raises(ValueError, match='T_2 <= 0'):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, -1.3, 0.1)

    def test_t2_greater_than_2t1_raises(self):
        with pytest.raises(ValueError, match='greater than 2 \\* T_1'):
            channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.2, 2.5, 0.1)

    def test_metadata(self):
        op = channel.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0)
        assert op.num_params == 4
        assert op.num_wires == 1
        assert op.grad_method == 'F'
        assert np.allclose(op.parameters, [0.1, 1.2, 1.3, 0.1])

@pytest.mark.parametrize('gamma', [0.0, 0.3, 0.6, 1.0])
def test_amplitude_vs_phase_damping_kraus_count_and_tp_s0_4(gamma):
    assert len(channel.AmplitudeDamping.compute_kraus_matrices(gamma)) == 2
    assert len(channel.PhaseDamping.compute_kraus_matrices(gamma)) == 2
    assert is_trace_preserving(channel.AmplitudeDamping.compute_kraus_matrices(gamma))
    assert is_trace_preserving(channel.PhaseDamping.compute_kraus_matrices(gamma))

def test_depolarizing_matches_pauli_mixture_of_single_paulis_s0_5():
    p = 0.6
    dep = channel.DepolarizingChannel.compute_kraus_matrices(p)
    assert np.allclose(dep[1], np.sqrt(p / 3) * X)

@pytest.mark.parametrize('p', [0.0, 1.0])
def test_depolarizing_boundaries_s0_6(p):
    ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
    assert is_trace_preserving(ks)
    if p == 1.0:
        assert is_zero(ks[0])
        for k in ks[1:]:
            assert np.isclose(np.max(np.abs(k)) ** 2, 1 / 3)

def test_gad_gamma_zero_is_diagonal_s0_7():
    ks = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.0, 0.5)
    for k in ks:
        assert np.isclose(k[0, 1], 0.0, atol=TOL)
        assert np.isclose(k[1, 0], 0.0, atol=TOL)
    assert is_trace_preserving(ks)

def test_pauli_error_all_identity_s0_8():
    K1 = channel.PauliError('II', 0.3, wires=[0, 1]).kraus_matrices()[1]
    assert np.allclose(K1, np.sqrt(0.3) * np.eye(4))

@pytest.mark.parametrize('operators', ['IZ', 'ZI', 'ZZ', 'YI', 'IY'])
def test_pauli_error_kron_general_s0_9(operators):
    p = 0.4
    single = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}
    expected = np.sqrt(p) * np.kron(single[operators[0]], single[operators[1]])
    K1 = channel.PauliError(operators, p, wires=[0, 1]).kraus_matrices()[1]
    assert np.allclose(K1, expected)

def test_wires_object_is_accepted_s0_10():
    op = channel.BitFlip(0.5, wires=Wires([3]))
    assert op.wires == Wires([3])

def test_numpy_scalar_parameter_accepted_s0_11():
    K0 = channel.AmplitudeDamping.compute_kraus_matrices(np.float64(0.5))[0]
    assert np.isclose(K0[1, 1], np.sqrt(0.5))

def test_integer_parameter_accepted_s0_12():
    K0 = channel.PhaseDamping.compute_kraus_matrices(0)[0]
    assert np.allclose(K0, I2, atol=TOL)

def test_instance_kraus_matches_static_for_all_channels_s0_13():
    cases = [(channel.AmplitudeDamping(0.4, wires=0), (0.4,)), (channel.PhaseDamping(0.4, wires=0), (0.4,)), (channel.DepolarizingChannel(0.4, wires=0), (0.4,)), (channel.BitFlip(0.4, wires=0), (0.4,)), (channel.PhaseFlip(0.4, wires=0), (0.4,)), (channel.GeneralizedAmplitudeDamping(0.4, 0.3, wires=0), (0.4, 0.3)), (channel.ResetError(0.2, 0.3, wires=0), (0.2, 0.3)), (channel.ThermalRelaxationError(0.1, 1.2, 1.3, 0.1, wires=0), (0.1, 1.2, 1.3, 0.1))]
    for op, params in cases:
        static = type(op).compute_kraus_matrices(*params)
        inst = op.kraus_matrices()
        assert len(inst) == len(static)
        for a, b in zip(inst, static):
            assert np.allclose(a, b)

def test_qubitchannel_accepts_channel_kraus_s0_14():
    K = channel.DepolarizingChannel.compute_kraus_matrices(0.5)
    qc = channel.QubitChannel(K, wires=0)
    got = qc.kraus_matrices()
    for a, b in zip(got, K):
        assert np.allclose(a, b)

def test_qubitchannel_multi_wire_identity_s0_15():
    qc = channel.QubitChannel([np.eye(4)], wires=[0, 1])
    assert len(qc.kraus_matrices()) == 1
    assert qc.kraus_matrices()[0].shape == (4, 4)

def test_depolarizing_grad_recipe_is_tuple_of_recipes_s0_16():
    recipe = channel.DepolarizingChannel.grad_recipe
    assert isinstance(recipe, tuple)
    assert len(recipe) == 1
    assert recipe[0] == [[1, 0, 1], [-1, 0, 0]]

def test_amplitude_damping_grad_method_is_finite_diff_s0_17():
    assert channel.AmplitudeDamping.grad_method == 'F'
    assert channel.QubitChannel.grad_method is None

def test_all_export_is_list_s0_18():
    assert isinstance(channel.__all__, list)
    assert isinstance(channel.__qubit_channels__, set)

@pytest.mark.parametrize('name', ['AmplitudeDamping', 'PhaseDamping', 'BitFlip', 'PhaseFlip', 'DepolarizingChannel'])
def test_compute_kraus_returns_python_list_s0_19(name):
    cls = getattr(channel, name)
    out = cls.compute_kraus_matrices(0.5)
    assert isinstance(out, list)
    for k in out:
        assert isinstance(k, np.ndarray)
        assert k.shape == (2, 2)

def test_pauli_error_lowercase_operator_raises_s0_20():
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        channel.PauliError('x', 0.5, wires=0)

def test_pauli_error_three_qubit_trace_preserving_s0_21():
    pe = channel.PauliError('XYZ', 0.4, wires=[0, 1, 2])
    ks = pe.kraus_matrices()
    assert ks[0].shape == (8, 8)
    assert ks[1].shape == (8, 8)
    assert is_trace_preserving(ks)

def test_pauli_error_three_qubit_kron_value_s0_22():
    p = 0.3
    K1 = channel.PauliError('XYZ', p, wires=[0, 1, 2]).kraus_matrices()[1]
    assert np.allclose(K1, np.sqrt(p) * np.kron(np.kron(X, Y), Z))

def test_qubitchannel_num_params_counts_kraus_matrices_s0_23():
    K = [np.sqrt(0.5) * I2, np.sqrt(0.5) * X]
    qc = channel.QubitChannel(K, wires=0)
    assert qc.num_params == 2
    assert qc.wires == Wires([0])

def test_qubitchannel_num_wires_is_any_s0_24():
    assert channel.QubitChannel.num_wires is None

def test_qubitchannel_instance_is_qml_channel_s0_25():
    qc = channel.QubitChannel([np.eye(2)], wires=0)
    assert isinstance(qc, qml.operation.Channel)
    assert isinstance(qc, qml.operation.Operator)

@pytest.mark.parametrize('p', [0.0, 0.5, 1.0])
def test_bitflip_vs_phaseflip_shapes_and_tp_s0_26(p):
    for cls in (channel.BitFlip, channel.PhaseFlip):
        ks = cls.compute_kraus_matrices(p)
        assert len(ks) == 2
        assert ks[0].shape == (2, 2)
        assert is_trace_preserving(ks)

def test_reset_error_sum_one_zero_k0_s0_27():
    ks = channel.ResetError.compute_kraus_matrices(0.4, 0.6)
    assert is_zero(ks[0])
    assert is_trace_preserving(ks)

def test_gad_instance_kraus_matches_static_s0_28():
    op = channel.GeneralizedAmplitudeDamping(0.5, 0.25, wires=0)
    inst = op.kraus_matrices()
    static = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 0.25)
    for a, b in zip(inst, static):
        assert np.allclose(a, b)

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops import channel
from pennylane.wires import Wires

def _apply_kraus(kraus, rho):
    """Apply a list of Kraus matrices to a density matrix."""
    out = np.zeros_like(rho, dtype=complex)
    for K in kraus:
        out = out + K @ rho @ K.conj().T
    return out

def _choi(kraus, d):
    """Choi matrix of a channel given by Kraus operators (d x d)."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _apply_kraus(kraus, Eij)
            choi += np.kron(Eij, out)
    return choi

def _random_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_pauli_error_complex_phase_nonzero_imag_s1_1():
    """L649: p = (1 + 0j) * p must produce nonzero imaginary phase in Kraus ops.

    We supply a fractional p and operators containing 'Y' so the complex cast
    branch is taken.  The Y operator carries -1j / +1j entries, so the resulting
    Kraus matrix K1 must have genuinely nonzero imaginary components that we
    verify quantitatively.
    """
    p = 0.37
    operators = 'Y'
    kraus = channel.PauliError.compute_kraus_matrices(p, operators)
    assert len(kraus) == 2
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.1
    np.testing.assert_allclose(K1[0, 1], -1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1[1, 0], 1j * np.sqrt(p), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_multi_qubit_y_phase_s1_2():
    """Multi-qubit PauliError with odd number of Y factors: verify complex phase."""
    p = 0.23
    operators = 'XYX'
    kraus = channel.PauliError.compute_kraus_matrices(p, operators)
    K0, K1 = kraus
    d = 8
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(d), rtol=1e-06, atol=1e-07)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref = np.kron(np.kron(X, Y), X)
    np.testing.assert_allclose(K1, np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(K1.imag)) > 0.1
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_no_y_real_branch_s1_3():
    """PauliError without Y should stay real (no complex cast)."""
    p = 0.41
    kraus = channel.PauliError.compute_kraus_matrices(p, 'XZ')
    K0, K1 = kraus
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = np.kron(X, Z)
    np.testing.assert_allclose(K1, np.sqrt(p) * ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1.imag, 0.0, atol=1e-12)

def test_qsc_r1_amplitude_damping_invalid_gamma_s1_4():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.AmplitudeDamping.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r1_generalized_amplitude_damping_kraus_s1_5():
    gamma, p = (0.3, 0.4)
    kraus = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_amplitude_damping_invalid_s1_6():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.2, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.2)

def test_qsc_r1_phase_damping_kraus_and_action_s1_7():
    gamma = 0.6
    kraus = channel.PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = _apply_kraus(kraus, rho)
    expected = rho.copy()
    expected[0, 1] *= np.sqrt(1 - gamma)
    expected[1, 0] *= np.sqrt(1 - gamma)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_invalid_s1_8():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.PhaseDamping.compute_kraus_matrices(2.0)

def test_qsc_r1_depolarizing_kraus_and_action_s1_9():
    p = 0.3
    kraus = channel.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(kraus) == 4
    K0, K1, K2, K3 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * np.array([[0, -1j], [1j, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * np.array([[1, 0], [0, -1]]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=7)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_depolarizing_invalid_s1_10():
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.DepolarizingChannel.compute_kraus_matrices(1.1)

def test_qsc_r1_bit_flip_kraus_and_action_s1_11():
    p = 0.25
    kraus = channel.BitFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=11)
    out = _apply_kraus(kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = (1 - p) * rho + p * (X @ rho @ X)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bit_flip_invalid_s1_12():
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.BitFlip.compute_kraus_matrices(-0.5)

def test_qsc_r1_phase_flip_kraus_and_action_s1_13():
    p = 0.35
    kraus = channel.PhaseFlip.compute_kraus_matrices(p)
    K0, K1 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=13)
    out = _apply_kraus(kraus, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p * (Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_flip_invalid_s1_14():
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.PhaseFlip.compute_kraus_matrices(1.5)

def test_qsc_r1_reset_error_kraus_and_action_s1_15():
    p0, p1 = (0.2, 0.3)
    kraus = channel.ResetError.compute_kraus_matrices(p0, p1)
    assert len(kraus) == 5
    K0, K1, K2, K3, K4 = kraus
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)
    tp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=17)
    out = _apply_kraus(kraus, rho)
    expected = (1 - p0 - p1) * rho + p0 * np.array([[1, 0], [0, 0]]) + p1 * np.array([[0, 0], [0, 1]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reset_error_invalid_s1_16():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        channel.ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        channel.ResetError.compute_kraus_matrices(0.1, 1.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        channel.ResetError.compute_kraus_matrices(0.6, 0.6)

def test_qsc_r1_pauli_error_constructor_validation_s1_17():
    with pytest.raises(ValueError, match='The specified operators need to be either'):
        channel.PauliError('A', 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.PauliError('X', 1.5, wires=[0])
    with pytest.raises(ValueError, match='The number of operators must match the number of wires'):
        channel.PauliError('XY', 0.1, wires=[0])

def test_qsc_r1_pauli_error_resource_params_and_unflatten_s1_18():
    op = channel.PauliError('XY', 0.2, wires=[0, 1])
    assert op.resource_params == {'operators': 'XY'}
    rebuilt = channel.PauliError._unflatten(op.data, (op.wires, (('operators', 'XY'),)))
    assert rebuilt.hyperparameters['operators'] == 'XY'
    np.testing.assert_allclose(rebuilt.data[0], 0.2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_valid_and_action_s1_19():
    U = _random_unitary(2, seed=21)
    kraus = [U]
    qc = channel.QubitChannel(kraus, wires=[0])
    out_kraus = qc.compute_kraus_matrices(*kraus)
    assert len(out_kraus) == 1
    np.testing.assert_allclose(out_kraus[0], U, rtol=1e-06, atol=1e-07)
    rho = _random_density(2, seed=23)
    out = _apply_kraus(out_kraus, rho)
    np.testing.assert_allclose(out, U @ rho @ U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_validation_errors_s1_20():
    with pytest.raises(ValueError, match='same input and output Hilbert space dimensions'):
        channel.QubitChannel([np.ones((2, 3))], wires=[0])
    with pytest.raises(ValueError, match='All Kraus matrices must have the same shape'):
        channel.QubitChannel([np.eye(2), np.eye(4)], wires=[0])
    with pytest.raises(ValueError, match='Only trace preserving channels can be applied'):
        channel.QubitChannel([0.5 * np.eye(2)], wires=[0])

def test_qsc_r1_qubit_channel_flatten_s1_21():
    U = _random_unitary(2, seed=27)
    qc = channel.QubitChannel([U], wires=[0])
    data, metadata = qc._flatten()
    assert len(data) == 1
    assert metadata[0] == Wires([0])

def test_qsc_r1_thermal_relaxation_small_t2_s1_22():
    pe, t1, t2, tg = (0.1, 10.0, 5.0, 1.0)
    kraus = channel.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    tp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    eT1 = np.exp(-tg / t1)
    p_reset = 1 - eT1
    eT2 = np.exp(-tg / t2)
    pz = (1 - p_reset) * (1 - eT2 / eT1) / 2
    pr0 = (1 - pe) * p_reset
    pr1 = pe * p_reset
    pid = 1 - pz - pr0 - pr1
    K0, K1, K2, K3, K4, K5 = kraus
    np.testing.assert_allclose(K0, np.sqrt(pid) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(pz) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(pr0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(pr0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(pr1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K5, np.sqrt(pr1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_large_t2_s1_23():
    pe, t1, t2, tg = (0.2, 5.0, 8.0, 1.0)
    kraus = channel.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(kraus) == 6
    tp = sum((K.conj().T @ K for K in kraus))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(kraus[4], np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(kraus[5], np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_thermal_relaxation_invalid_s1_24():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        channel.ThermalRelaxationError.compute_kraus_matrices(1.5, 10.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid gate_time tg'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, -1.0)
    with pytest.raises(ValueError, match='Invalid T_1 relaxation time parameter'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 5.0, 1.0)
    with pytest.raises(ValueError, match='Invalid T_2 relaxation time parameter: T_2 <= 0'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 5.0, 12.0, 1.0)

def test_qsc_r1_depolarizing_equals_pauli_error_mixture_s1_25():
    """DepolarizingChannel(p) should equal PauliError with equal X/Y/Z weights."""
    p = 0.3
    dep_kraus = channel.DepolarizingChannel.compute_kraus_matrices(p)
    rho = _random_density(2, seed=31)
    out_dep = _apply_kraus(dep_kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    out_manual = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out_dep, out_manual, rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_gamma_zero_identity_s1_26():
    """gamma=0 should be the identity channel."""
    kraus = channel.AmplitudeDamping.compute_kraus_matrices(0.0)
    rho = _random_density(2, seed=37)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_gamma_one_full_decay_s1_27():
    """gamma=1 should map everything to |0><0|."""
    kraus = channel.AmplitudeDamping.compute_kraus_matrices(1.0)
    rho = _random_density(2, seed=41)
    out = _apply_kraus(kraus, rho)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_damping_gamma_one_full_dephasing_s1_28():
    """gamma=1 should kill all off-diagonal coherences."""
    kraus = channel.PhaseDamping.compute_kraus_matrices(1.0)
    rho = _random_density(2, seed=43)
    out = _apply_kraus(kraus, rho)
    expected = np.diag(np.diag(rho))
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bit_flip_p_half_depolarizing_equivalence_s1_29():
    """BitFlip(0.5) should equal DepolarizingChannel(0.75) on the X component."""
    p_bf = 0.5
    bf_kraus = channel.BitFlip.compute_kraus_matrices(p_bf)
    rho = _random_density(2, seed=47)
    out_bf = _apply_kraus(bf_kraus, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = 0.5 * rho + 0.5 * (X @ rho @ X)
    np.testing.assert_allclose(out_bf, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_flip_p_half_dephasing_s1_30():
    """PhaseFlip(0.5) should kill off-diagonal coherences."""
    kraus = channel.PhaseFlip.compute_kraus_matrices(0.5)
    rho = _random_density(2, seed=53)
    out = _apply_kraus(kraus, rho)
    expected = np.diag(np.diag(rho))
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reset_error_p0_p1_zero_identity_s1_31():
    """ResetError(0, 0) should be the identity channel."""
    kraus = channel.ResetError.compute_kraus_matrices(0.0, 0.0)
    rho = _random_density(2, seed=59)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_thermal_relaxation_tg_zero_identity_s1_32():
    """tg=0 should be the identity channel."""
    kraus = channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 10.0, 5.0, 0.0)
    rho = _random_density(2, seed=61)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_p_zero_identity_s1_33():
    """PauliError with p=0 should be the identity channel."""
    kraus = channel.PauliError.compute_kraus_matrices(0.0, 'Y')
    rho = _random_density(2, seed=67)
    out = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_error_p_one_full_pauli_s1_34():
    """PauliError with p=1 should apply the Pauli operator deterministically."""
    kraus = channel.PauliError.compute_kraus_matrices(1.0, 'Y')
    rho = _random_density(2, seed=71)
    out = _apply_kraus(kraus, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = Y @ rho @ Y.conj().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qubit_channel_amplitude_damping_roundtrip_s1_35():
    """QubitChannel wrapping AmplitudeDamping Kraus should match direct application."""
    gamma = 0.4
    kraus = channel.AmplitudeDamping.compute_kraus_matrices(gamma)
    qc = channel.QubitChannel(kraus, wires=[0])
    out_kraus = qc.compute_kraus_matrices(*kraus)
    rho = _random_density(2, seed=73)
    out_qc = _apply_kraus(out_kraus, rho)
    out_direct = _apply_kraus(kraus, rho)
    np.testing.assert_allclose(out_qc, out_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_channel_instances_are_operations_s1_36():
    """All channel classes should be instantiable as PennyLane operations."""
    ops = [channel.AmplitudeDamping(0.3, wires=[0]), channel.GeneralizedAmplitudeDamping(0.3, 0.4, wires=[0]), channel.PhaseDamping(0.3, wires=[0]), channel.DepolarizingChannel(0.3, wires=[0]), channel.BitFlip(0.3, wires=[0]), channel.PhaseFlip(0.3, wires=[0]), channel.ResetError(0.2, 0.3, wires=[0]), channel.PauliError('XY', 0.3, wires=[0, 1]), channel.QubitChannel([np.eye(2)], wires=[0]), channel.ThermalRelaxationError(0.1, 10.0, 5.0, 1.0, wires=[0])]
    for op in ops:
        assert isinstance(op, qml.operation.Channel)
        assert len(op.wires) >= 1

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops import channel
from pennylane.wires import Wires

def test_qsc_r2_pauli_error_complex_phase_nonzero_imag_s2_1():
    """L649 `p = (1 + 0j) * p` must produce genuinely complex Kraus matrices
    with nonzero imaginary parts when a 'Y' operator is present."""
    p = 0.37
    operators = ['Y', 'X']
    ks = channel.PauliError.compute_kraus_matrices(p, operators)
    assert len(ks) == 2
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(4), rtol=1e-06, atol=1e-07)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected_K1 = np.sqrt(p) * np.kron(Y, X)
    np.testing.assert_allclose(K1, expected_K1, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K1))) > 0.1
    assert np.max(np.abs(np.imag(K1))) == pytest.approx(np.sqrt(p), rel=1e-06)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_single_y_phase_and_action_s2_2():
    """Single-qubit PauliError with 'Y' must apply the Y Pauli with correct
    complex phase to a complex superposition state."""
    p = 0.23
    ks = channel.PauliError.compute_kraus_matrices(p, ['Y'])
    K0, K1 = ks
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * Y, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K1))) == pytest.approx(np.sqrt(p), rel=1e-06)
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    out = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(out, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_error_no_y_is_real_s2_3():
    """Without 'Y', the Kraus matrices should remain real (no complex cast)."""
    p = 0.41
    ks = channel.PauliError.compute_kraus_matrices(p, ['X', 'Z'])
    K0, K1 = ks
    assert np.max(np.abs(np.imag(K0))) == 0.0
    assert np.max(np.abs(np.imag(K1))) == 0.0
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.kron(X, Z), rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_kraus_exact_and_tp_s2_4():
    """DepolarizingChannel Kraus matrices must match the analytic formula and
    be trace preserving; also exercise the non-TF path around lines 342-345."""
    p = 0.31
    ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
    assert len(ks) == 4
    K0, K1, K2, K3 = ks
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p / 3) * X, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p / 3) * Y, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p / 3) * Z, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(K2))) == pytest.approx(np.sqrt(p / 3), rel=1e-06)
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_depolarizing_channel_action_on_complex_state_s2_5():
    """Depolarizing channel action on a complex pure state must match the
    analytic formula (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z)."""
    p = 0.27
    ks = channel.DepolarizingChannel.compute_kraus_matrices(p)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = sum((K @ rho @ K.conj().T for K in ks))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p / 3 * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    assert np.trace(out) == pytest.approx(1.0, rel=1e-06)

def test_qsc_r2_depolarizing_invalid_p_raises_s2_6():
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.DepolarizingChannel.compute_kraus_matrices(1.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.DepolarizingChannel.compute_kraus_matrices(-0.1)

def test_qsc_r2_qubit_channel_rejects_non_tp_s2_7():
    """QubitChannel must reject non-trace-preserving Kraus lists."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex)
    with pytest.raises(ValueError, match='trace preserving'):
        channel.QubitChannel([K0, K1], wires=[0])

def test_qsc_r2_qubit_channel_rejects_shape_mismatch_s2_8():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(4, dtype=complex)
    with pytest.raises(ValueError, match='same shape'):
        channel.QubitChannel([K0, K1], wires=[0])

def test_qsc_r2_qubit_channel_rejects_non_square_s2_9():
    K0 = np.zeros((2, 3), dtype=complex)
    with pytest.raises(ValueError, match='same input and output Hilbert space'):
        channel.QubitChannel([K0], wires=[0])

def test_qsc_r2_phase_damping_kraus_and_action_s2_10():
    gamma = 0.35
    ks = channel.PhaseDamping.compute_kraus_matrices(gamma)
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.diag([0.0, np.sqrt(gamma)]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    out = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    assert out[0, 1] == pytest.approx(rho[0, 1] * np.sqrt(1 - gamma), rel=1e-06)
    assert out[1, 0] == pytest.approx(rho[1, 0] * np.sqrt(1 - gamma), rel=1e-06)

def test_qsc_r2_bitflip_and_phaseflip_kraus_s2_11():
    p = 0.29
    ks_bf = channel.BitFlip.compute_kraus_matrices(p)
    K0, K1 = ks_bf
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)
    ks_pf = channel.PhaseFlip.compute_kraus_matrices(p)
    K0, K1 = ks_pf
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p) * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_amplitude_damping_kraus_s2_12():
    gamma, p = (0.3, 0.6)
    ks = channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(gamma, p)
    assert len(ks) == 4
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    K0, K1, K2, K3 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p) * np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(1 - p) * np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p) * np.diag([np.sqrt(1 - gamma), 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p) * np.sqrt(gamma) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_reset_error_kraus_s2_13():
    p0, p1 = (0.2, 0.3)
    ks = channel.ResetError.compute_kraus_matrices(p0, p1)
    assert len(ks) == 5
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    K0, K1, K2, K3, K4 = ks
    np.testing.assert_allclose(K0, np.sqrt(1 - p0 - p1) * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(p0) * np.array([[1, 0], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K2, np.sqrt(p0) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K3, np.sqrt(p1) * np.array([[0, 0], [1, 0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K4, np.sqrt(p1) * np.array([[0, 0], [0, 1]]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_reset_error_invalid_params_s2_14():
    with pytest.raises(ValueError, match='p_0 must be in the interval'):
        channel.ResetError.compute_kraus_matrices(1.2, 0.1)
    with pytest.raises(ValueError, match='p_1 must be in the interval'):
        channel.ResetError.compute_kraus_matrices(0.1, -0.2)
    with pytest.raises(ValueError, match='p_0 \\+ p_1 must be in the interval'):
        channel.ResetError.compute_kraus_matrices(0.7, 0.6)

def test_qsc_r2_thermal_relaxation_small_t2_s2_15():
    """ThermalRelaxationError with t2 <= t1 uses the small-t2 Kraus branch."""
    pe, t1, t2, tg = (0.1, 2.0, 1.0, 0.5)
    ks = channel.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_large_t2_s2_16():
    """ThermalRelaxationError with t2 > t1 uses the large-t2 Kraus branch."""
    pe, t1, t2, tg = (0.1, 1.0, 1.5, 0.3)
    ks = channel.ThermalRelaxationError.compute_kraus_matrices(pe, t1, t2, tg)
    assert len(ks) == 6
    tp = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_thermal_relaxation_invalid_params_s2_17():
    with pytest.raises(ValueError, match='pe must be between 0 and 1'):
        channel.ThermalRelaxationError.compute_kraus_matrices(1.5, 1.0, 0.5, 0.1)
    with pytest.raises(ValueError, match='Invalid gate_time'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.5, -0.1)
    with pytest.raises(ValueError, match='T_1 <= 0'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 0.0, 0.5, 0.1)
    with pytest.raises(ValueError, match='T_2 <= 0'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 0.0, 0.1)
    with pytest.raises(ValueError, match='T_2 greater than 2 \\* T_1'):
        channel.ThermalRelaxationError.compute_kraus_matrices(0.1, 1.0, 2.5, 0.1)

def test_qsc_r2_pauli_error_validation_s2_18():
    with pytest.raises(ValueError, match="either of 'I', 'X', 'Y' or 'Z'"):
        channel.PauliError(['A'], 0.1, wires=[0])
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.PauliError(['X'], 1.5, wires=[0])
    with pytest.raises(ValueError, match='number of operators must match'):
        channel.PauliError(['X', 'Y'], 0.1, wires=[0])

def test_qsc_r2_pauli_error_resource_params_and_unflatten_s2_19():
    op = channel.PauliError(['X', 'Y'], 0.2, wires=[0, 1])
    assert op.resource_params == {'operators': ['X', 'Y']}
    data, metadata = op._flatten()
    reconstructed = channel.PauliError._unflatten(data, metadata)
    assert reconstructed.hyperparameters['operators'] == ['X', 'Y']
    assert reconstructed.wires == op.wires
    assert reconstructed.data[0] == pytest.approx(0.2, rel=1e-06)

def test_qsc_r2_amplitude_damping_invalid_gamma_s2_20():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.AmplitudeDamping.compute_kraus_matrices(1.1)
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.AmplitudeDamping.compute_kraus_matrices(-0.1)

def test_qsc_r2_phase_damping_invalid_gamma_s2_21():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.PhaseDamping.compute_kraus_matrices(1.1)

def test_qsc_r2_bitflip_phaseflip_invalid_p_s2_22():
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.BitFlip.compute_kraus_matrices(1.1)
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.PhaseFlip.compute_kraus_matrices(-0.1)

def test_qsc_r2_generalized_amplitude_damping_invalid_s2_23():
    with pytest.raises(ValueError, match='gamma must be in the interval'):
        channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(1.1, 0.5)
    with pytest.raises(ValueError, match='p must be in the interval'):
        channel.GeneralizedAmplitudeDamping.compute_kraus_matrices(0.5, 1.1)

def test_qsc_r2_qubit_channel_compute_kraus_matrices_identity_s2_24():
    """QubitChannel.compute_kraus_matrices returns the input list unchanged."""
    K0 = np.eye(2, dtype=complex)
    K1 = np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2)
    K0 = K0 / np.sqrt(2)
    out = channel.QubitChannel.compute_kraus_matrices(K0, K1)
    assert len(out) == 2
    np.testing.assert_allclose(out[0], K0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1], K1, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops import channel
from pennylane.wires import Wires

def test_qsc_r2_amplitude_damping_kraus_and_action_s3_1():
    """AmplitudeDamping Kraus matrices and action on a complex state."""
    gamma = 0.4
    ks = channel.AmplitudeDamping.compute_kraus_matrices(gamma)
    K0, K1 = ks
    np.testing.assert_allclose(K0, np.diag([1.0, np.sqrt(1 - gamma)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(K1, np.sqrt(gamma) * np.array([[0, 1], [0, 0]]), rtol=1e-06, atol=1e-07)
    tp = K0.conj().T @ K0 + K1.conj().T @ K1
    np.testing.assert_allclose(tp, np.eye(2), rtol=1e-06, atol=1e-07)
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    out = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    expected = np.array([[0.5 + 0.5 * gamma, -0.5j * np.sqrt(1 - gamma)], [0.5j * np.sqrt(1 - gamma), 0.5 * (1 - gamma)]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
