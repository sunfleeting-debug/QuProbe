# === Segment 0 ===
import numpy as np
import pytest
import cirq

from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import (
    quantum_shannon_decomposition,
    _recursive_decomposition,
    _single_qubit_decomposition,
    _msb_demuxer,
    _multiplexed_cossin,
    _global_phase_difference,
    _nth_gray,
    _TwoQubitGate,
)


def _circuit_unitary(qubits, operations):
    return cirq.Circuit(operations).unitary(qubit_order=qubits)


class TestNthGray:
    @pytest.mark.parametrize(
        "n,expected", [(0, 0), (1, 1), (2, 3), (3, 2), (4, 6), (5, 7), (6, 5), (7, 4)]
    )
    def test_values(self, n, expected):
        assert _nth_gray(n) == expected

    def test_consecutive_differ_by_one_bit(self):
        for n in range(32):
            assert bin(_nth_gray(n) ^ _nth_gray(n + 1)).count("1") == 1


class TestTwoQubitGate:
    def test_attrs_fields(self):
        m = np.eye(4)
        g = _TwoQubitGate(location=3, matrix=m)
        assert g.location == 3
        assert g.matrix is m

    def test_field_mutation(self):
        g = _TwoQubitGate(1, np.eye(2))
        g.matrix = np.zeros((2, 2))
        assert np.array_equal(g.matrix, np.zeros((2, 2)))


class TestValidation:
    def test_non_unitary_raises(self):
        q = cirq.LineQubit.range(2)
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition(q, np.ones((4, 4))))

    def test_non_matrix_dimension_raises(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(6, k=1)
        u[-1, 0] = 1
        assert cirq.is_unitary(u)
        with pytest.raises(ValueError, match="2\\^n"):
            list(quantum_shannon_decomposition(q, u))

    def test_non_square_raises(self):
        q = cirq.LineQubit.range(2)
        with pytest.raises(ValueError):
            list(quantum_shannon_decomposition(q, np.eye(4)[:2]))

    def test_recursive_rejects_non_power_of_two(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(6, k=1)
        u[-1, 0] = 1
        with pytest.raises(ValueError, match="2\\^n"):
            list(_recursive_decomposition(q, u))

    @pytest.mark.parametrize("size", [1, 2])
    def test_recursive_rejects_small(self, size):
        q = cirq.LineQubit.range(2)
        u = np.eye(size, dtype=complex)
        with pytest.raises(ValueError, match="at least 4"):
            list(_recursive_decomposition(q, u))

    def test_recursive_size_four_yields_matrix_gate(self):
        q = cirq.LineQubit.range(2)
        u = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=complex)
        ops = list(_recursive_decomposition(q, u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.MatrixGate)
        assert np.allclose(cirq.unitary(ops[0]), u)


class TestSingleQubitDecomposition:
    def _check(self, u, q=None):
        q = q or cirq.LineQubit(0)
        ops = list(_single_qubit_decomposition(q, np.asarray(u, dtype=complex)))
        uc = _circuit_unitary([q], ops)
        assert np.allclose(uc, u, atol=1e-8)
        return ops

    def test_identity(self):
        ops = self._check(np.eye(2))
        assert ops == []

    def test_global_phase(self):
        u = np.exp(1j * 0.7) * np.eye(2)
        ops = self._check(u)
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)

    def test_general_single_qubit_random(self):
        rng = np.random.RandomState(1234)
        for _ in range(10):
            u = cirq.testing.random_unitary(2, random_state=rng)
            self._check(u)

    def test_zero_top_left_and_phase_alt(self):
        u = cirq.unitary(cirq.X)
        self._check(u)

    def test_all_standard_gates(self):
        for g in [cirq.H, cirq.X, cirq.Y, cirq.Z, cirq.S, cirq.T]:
            self._check(cirq.unitary(g))

    def test_y_rotation_branch(self):
        u = cirq.unitary(cirq.ry(0.3))
        ops = self._check(u)
        assert len(ops) >= 1
        assert all(isinstance(o.gate, (cirq.YPowGate, cirq.ZPowGate)) for o in ops)

    def test_z_rotation_branch(self):
        u = cirq.unitary(cirq.rz(0.3))
        ops = self._check(u)
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.ZPowGate)

    def test_phase_invariance(self):
        # Adding a global phase must not change the target unitary's up-to-phase reconstruction
        u = cirq.testing.random_unitary(2, random_state=np.random.RandomState(3))
        q = cirq.LineQubit(0)
        for phase in [0.0, 0.5, np.pi]:
            ops = list(_single_qubit_decomposition(q, np.exp(1j * phase) * u))
            assert np.allclose(_circuit_unitary([q], ops), np.exp(1j * phase) * u, atol=1e-8)


class TestMultiplexedCossin:
    def test_ry_multiplexed_two_angles_gray(self):
        q = cirq.LineQubit.range(2)
        angles = [0.1, 0.2]
        ops = list(_multiplexed_cossin(q, angles, cirq.ry))
        assert len(ops) > 0
        assert all(isinstance(o.gate, (cirq.YPowGate, cirq.CZPowGate)) for o in ops)
        # the last gate must not be a CZ (merged in the caller for ry)
        assert not isinstance(ops[-1].gate, cirq.CZPowGate)

    def test_rz_multiplexed_two_angles(self):
        q = cirq.LineQubit.range(2)
        angles = [0.1, 0.2]
        ops = list(_multiplexed_cossin(q, angles, cirq.rz))
        assert all(isinstance(o.gate, (cirq.ZPowGate, cirq.CXPowGate)) for o in ops)
        # Rz emits a final CNOT
        assert isinstance(ops[-1].gate, cirq.CXPowGate)

    def test_zero_angles_only_cnot(self):
        q = cirq.LineQubit.range(2)
        ops = list(_multiplexed_cossin(q, [0.0, 0.0], cirq.rz))
        assert all(isinstance(o.gate, cirq.CXPowGate) for o in ops)
        assert len(ops) == 2

    def test_zero_angles_ry_skips_last_cz(self):
        q = cirq.LineQubit.range(2)
        ops = list(_multiplexed_cossin(q, [0.0, 0.0], cirq.ry))
        # Only the single intermediate CZ is emitted; the final CZ would be merged.
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.CZPowGate)

    def test_single_angle(self):
        q = cirq.LineQubit.range(2)
        ops = list(_multiplexed_cossin(q, [0.5], cirq.ry))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.YPowGate)
        assert np.allclose(cirq.unitary(ops[0]), cirq.unitary(cirq.ry(1.0)), atol=1e-9)

    def test_one_qubit_sequence_raises(self):
        # Expects a sequence of qubits; a bare qubit is not subscriptable.
        with pytest.raises(TypeError):
            list(_multiplexed_cossin(cirq.LineQubit(0), [0.5], cirq.ry))

    def test_multiplexed_ry_each_block_is_y_rotation(self):
        rng = np.random.RandomState(5)
        angles = list(rng.uniform(-np.pi, np.pi, size=4))
        q = cirq.LineQubit.range(3)
        ops = list(_multiplexed_cossin(q, angles, cirq.ry))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        for k in range(4):
            block = uc[np.ix_([k, k + 4], [k, k + 4])]
            # Each controlled block is a valid rotation-like 2x2 unitary.
            assert np.allclose(block.conj().T @ block, np.eye(2), atol=1e-9)
            assert np.isclose(abs(block[0, 0]), abs(block[1, 1]), atol=1e-9)
            assert np.isclose(abs(block[0, 1]), abs(block[1, 0]), atol=1e-9)
            assert np.isclose(abs(block[0, 0]), abs(np.cos(angles[k])), atol=1e-9)
            assert np.isclose(abs(block[0, 1]), abs(np.sin(angles[k])), atol=1e-9)

    def test_multiplexed_rz_each_block_is_z_rotation(self):
        rng = np.random.RandomState(6)
        angles = list(rng.uniform(-np.pi, np.pi, size=4))
        q = cirq.LineQubit.range(3)
        ops = list(_multiplexed_cossin(q, angles, cirq.rz))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        for k in range(4):
            block = uc[np.ix_([k, k + 4], [k, k + 4])]
            # Blocks for multiplexed Rz are diagonal with conjugate phases.
            assert np.allclose(block, np.diag([np.exp(-1j * angles[k]), np.exp(1j * angles[k])]), atol=1e-9)


class TestMsbDemuxer:
    def test_two_qubit_input_is_rejected(self):
        # _msb_demuxer recurses into half-size blocks, so it needs at least 3 qubits.
        q = cirq.LineQubit.range(2)
        with pytest.raises(ValueError, match="at least 4"):
            list(_msb_demuxer(q, np.eye(2), np.eye(2)))

    def test_identity_quadrants(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(4, dtype=complex)
        ops = list(_msb_demuxer(q, u, u))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        assert np.allclose(uc, np.eye(8, dtype=complex), atol=1e-8)

    def test_random_quads(self):
        rng = np.random.RandomState(42)
        q = cirq.LineQubit.range(3)
        u1 = cirq.testing.random_unitary(4, random_state=rng)
        u2 = cirq.testing.random_unitary(4, random_state=rng)
        ops = list(_msb_demuxer(q, u1, u2))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        expected = np.zeros((8, 8), dtype=complex)
        expected[:4, :4] = u1
        expected[4:, 4:] = u2
        assert np.allclose(uc, expected, atol=1e-8)

    def test_hermitian_branch(self):
        q = cirq.LineQubit.range(3)
        u1 = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
        u2 = np.eye(4, dtype=complex)
        assert cirq.is_hermitian(u1 @ u2.conj().T)
        ops = list(_msb_demuxer(q, u1, u2))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        expected = np.zeros((8, 8), dtype=complex)
        expected[:4, :4] = u1
        expected[4:, 4:] = u2
        assert np.allclose(uc, expected, atol=1e-8)

    def test_non_hermitian_branch(self):
        q = cirq.LineQubit.range(3)
        u1 = np.kron(cirq.unitary(cirq.S), cirq.unitary(cirq.T))
        u2 = np.kron(cirq.unitary(cirq.T), cirq.unitary(cirq.S))
        # ensure u1 @ u2^dagger is non-hermitian to hit the eig branch
        assert not cirq.is_hermitian(u1 @ u2.conj().T)
        ops = list(_msb_demuxer(q, u1, u2))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        expected = np.zeros((8, 8), dtype=complex)
        expected[:4, :4] = u1
        expected[4:, 4:] = u2
        assert np.allclose(uc, expected, atol=1e-8)

    def test_repeated_eigenvalues_non_hermitian(self):
        # u1 @ u2^dagger = I is hermitian, but pick degenerate non-hermitian-like
        q = cirq.LineQubit.range(3)
        u1 = np.eye(4, dtype=complex)
        u2 = np.diag([1, -1, 1j, -1j])
        ops = list(_msb_demuxer(q, u1, u2))
        uc = cirq.Circuit(ops).unitary(qubit_order=q)
        expected = np.zeros((8, 8), dtype=complex)
        expected[:4, :4] = u1
        expected[4:, 4:] = u2
        assert np.allclose(uc, expected, atol=1e-8)


class TestGlobalPhaseDifference:
    def test_equal(self):
        q = cirq.LineQubit(0)
        val = _global_phase_difference(np.eye(2), [cirq.I(q)])
        assert np.isclose(val, 0, atol=1e-8)

    def test_known_phase(self):
        q = cirq.LineQubit(0)
        u = np.exp(1j * 0.5) * np.eye(2)
        val = _global_phase_difference(u, [cirq.I(q)])
        assert np.isclose(val, 0.5, atol=1e-8)

    def test_negative_phase(self):
        q = cirq.LineQubit(0)
        u = np.exp(-1j * 1.2) * np.eye(2)
        val = _global_phase_difference(u, [cirq.I(q)])
        assert np.isclose(val, -1.2, atol=1e-8)


class TestFullDecomposition:
    def test_single_qubit_public(self):
        q = cirq.LineQubit(0)
        u = cirq.testing.random_unitary(2, random_state=np.random.RandomState(0))
        ops = list(quantum_shannon_decomposition([q], u))
        assert np.allclose(_circuit_unitary([q], ops), u, atol=1e-7)

    def test_two_qubit_identity_preserves_global_phase(self):
        q = cirq.LineQubit.range(2)
        u = np.exp(0.3j) * np.eye(4)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-7)

    def test_two_qubit_random(self):
        rng = np.random.RandomState(7)
        q = cirq.LineQubit.range(2)
        u = cirq.testing.random_unitary(4, random_state=rng)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_two_qubit_swap(self):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(cirq.SWAP)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-7)

    def test_three_qubit_random(self):
        rng = np.random.RandomState(11)
        q = cirq.LineQubit.range(3)
        u = cirq.testing.random_unitary(8, random_state=rng)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_three_qubit_identity(self):
        q = cirq.LineQubit.range(3)
        u = np.eye(8)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-7)

    def test_three_qubit_cz_gate(self):
        q = cirq.LineQubit.range(3)
        big = np.kron(np.eye(2), cirq.unitary(cirq.CZ))
        ops = list(quantum_shannon_decomposition(q, big))
        assert np.allclose(_circuit_unitary(q, ops), big, atol=1e-7)

    def test_four_qubit_permutation(self):
        q = cirq.LineQubit.range(4)
        u = np.roll(np.eye(16), 1, axis=0)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_gate_types_used(self):
        rng = np.random.RandomState(21)
        q = cirq.LineQubit.range(3)
        u = cirq.testing.random_unitary(8, random_state=rng)
        ops = list(quantum_shannon_decomposition(q, u))
        allowed = (
            cirq.YPowGate,
            cirq.ZPowGate,
            cirq.CZPowGate,
            cirq.CXPowGate,
            cirq.GlobalPhaseGate,
            cirq.PhasedXZGate,
            cirq.PhasedXPowGate,
            cirq.Ry,
            cirq.Rz,
        )
        assert all(isinstance(o.gate, allowed) for o in ops)
        # gates are only on the given qubits and are 1- or 2-qubit
        for o in ops:
            assert set(o.qubits) <= set(q)
            assert cirq.num_qubits(o) <= 2

    def test_shape_error_four_qubit_bad_unitary(self):
        q = cirq.LineQubit.range(4)
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition(q, np.zeros((16, 16))))

    def test_non_contiguous_qubits(self):
        q = [cirq.GridQubit(0, 0), cirq.GridQubit(1, 2)]
        u = cirq.testing.random_unitary(4, random_state=np.random.RandomState(1))
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_atol_parameter_strictness(self):
        # A non-unitary matrix within tolerance is accepted when atol is loose
        q = cirq.LineQubit(0)
        u = np.eye(2) + 1e-6
        ops = list(quantum_shannon_decomposition([q], u, atol=1e-4))
        assert len(ops) >= 0


class TestAdditionalInvariants:
    def test_global_phase_preserved_for_random_three_qubit(self):
        rng = np.random.RandomState(99)
        q = cirq.LineQubit.range(3)
        u = np.exp(1j * 1.1) * cirq.testing.random_unitary(8, random_state=rng)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_global_phase_preserved_for_random_two_qubit(self):
        rng = np.random.RandomState(77)
        q = cirq.LineQubit.range(2)
        u = np.exp(-1j * 0.9) * cirq.testing.random_unitary(4, random_state=rng)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_qubit_order_matters(self):
        rng = np.random.RandomState(123)
        u = cirq.testing.random_unitary(4, random_state=rng)
        q = cirq.LineQubit.range(2)
        flipped = [q[1], q[0]]
        ops = list(quantum_shannon_decomposition(flipped, u))
        assert np.allclose(_circuit_unitary(flipped, ops), u, atol=1e-6)
        # Unitaries in the canonical order are generally different unless u is symmetric.
        assert not np.allclose(_circuit_unitary(q, ops), u, atol=1e-6)

    def test_tight_atol_rejects_slightly_non_unitary(self):
        q = cirq.LineQubit(0)
        u = np.eye(2) + 1e-6
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition([q], u, atol=1e-9))

    def test_global_phase_difference_four_by_four(self):
        q = cirq.LineQubit.range(2)
        u = np.exp(1j * 0.4) * cirq.unitary(cirq.CZ)
        # CZ itself has no global phase relative to itself, so compare with CZ ops
        val = _global_phase_difference(u, [cirq.CZ(*q)])
        assert np.isclose(np.angle(np.exp(1j * 0.4)), val, atol=1e-8)

    def test_decomposition_composes_with_identity(self):
        # Decompositions of U and U^dagger should cancel when concatenated.
        rng = np.random.RandomState(55)
        q = cirq.LineQubit.range(3)
        u = cirq.testing.random_unitary(8, random_state=rng)
        ops = list(quantum_shannon_decomposition(q, u)) + list(
            quantum_shannon_decomposition(q, u.conj().T)
        )
        assert np.allclose(_circuit_unitary(q, ops), np.eye(8), atol=1e-6)

    def test_deterministic_repeat(self):
        q = cirq.LineQubit.range(3)
        u = cirq.testing.random_unitary(8, random_state=np.random.RandomState(8))
        ops1 = list(quantum_shannon_decomposition(q, u))
        ops2 = list(quantum_shannon_decomposition(q, u))
        assert len(ops1) == len(ops2)
        for a, b in zip(ops1, ops2):
            assert a == b

    def test_global_phase_gate_present_for_phase_shifted_identity(self):
        q = cirq.LineQubit.range(2)
        u = np.exp(1j * 0.8) * np.eye(4)
        ops = list(quantum_shannon_decomposition(q, u))
        assert any(isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops)


class TestMoreEdgeCases:
    def test_too_few_qubits_for_matrix_size_raises(self):
        q = [cirq.LineQubit(0)]
        with pytest.raises(ValueError, match="qubits"):
            list(quantum_shannon_decomposition(q, np.eye(4)))

    def test_returns_lazy_iterable(self):
        q = cirq.LineQubit.range(2)
        result = quantum_shannon_decomposition(q, np.eye(4))
        assert hasattr(result, "__iter__") and hasattr(result, "__next__")
        ops = list(result)
        assert isinstance(ops, list)

    def test_global_phase_only_two_qubit_decomp(self):
        q = cirq.LineQubit.range(2)
        # Global phase times identity on two qubits goes through the 2-qubit branch.
        u = np.exp(1j * 2.0) * np.eye(4)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-7)
        assert any(isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops)

    def test_pure_global_phase_single_qubit(self):
        q = cirq.LineQubit(0)
        u = np.exp(1j * np.pi) * np.eye(2)
        ops = list(quantum_shannon_decomposition([q], u))
        assert np.allclose(_circuit_unitary([q], ops), u, atol=1e-8)
        assert any(isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops)

    def test_two_qubit_controlled_phase_matrix(self):
        q = cirq.LineQubit.range(2)
        u = np.diag([1, 1, 1, np.exp(1j * 0.7)]).astype(complex)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(q, ops), u, atol=1e-7)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _single_qubit_decomposition, _msb_demuxer, _multiplexed_cossin, _global_phase_difference, _nth_gray, _TwoQubitGate

def _random_unitary(dim: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _circuit_unitary_s1(ops_list, qubits):
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_close(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    """Compare unitaries up to global phase."""
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def test_qsc_r1_msb_demuxer_nonhermitian_distinct_eigenvalues_s1_1():
    """Non-Hermitian u with distinct complex eigenvalues exercises the eig branch
    and the normalization at L313 with non-trivial complex V columns."""
    rng = np.random.default_rng(11)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    u1 = q * ph
    u2 = _random_unitary(4, seed=13)
    u = u1 @ u2.conj().T
    assert not np.allclose(u, u.conj().T, atol=1e-06)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    circuit = cirq.Circuit(ops_list)
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = cirq.unitary(circuit)
    _assert_unitary_close(expected, actual, atol=1e-05)

def test_qsc_r1_nth_gray_values_s1_2():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, g in enumerate(expected):
        assert _nth_gray(n) == g
    for n in range(15):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_qsc_r1_single_qubit_decomposition_generic_complex_s1_3():
    """Generic complex single-qubit unitary with non-zero imaginary parts."""
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed=21)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_qubit_decomposition_zero_top_left_s1_4():
    """Exercise the branch where |u[0,0]| < 1e-9 (global phase from u[1,0])."""
    q = cirq.LineQubit(0)
    u = np.array([[0.0, np.exp(1j * 0.3)], [np.exp(1j * 0.7), 0.0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_global_phase_difference_s1_5():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=31)
    phase = 0.42
    ops_list = [cirq.MatrixGate(u * np.exp(1j * phase)).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff), np.exp(-1j * phase), rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_2q_s1_6():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=41)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_recursive_decomposition_3q_s1_7():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=43)
    ops_list = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_close(u, actual, atol=1e-05)

def test_qsc_r1_recursive_decomposition_invalid_shapes_s1_8():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        list(_recursive_decomposition(qubits, np.eye(3)))
    with pytest.raises(ValueError):
        list(_recursive_decomposition(qubits, np.eye(2)))

def test_qsc_r1_qsd_1q_s1_9():
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed=51)
    ops_list = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qsd_2q_s1_10():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=53)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_close(u, actual, atol=1e-05)

def test_qsc_r1_qsd_3q_s1_11():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=55)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    _assert_unitary_close(u, actual, atol=1e-05)

def test_qsc_r1_qsd_invalid_inputs_s1_12():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(qubits, np.array([[1, 0], [0, 2]], dtype=complex)))
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(qubits, np.eye(3, dtype=complex)))

def test_qsc_r1_qsd_preserves_global_phase_s1_13():
    """Verify global phase is preserved (not just up to phase)."""
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=57)
    phase = np.exp(1j * 0.77)
    ops_list = list(quantum_shannon_decomposition(qubits, phase * u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, phase * u, rtol=1e-05, atol=1e-06)

def test_qsc_r1_two_qubit_gate_dataclass_s1_14():
    m = _random_unitary(4, seed=61)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    np.testing.assert_allclose(g.matrix, m)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _single_qubit_decomposition, _msb_demuxer, _multiplexed_cossin, _global_phase_difference, _nth_gray, _TwoQubitGate

def _random_unitary_s2(dim: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _circuit_unitary_s2(ops_iter) -> np.ndarray:
    ops_list = list(ops_iter)
    qubits = sorted({q for op in ops_list for q in op.qubits})
    if not qubits:
        return np.array([[1.0 + 0j]])
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_equal_up_to_phase(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    assert u.shape == v.shape
    overlap = np.trace(u.conj().T @ v) / u.shape[0]
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=atol)

def test_qsc_r2_msb_demuxer_non_hermitian_degenerate_eigenvalue_branch_s2_1():
    """AIC-COLLAPSED L312: exercise non-Hermitian u with repeated eigenvalues and complex V."""
    theta = np.pi / 4
    u = np.exp(1j * theta) * np.eye(4, dtype=complex)
    u1 = u.copy()
    u2 = np.eye(4, dtype=complex)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(expected, actual, atol=1e-05)

def test_qsc_r2_msb_demuxer_non_hermitian_generic_complex_s2_2():
    """Exercise non-Hermitian branch of _msb_demuxer with generic complex unitaries."""
    u1 = _random_unitary_s2(4, seed=7)
    u2 = _random_unitary_s2(4, seed=13)
    u = u1 @ u2.conj().T
    assert not np.allclose(u, u.conj().T, atol=1e-06)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(expected, actual, atol=1e-05)

def test_qsc_r2_msb_demuxer_hermitian_branch_s2_3():
    """Exercise Hermitian branch of _msb_demuxer."""
    u1 = _random_unitary_s2(4, seed=21)
    u2 = u1.copy()
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(expected, actual, atol=1e-05)

def test_qsc_r2_recursive_decomposition_4x4_s2_4():
    """_recursive_decomposition on 4x4 yields a single MatrixGate."""
    u = _random_unitary_s2(4, seed=3)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(_recursive_decomposition(qubits, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops_list[0]), u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recursive_decomposition_8x8_s2_5():
    """_recursive_decomposition on 8x8 produces a circuit matching u up to phase."""
    u = _random_unitary_s2(8, seed=5)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_recursive_decomposition(qubits, u))
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(u, actual, atol=1e-05)

def test_qsc_r2_recursive_decomposition_invalid_shapes_s2_6():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, np.eye(3)))
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, np.eye(2)))

def test_qsc_r2_nth_gray_sequence_s2_7():
    """_nth_gray produces the standard reflected Gray code."""
    expected = [0, 1, 3, 2, 6, 7, 5, 4]
    for i, e in enumerate(expected):
        assert _nth_gray(i) == e

def test_qsc_r2_single_qubit_decomposition_generic_s2_8():
    """_single_qubit_decomposition matches u up to global phase for generic complex u."""
    u = _random_unitary_s2(2, seed=11)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(u, actual, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_zero_00_entry_s2_9():
    """Exercise the branch where |u[0,0]| < 1e-9."""
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(u, actual, atol=1e-06)

def test_qsc_r2_single_qubit_decomposition_identity_s2_10():
    """Identity yields no operations (or only global phase)."""
    u = np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    if ops_list:
        actual = _circuit_unitary_s2(ops_list)
        _assert_unitary_equal_up_to_phase(u, actual, atol=1e-06)

def test_qsc_r2_global_phase_difference_s2_11():
    """_global_phase_difference returns the phase offset between u and ops."""
    u = _random_unitary_s2(4, seed=17)
    q0, q1 = cirq.LineQubit.range(2)
    phase = 0.37
    ops_list = [cirq.MatrixGate(np.exp(1j * phase) * u).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    expected = -phase
    delta = (diff - expected + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(delta, 0.0, atol=1e-06)

def test_qsc_r2_quantum_shannon_decomposition_1q_s2_12():
    """quantum_shannon_decomposition on 1 qubit matches u up to phase."""
    u = _random_unitary_s2(2, seed=23)
    q = cirq.LineQubit(0)
    ops_list = list(quantum_shannon_decomposition([q], u))
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(u, actual, atol=1e-06)

def test_qsc_r2_quantum_shannon_decomposition_2q_s2_13():
    """quantum_shannon_decomposition on 2 qubits matches u up to phase."""
    u = _random_unitary_s2(4, seed=29)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(u, actual, atol=1e-05)

def test_qsc_r2_quantum_shannon_decomposition_3q_s2_14():
    """quantum_shannon_decomposition on 3 qubits matches u up to phase."""
    u = _random_unitary_s2(8, seed=31)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(u, actual, atol=0.0001)

def test_qsc_r2_quantum_shannon_decomposition_invalid_unitary_s2_15():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, np.ones((4, 4))))

def test_qsc_r2_quantum_shannon_decomposition_invalid_shape_s2_16():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, np.eye(3)))

def test_qsc_r2_two_qubit_gate_attrs_s2_17():
    """_TwoQubitGate stores location and matrix."""
    m = np.eye(4, dtype=complex)
    g = _TwoQubitGate(location=2, matrix=m)
    assert g.location == 2
    np.testing.assert_allclose(g.matrix, m)

def test_qsc_r2_quantum_shannon_decomposition_preserves_global_phase_s2_18():
    """The decomposition preserves global phase (not just up to phase)."""
    u = _random_unitary_s2(4, seed=37)
    qubits = cirq.LineQubit.range(2)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    actual = _circuit_unitary_s2(ops_list)
    np.testing.assert_allclose(actual, u, rtol=1e-05, atol=1e-05)

def test_qsc_r2_quantum_shannon_decomposition_3q_preserves_global_phase_s2_19():
    """3-qubit decomposition preserves global phase."""
    u = _random_unitary_s2(8, seed=41)
    qubits = cirq.LineQubit.range(3)
    ops_list = list(quantum_shannon_decomposition(qubits, u))
    actual = _circuit_unitary_s2(ops_list)
    np.testing.assert_allclose(actual, u, rtol=0.0001, atol=0.0001)

def test_qsc_r2_msb_demuxer_phase_rich_input_s2_20():
    """Use phase-rich complex unitaries to exercise non-Hermitian eig branch."""
    rng = np.random.default_rng(101)
    z1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q1, r1 = np.linalg.qr(z1)
    u1 = q1 * (np.diag(r1) / np.abs(np.diag(r1)))
    z2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q2, r2 = np.linalg.qr(z2)
    u2 = q2 * (np.diag(r2) / np.abs(np.diag(r2)))
    qubits = cirq.LineQubit.range(3)
    ops_list = list(_msb_demuxer(qubits, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    actual = _circuit_unitary_s2(ops_list)
    _assert_unitary_equal_up_to_phase(expected, actual, atol=1e-05)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _single_qubit_decomposition, _msb_demuxer, _multiplexed_cossin, _global_phase_difference, _nth_gray, _TwoQubitGate

def _random_unitary_s3(dim: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _circuit_unitary_s3(ops_iter) -> np.ndarray:
    ops_list = list(ops_iter)
    qubits = sorted({q for op in ops_list for q in op.qubits})
    if not qubits:
        return np.array([[1.0 + 0j]])
    circuit = cirq.Circuit(ops_list)
    return cirq.unitary(circuit)

def _assert_unitary_equal_up_to_phase_s3(u: np.ndarray, v: np.ndarray, atol: float=1e-06):
    assert u.shape == v.shape
    overlap = np.trace(u.conj().T @ v) / u.shape[0]
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=atol)

def _multiplexed_cossin_expected(angles, gate_fn, n_qubits: int) -> np.ndarray:
    """Build the expected block-diagonal unitary for _multiplexed_cossin.

    The main qubit is qubits[0] (most significant in cirq's ordering), and the
    remaining n_qubits-1 qubits are controls.  For control value i, the gate
    gate_fn(angles[i]) acts on the main qubit.
    """
    dim = 1 << n_qubits
    expected = np.zeros((dim, dim), dtype=complex)
    for i, ang in enumerate(angles):
        r = cirq.unitary(gate_fn(ang))
        expected[2 * i:2 * i + 2, 2 * i:2 * i + 2] = r
    return expected

def test_qsc_r2_single_qubit_decomposition_global_phase_only_s3_1():
    """Pure global phase yields a global phase operation."""
    u = np.exp(1j * 0.7) * np.eye(2, dtype=complex)
    q = cirq.LineQubit(0)
    ops_list = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops_list)
    actual = cirq.unitary(circuit) if len(circuit) > 0 else np.eye(2, dtype=complex)
    if actual.shape == (1, 1):
        actual = actual[0, 0] * np.eye(2, dtype=complex)
    _assert_unitary_equal_up_to_phase_s3(u, actual, atol=1e-06)
