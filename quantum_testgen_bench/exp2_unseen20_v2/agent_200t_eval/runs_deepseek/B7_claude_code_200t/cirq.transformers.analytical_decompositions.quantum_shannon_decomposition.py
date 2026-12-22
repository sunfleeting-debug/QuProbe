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
