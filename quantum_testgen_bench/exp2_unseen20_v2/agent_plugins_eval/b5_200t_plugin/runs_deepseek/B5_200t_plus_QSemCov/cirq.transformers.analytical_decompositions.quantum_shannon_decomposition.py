# === Segment 0 ===
"""Unit tests for cirq.transformers.analytical_decompositions.quantum_shannon_decomposition."""

import importlib

import attrs
import numpy as np
import pytest

import cirq

# NOTE: `cirq.transformers.analytical_decompositions.quantum_shannon_decomposition` is
# shadowed by the function of the same name on the parent package, so we import the
# module object explicitly via importlib.
qsd = importlib.import_module(
    "cirq.transformers.analytical_decompositions.quantum_shannon_decomposition"
)

quantum_shannon_decomposition = qsd.quantum_shannon_decomposition


def _random_unitary(dim: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(dim, random_state=np.random.RandomState(seed))


def _circuit_unitary(ops, qubits) -> np.ndarray:
    return cirq.Circuit(ops).unitary(qubit_order=qubits)


# ---------------------------------------------------------------------------
# _nth_gray
# ---------------------------------------------------------------------------


class TestNthGray:
    def test_known_values(self):
        assert [qsd._nth_gray(i) for i in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]

    def test_is_bijection_and_adjacent_differ_by_one_bit(self):
        n = 64
        codes = [qsd._nth_gray(i) for i in range(n)]
        assert sorted(codes) == list(range(n))
        for a, b in zip(codes, codes[1:]):
            assert bin(a ^ b).count("1") == 1

    def test_zero(self):
        assert qsd._nth_gray(0) == 0


# ---------------------------------------------------------------------------
# _TwoQubitGate
# ---------------------------------------------------------------------------


class TestTwoQubitGate:
    def test_attrs_fields_and_equality(self):
        m = np.eye(4)
        g = qsd._TwoQubitGate(location=3, matrix=m)
        assert g.location == 3
        assert g.matrix is m
        assert attrs.has(qsd._TwoQubitGate)
        # attrs-generated __eq__ compares fields directly; with numpy arrays the
        # resulting comparison is element-wise, so reduce it explicitly.
        same = g == qsd._TwoQubitGate(location=3, matrix=m)
        assert np.all(same)
        assert g != qsd._TwoQubitGate(location=4, matrix=m)

    def test_matrix_is_mutable(self):
        g = qsd._TwoQubitGate(location=0, matrix=np.eye(4))
        g.matrix = 2 * np.eye(4)
        assert np.allclose(g.matrix, 2 * np.eye(4))


# ---------------------------------------------------------------------------
# _global_phase_difference
# ---------------------------------------------------------------------------


class TestGlobalPhaseDifference:
    def test_identical_operations_have_zero_phase_difference(self):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(cirq.X)
        assert qsd._global_phase_difference(u, [cirq.X(q[0])]) == pytest.approx(0.0)

    def test_detects_global_phase(self):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(cirq.X)
        assert qsd._global_phase_difference(1j * u, [cirq.X(q[0])]) == pytest.approx(np.pi / 2)
        assert qsd._global_phase_difference(-u, [cirq.X(q[0])]) == pytest.approx(-np.pi)

    def test_empty_operations_list_compares_against_identity(self):
        # argmax(|u|) picks the first maximal entry, i.e. (0, 0).
        u = np.diag([1j, 1.0])
        assert qsd._global_phase_difference(u, []) == pytest.approx(np.pi / 2)
        assert qsd._global_phase_difference(np.eye(2), []) == pytest.approx(0.0)

    def test_uses_largest_magnitude_entry(self):
        q = cirq.LineQubit.range(2)
        # argmax(|u|) is at (0, 1) for the X matrix.
        u = np.array([[0, 1], [1, 0]], dtype=complex)
        assert qsd._global_phase_difference(u, [cirq.X(q[0])]) == pytest.approx(0.0)
        assert qsd._global_phase_difference(1j * u, [cirq.X(q[0])]) == pytest.approx(np.pi / 2)


# ---------------------------------------------------------------------------
# _single_qubit_decomposition
# ---------------------------------------------------------------------------


class TestSingleQubitDecomposition:
    @pytest.mark.parametrize(
        "gate",
        [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T, cirq.I],
    )
    def test_named_single_qubit_gates(self, gate):
        q = cirq.LineQubit.range(2)
        u = cirq.unitary(gate)
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert all(set(o.qubits) == {q[0]} for o in ops)
        uc = _circuit_unitary(ops, [q[0]]) if ops else np.eye(2)
        assert np.allclose(uc, u, atol=1e-8)

    def test_identity_yields_nothing(self):
        q = cirq.LineQubit.range(1)
        assert list(qsd._single_qubit_decomposition(q[0], np.eye(2))) == []

    def test_pure_global_phase(self):
        q = cirq.LineQubit.range(1)
        u = np.exp(1j * 0.7) * np.eye(2)
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
        assert np.allclose(ops[0].gate.coefficient, np.exp(1j * 0.7))

    def test_pure_rz_branch(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.rz(0.4))
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.ZPowGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_pure_ry_branch(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.ry(0.5))
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.YPowGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_rz_then_ry_branch(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.Circuit([cirq.rz(0.4).on(q[0]), cirq.ry(0.5).on(q[0])]))
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 2
        assert isinstance(ops[0].gate, cirq.Rz)
        assert isinstance(ops[1].gate, cirq.YPowGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_three_gate_branch(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.Circuit([cirq.ry(0.5).on(q[0]), cirq.rz(0.4).on(q[0])]))
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 3
        assert isinstance(ops[0].gate, cirq.Rz)
        assert isinstance(ops[1].gate, cirq.Ry)
        assert isinstance(ops[2].gate, cirq.ZPowGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_zero_top_left_entry_branch(self):
        q = cirq.LineQubit.range(1)
        for u in [cirq.unitary(cirq.X), cirq.unitary(cirq.Y), 1j * cirq.unitary(cirq.X)]:
            assert abs(u[0, 0]) < 1e-9
            ops = list(qsd._single_qubit_decomposition(q[0], u))
            assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    @pytest.mark.parametrize("seed", range(20))
    def test_random_single_qubit_unitaries(self, seed):
        q = cirq.LineQubit.range(1)
        u = _random_unitary(2, seed)
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert all(set(o.qubits) == {q[0]} for o in ops)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_global_phase_preserved_for_random_unitaries(self):
        q = cirq.LineQubit.range(1)
        for seed in range(10):
            u = _random_unitary(2, seed)
            ops = list(qsd._single_qubit_decomposition(q[0], u))
            assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)


# ---------------------------------------------------------------------------
# _multiplexed_cossin
# ---------------------------------------------------------------------------


class TestMultiplexedCossin:
    def test_default_rotation_is_ry(self):
        q = cirq.LineQubit.range(2)
        angles = [0.5, 0.3]
        assert list(qsd._multiplexed_cossin(q, angles)) == list(
            qsd._multiplexed_cossin(q, angles, cirq.ry)
        )

    def test_rz_multiplexing_is_exact(self):
        for k in [1, 2, 3]:
            qs = cirq.LineQubit.range(k + 1)
            angles = list(np.linspace(0.1, 1.2, 2**k))
            ops = list(qsd._multiplexed_cossin(qs, angles, cirq.rz))
            uc = _circuit_unitary(ops, qs)
            expected = np.zeros_like(uc)
            for i, a in enumerate(angles):
                block = cirq.unitary(cirq.rz(2 * a).on(qs[0]))
                for r in range(2):
                    for c in range(2):
                        expected[r * 2**k + i, c * 2**k + i] = block[r, c]
            assert np.allclose(uc, expected, atol=1e-8)

    def test_ry_multiplexing_omits_final_cz(self):
        for k in [1, 2, 3]:
            qs = cirq.LineQubit.range(k + 1)
            angles = list(np.linspace(0.1, 1.2, 2**k))
            ops = list(qsd._multiplexed_cossin(qs, angles, cirq.ry))
            # The last CZ is intentionally omitted (optimization A.1).
            assert not isinstance(ops[-1].gate, cirq.CZPowGate)
            # Re-inserting the omitted CZ reproduces the multiplexed Ry exactly.
            n = len(angles)
            select_string = qsd._nth_gray(n - 1) ^ qsd._nth_gray(n)
            sel = next(i for i in range(n) if (select_string >> i) & 1)
            sel = max(-sel - 1, -k)
            full_ops = ops + [cirq.CZ(qs[1:][sel], qs[0])]
            uc = _circuit_unitary(full_ops, qs)
            expected = np.zeros_like(uc)
            for i, a in enumerate(angles):
                block = cirq.unitary(cirq.ry(2 * a).on(qs[0]))
                for r in range(2):
                    for c in range(2):
                        expected[r * 2**k + i, c * 2**k + i] = block[r, c]
            assert np.allclose(uc, expected, atol=1e-8)

    def test_ry_uses_cz_rz_uses_cnot(self):
        q = cirq.LineQubit.range(2)
        ry_ops = list(qsd._multiplexed_cossin(q, [0.5, 0.3], cirq.ry))
        rz_ops = list(qsd._multiplexed_cossin(q, [0.5, 0.3], cirq.rz))
        assert any(isinstance(o.gate, cirq.CZPowGate) for o in ry_ops)
        assert any(isinstance(o.gate, cirq.CXPowGate) for o in rz_ops)
        assert not any(isinstance(o.gate, cirq.CXPowGate) for o in ry_ops)
        assert not any(isinstance(o.gate, cirq.CZPowGate) for o in rz_ops)

    def test_rotation_values(self):
        q = cirq.LineQubit.range(2)
        ops = list(qsd._multiplexed_cossin(q, [0.5, 0.3], cirq.ry))
        rotations = [o.gate.exponent * np.pi for o in ops if isinstance(o.gate, cirq.Ry)]
        assert rotations == pytest.approx([0.8, 0.2])

    def test_zero_rotation_is_skipped(self):
        q = cirq.LineQubit.range(2)
        # Equal angles cancel out for the second rotation step.
        ops = list(qsd._multiplexed_cossin(q, [0.5, 0.5], cirq.ry))
        assert len(ops) == 2
        assert isinstance(ops[0].gate, cirq.Ry)
        assert isinstance(ops[1].gate, cirq.CZPowGate)

    def test_single_angle_ry(self):
        q = cirq.LineQubit.range(1)
        ops = list(qsd._multiplexed_cossin(q, [0.5], cirq.ry))
        assert len(ops) == 1
        assert ops[0] == cirq.ry(1.0).on(q[0])

    def test_single_angle_rz_raises_index_error(self):
        # With a single angle there are no control qubits, so the CNOT select
        # qubit lookup fails.
        q = cirq.LineQubit.range(1)
        with pytest.raises(IndexError):
            list(qsd._multiplexed_cossin(q, [0.5], cirq.rz))

    def test_empty_angles_yields_nothing(self):
        q = cirq.LineQubit.range(2)
        assert list(qsd._multiplexed_cossin(q, [], cirq.ry)) == []

    def test_control_qubit_indexing(self):
        qs = cirq.LineQubit.range(3)
        ops = list(qsd._multiplexed_cossin(qs, [0.1, 0.2, 0.3, 0.4], cirq.rz))
        # Main qubit is always the first (most significant) one.
        for o in ops:
            assert qs[0] in o.qubits
        # CNOT controls come from the remaining qubits.
        for o in ops:
            if isinstance(o.gate, cirq.CXPowGate):
                assert o.qubits[0] in qs[1:]
                assert o.qubits[1] == qs[0]


# ---------------------------------------------------------------------------
# _msb_demuxer
# ---------------------------------------------------------------------------


class TestMsbDemuxer:
    def _expected_demux(self, u1, u2):
        n = u1.shape[0]
        exp = np.zeros((2 * n, 2 * n), dtype=complex)
        exp[:n, :n] = u1
        exp[n:, n:] = u2
        return exp

    def test_hermitian_branch(self):
        qs = cirq.LineQubit.range(3)
        u1 = _random_unitary(4, 11)
        ops = list(qsd._msb_demuxer(qs, u1, u1))
        exp = self._expected_demux(u1, u1)
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)
        assert qsd._global_phase_difference(exp, ops) == pytest.approx(0.0, abs=1e-8)

    def test_non_hermitian_branch(self):
        qs = cirq.LineQubit.range(3)
        u1 = _random_unitary(4, 3)
        u2 = _random_unitary(4, 4)
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        exp = self._expected_demux(u1, u2)
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)

    def test_degenerate_non_hermitian_eigenvalues(self):
        # u1 @ u2^H has repeated eigenvalues and is not Hermitian, exercising the
        # Gram-Schmidt orthogonalization branch.
        qs = cirq.LineQubit.range(3)
        u2 = _random_unitary(4, 5)
        u1 = u2 @ np.diag([1.0, 1.0, 1j, 1j])
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        exp = self._expected_demux(u1, u2)
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)

    def test_four_qubit_demux(self):
        qs = cirq.LineQubit.range(4)
        u1 = _random_unitary(8, 6)
        u2 = _random_unitary(8, 7)
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        exp = self._expected_demux(u1, u2)
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)

    def test_accepts_real_input_matrices(self):
        qs = cirq.LineQubit.range(3)
        u1 = cirq.unitary(cirq.CNOT)
        u2 = cirq.unitary(cirq.CZ)
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        exp = self._expected_demux(u1, u2)
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)

    def test_too_few_qubits_raises(self):
        qs = cirq.LineQubit.range(2)
        with pytest.raises(ValueError, match="size at least 4"):
            list(qsd._msb_demuxer(qs, np.eye(2), np.eye(2)))


# ---------------------------------------------------------------------------
# _recursive_decomposition
# ---------------------------------------------------------------------------


class TestRecursiveDecomposition:
    def test_two_qubit_input_yields_matrix_gate(self):
        qs = cirq.LineQubit.range(2)
        u = _random_unitary(4, 0)
        ops = list(qsd._recursive_decomposition(qs, u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.MatrixGate)
        assert ops[0].qubits == tuple(qs)
        assert np.allclose(cirq.unitary(ops[0].gate), u, atol=1e-8)

    @pytest.mark.parametrize("seed", range(5))
    def test_three_qubit_decomposition_is_exact(self, seed):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, seed)
        ops = list(qsd._recursive_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)
        assert qsd._global_phase_difference(u, ops) == pytest.approx(0.0, abs=1e-8)

    def test_generic_gates_only_on_two_least_significant_qubits(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 1)
        ops = list(qsd._recursive_decomposition(qs, u))
        matrix_ops = [o for o in ops if isinstance(o.gate, cirq.MatrixGate)]
        assert len(matrix_ops) == 4
        for o in matrix_ops:
            assert o.qubits == (qs[1], qs[2])

    def test_three_qubit_gate_types(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 2)
        ops = list(qsd._recursive_decomposition(qs, u))
        types = {type(o.gate) for o in ops}
        assert types <= {
            cirq.MatrixGate,
            cirq.CXPowGate,
            cirq.CZPowGate,
            cirq.Ry,
            cirq.Rz,
        }
        for o in ops:
            assert len(o.qubits) <= 2
            assert set(o.qubits) <= set(qs)

    def test_four_qubit_decomposition_is_exact(self):
        qs = cirq.LineQubit.range(4)
        u = _random_unitary(16, 8)
        ops = list(qsd._recursive_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_non_power_of_two_raises(self):
        qs = cirq.LineQubit.range(3)
        with pytest.raises(ValueError, match=r"\(2\^n x 2\^n\)"):
            list(qsd._recursive_decomposition(qs, _random_unitary(6, 0)))

    def test_two_by_two_raises(self):
        qs = cirq.LineQubit.range(1)
        with pytest.raises(ValueError, match="size at least 4"):
            list(qsd._recursive_decomposition(qs, np.eye(2)))

    def test_one_by_one_raises(self):
        qs = cirq.LineQubit.range(1)
        with pytest.raises(ValueError, match="size at least 4"):
            list(qsd._recursive_decomposition(qs, np.eye(1)))


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition
# ---------------------------------------------------------------------------


class TestQuantumShannonDecomposition:
    def test_returns_generator(self):
        q = cirq.LineQubit.range(1)
        result = quantum_shannon_decomposition(q, np.eye(2))
        assert isinstance(result, type((x for x in [])))
        assert list(result) == []

    def test_errors_are_raised_on_iteration(self):
        q = cirq.LineQubit.range(1)
        gen = quantum_shannon_decomposition(q, np.array([[1, 0], [0, 2]]))
        with pytest.raises(ValueError):
            next(gen)

    def test_non_unitary_raises(self):
        q = cirq.LineQubit.range(1)
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition(q, np.array([[1, 0], [0, 2]])))

    def test_non_unitary_scaled_identity_raises(self):
        q = cirq.LineQubit.range(2)
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition(q, 2 * np.eye(4)))

    def test_non_power_of_two_shape_raises(self):
        q = cirq.LineQubit.range(2)
        with pytest.raises(ValueError, match=r"\(2\^n x 2\^n\)"):
            list(quantum_shannon_decomposition(q, _random_unitary(3, 0)))
        with pytest.raises(ValueError, match=r"\(2\^n x 2\^n\)"):
            list(quantum_shannon_decomposition(q, _random_unitary(6, 0)))

    def test_non_square_matrix_raises(self):
        q = cirq.LineQubit.range(1)
        with pytest.raises(ValueError):
            list(quantum_shannon_decomposition(q, np.ones((2, 4))))

    def test_one_by_one_matrix_raises(self):
        q = cirq.LineQubit.range(1)
        with pytest.raises(ValueError, match="size at least 4"):
            list(quantum_shannon_decomposition(q, np.eye(1)))

    def test_atol_controls_unitarity_check(self):
        q = cirq.LineQubit.range(1)
        u = np.eye(2) + 1e-4 * np.array([[0, 1], [1, 0]])
        assert not cirq.is_unitary(u)
        with pytest.raises(ValueError, match="unitary"):
            list(quantum_shannon_decomposition(q, u))
        ops = list(quantum_shannon_decomposition(q, u, atol=1e-2))
        assert len(ops) == 1

    def test_input_matrix_is_not_mutated(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 0)
        original = u.copy()
        list(quantum_shannon_decomposition(qs, u))
        assert np.array_equal(u, original)

    def test_deterministic(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 4)
        first = list(quantum_shannon_decomposition(qs, u))
        second = list(quantum_shannon_decomposition(qs, u))
        assert first == second

    # -- 1 qubit ------------------------------------------------------------

    def test_single_qubit_identity_yields_nothing(self):
        q = cirq.LineQubit.range(1)
        assert list(quantum_shannon_decomposition(q, np.eye(2))) == []

    @pytest.mark.parametrize("seed", range(10))
    def test_single_qubit_random_unitaries(self, seed):
        q = cirq.LineQubit.range(1)
        u = _random_unitary(2, seed)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)
        assert all(set(o.qubits) == {q[0]} for o in ops)
        assert {type(o.gate) for o in ops} <= {cirq.Rz, cirq.Ry, cirq.ZPowGate, cirq.GlobalPhaseGate}

    def test_single_qubit_global_phase(self):
        q = cirq.LineQubit.range(1)
        u = np.exp(1j * 0.7) * np.eye(2)
        ops = list(quantum_shannon_decomposition(q, u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_single_qubit_x(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.X)
        ops = list(quantum_shannon_decomposition(q, u))
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    # -- 2 qubits -----------------------------------------------------------

    def test_two_qubit_identity_yields_nothing(self):
        qs = cirq.LineQubit.range(2)
        assert list(quantum_shannon_decomposition(qs, np.eye(4))) == []

    @pytest.mark.parametrize("seed", range(10))
    def test_two_qubit_random_unitaries(self, seed):
        qs = cirq.LineQubit.range(2)
        u = _random_unitary(4, seed)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)
        assert {type(o.gate) for o in ops} <= {
            cirq.CZPowGate,
            cirq.GlobalPhaseGate,
            cirq.PhasedXPowGate,
            cirq.ZPowGate,
        }
        for o in ops:
            assert len(o.qubits) <= 2
            assert set(o.qubits) <= set(qs)

    def test_two_qubit_global_phase_preserved(self):
        qs = cirq.LineQubit.range(2)
        u = np.exp(1j * 1.1) * _random_unitary(4, 9)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    @pytest.mark.parametrize(
        "gate",
        [cirq.CZ, cirq.CNOT, cirq.SWAP, cirq.ISWAP, cirq.CZ**0.5],
    )
    def test_two_qubit_named_gates(self, gate):
        qs = cirq.LineQubit.range(2)
        u = cirq.unitary(gate)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_two_qubit_diagonal(self):
        qs = cirq.LineQubit.range(2)
        u = np.diag([1, 1j, -1, -1j])
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_two_qubit_cz_decomposes_to_single_cz_power(self):
        qs = cirq.LineQubit.range(2)
        ops = list(quantum_shannon_decomposition(qs, cirq.unitary(cirq.CZ)))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.CZPowGate)

    # -- 3+ qubits ----------------------------------------------------------

    @pytest.mark.parametrize("seed", range(5))
    def test_three_qubit_random_unitaries(self, seed):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, seed)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_three_qubit_identity_is_identity(self):
        qs = cirq.LineQubit.range(3)
        ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
        assert np.allclose(_circuit_unitary(ops, qs), np.eye(8), atol=1e-8)

    def test_three_qubit_global_phase_preserved(self):
        qs = cirq.LineQubit.range(3)
        u = np.exp(1j * 0.7) * np.eye(8)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_three_qubit_toffoli(self):
        qs = cirq.LineQubit.range(3)
        u = cirq.unitary(cirq.CCX)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_four_qubit_random_unitary(self):
        qs = cirq.LineQubit.range(4)
        u = _random_unitary(16, 12)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_no_matrix_gates_remain_for_three_qubits(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 3)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert not any(isinstance(o.gate, cirq.MatrixGate) for o in ops)

    def test_allowed_gate_set_three_qubits(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 5)
        ops = list(quantum_shannon_decomposition(qs, u))
        allowed = {
            cirq.CXPowGate,
            cirq.CZPowGate,
            cirq.GlobalPhaseGate,
            cirq.PhasedXPowGate,
            cirq.Ry,
            cirq.Rz,
            cirq.ZPowGate,
        }
        assert {type(o.gate) for o in ops} <= allowed
        for o in ops:
            assert len(o.qubits) <= 2
            assert set(o.qubits) <= set(qs)

    def test_qubit_order_significance(self):
        # The unitary is interpreted with qubits[0] as the most significant qubit.
        qs = [cirq.NamedQubit("c"), cirq.NamedQubit("a"), cirq.NamedQubit("b")]
        u = _random_unitary(8, 13)
        ops = list(quantum_shannon_decomposition(qs, u))
        circuit = cirq.Circuit(ops)
        assert np.allclose(circuit.unitary(qubit_order=qs), u, atol=1e-8)
        assert not np.allclose(circuit.unitary(qubit_order=sorted(qs)), u, atol=1e-8)
        assert not np.allclose(circuit.unitary(qubit_order=list(reversed(qs))), u, atol=1e-8)

    def test_too_few_qubits_raises(self):
        qs = cirq.LineQubit.range(1)
        with pytest.raises(ValueError, match="Wrong number of qubits"):
            list(quantum_shannon_decomposition(qs, np.eye(4)))

    def test_too_many_qubits_raises(self):
        qs = cirq.LineQubit.range(3)
        with pytest.raises(ValueError, match="Wrong number of qubits"):
            list(quantum_shannon_decomposition(qs, np.eye(4)))

    def test_no_qubits_raises(self):
        with pytest.raises(IndexError):
            list(quantum_shannon_decomposition([], np.eye(2)))

    def test_extra_qubits_ignored_for_two_by_two(self):
        qs = cirq.LineQubit.range(3)
        u = cirq.unitary(cirq.X)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert all(set(o.qubits) == {qs[0]} for o in ops)
        assert np.allclose(_circuit_unitary(ops, [qs[0]]), u, atol=1e-8)


# ---------------------------------------------------------------------------
# Additional edge cases and internal-loop coverage
# ---------------------------------------------------------------------------


class TestGlobalPhaseDifferenceExtra:
    def test_global_phase_operation_as_producer(self):
        assert qsd._global_phase_difference(
            np.eye(2), [cirq.global_phase_operation(1j)]
        ) == pytest.approx(-np.pi / 2)

    def test_phase_is_reported_in_principal_range(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.X)
        for k in range(-3, 4):
            phase = qsd._global_phase_difference(np.exp(1j * k * np.pi / 2) * u, [cirq.X(q[0])])
            assert -np.pi <= phase <= np.pi
            assert np.isclose(np.exp(1j * phase), np.exp(1j * k * np.pi / 2))


class TestMultiplexedCossinExtra:
    def test_accepts_numpy_angle_array(self):
        q = cirq.LineQubit.range(2)
        angles = np.array([0.5, 0.3])
        assert list(qsd._multiplexed_cossin(q, angles, cirq.ry)) == list(
            qsd._multiplexed_cossin(q, list(angles), cirq.ry)
        )

    def test_angles_are_halved_by_number_of_angles(self):
        # rotation = (sum of signed angles) * 2 / len(angles)
        q = cirq.LineQubit.range(2)
        ops = list(qsd._multiplexed_cossin(q, [0.1, 0.2, 0.3, 0.4], cirq.rz))
        rotations = [o.gate.exponent * np.pi for o in ops if isinstance(o.gate, cirq.Rz)]
        assert rotations[0] == pytest.approx(0.5)
        assert rotations[1] == pytest.approx(-0.1)
        assert rotations[2] == pytest.approx(-0.2)

    def test_all_zero_angles_still_emit_swaps(self):
        q = cirq.LineQubit.range(2)
        ops = list(qsd._multiplexed_cossin(q, [0.0, 0.0], cirq.rz))
        assert all(isinstance(o.gate, cirq.CXPowGate) for o in ops)
        assert len(ops) == 2

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_cz_count_for_ry(self, k):
        qs = cirq.LineQubit.range(k + 1)
        angles = list(np.linspace(0.1, 1.2, 2**k))
        ops = list(qsd._multiplexed_cossin(qs, angles, cirq.ry))
        cz_count = sum(1 for o in ops if isinstance(o.gate, cirq.CZPowGate))
        # One CZ per Gray-code step, except the final one which is merged into
        # the generic multiplexor (optimization A.1).
        assert cz_count == len(angles) - 1

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_cnot_count_for_rz(self, k):
        qs = cirq.LineQubit.range(k + 1)
        angles = list(np.linspace(0.1, 1.2, 2**k))
        ops = list(qsd._multiplexed_cossin(qs, angles, cirq.rz))
        cnot_count = sum(1 for o in ops if isinstance(o.gate, cirq.CXPowGate))
        assert cnot_count == len(angles)


class TestMsbDemuxerExtra:
    def test_inputs_are_not_mutated(self):
        qs = cirq.LineQubit.range(3)
        u1 = _random_unitary(4, 0)
        u2 = _random_unitary(4, 1)
        u1_copy, u2_copy = u1.copy(), u2.copy()
        list(qsd._msb_demuxer(qs, u1, u2))
        assert np.array_equal(u1, u1_copy)
        assert np.array_equal(u2, u2_copy)

    def test_accepts_integer_dtype_matrices(self):
        qs = cirq.LineQubit.range(3)
        u1 = np.eye(4, dtype=int)
        u2 = np.eye(4, dtype=int)
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        assert np.allclose(_circuit_unitary(ops, qs), np.eye(8), atol=1e-8)

    def test_global_phase_preserved(self):
        qs = cirq.LineQubit.range(3)
        u1 = np.exp(1j * 0.3) * _random_unitary(4, 2)
        u2 = np.exp(1j * 0.9) * _random_unitary(4, 3)
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        exp = np.zeros((8, 8), dtype=complex)
        exp[:4, :4] = u1
        exp[4:, 4:] = u2
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)


class TestQuantumShannonDecompositionExtra:
    def test_accepts_tuple_of_qubits(self):
        qs = tuple(cirq.LineQubit.range(3))
        u = _random_unitary(8, 0)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_accepts_integer_dtype_identity(self):
        qs = cirq.LineQubit.range(2)
        assert list(quantum_shannon_decomposition(qs, np.eye(4, dtype=int))) == []

    def test_available_on_cirq_namespace(self):
        assert cirq.quantum_shannon_decomposition is quantum_shannon_decomposition

    def test_single_two_qubit_gate_replacement_loop(self, monkeypatch):
        # Force the recursive decomposition to emit a single generic 2-qubit gate
        # so that only the "first gate" branch of the replacement loop runs.
        qs = cirq.LineQubit.range(3)
        u4 = _random_unitary(4, 0)
        monkeypatch.setattr(
            qsd,
            "_recursive_decomposition",
            lambda qubits, u: iter([cirq.MatrixGate(u4).on(*qubits[1:])]),
        )
        ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
        assert not any(isinstance(o.gate, cirq.MatrixGate) for o in ops)
        # The emitted circuit is a demultiplexed version of the injected gate.
        expected = np.zeros((8, 8), dtype=complex)
        expected[:4, :4] = u4
        expected[4:, 4:] = u4
        assert np.allclose(_circuit_unitary(ops, qs), expected, atol=1e-8)

    def test_multiple_two_qubit_gates_are_merged_in_reverse(self, monkeypatch):
        qs = cirq.LineQubit.range(3)
        rng = np.random.RandomState(0)
        u4a = cirq.testing.random_unitary(4, random_state=rng)
        u4b = cirq.testing.random_unitary(4, random_state=rng)
        monkeypatch.setattr(
            qsd,
            "_recursive_decomposition",
            lambda qubits, u: iter(
                [
                    cirq.MatrixGate(u4a).on(*qubits[1:]),
                    cirq.X(qubits[0]),
                    cirq.MatrixGate(u4b).on(*qubits[1:]),
                ]
            ),
        )
        ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
        assert not any(isinstance(o.gate, cirq.MatrixGate) for o in ops)
        expected = cirq.Circuit(
            [
                cirq.MatrixGate(u4a).on(qs[1], qs[2]),
                cirq.X(qs[0]),
                cirq.MatrixGate(u4b).on(qs[1], qs[2]),
            ]
        ).unitary(qubit_order=qs)
        assert np.allclose(_circuit_unitary(ops, qs), expected, atol=1e-8)

    def test_no_two_qubit_gates_path(self, monkeypatch):
        qs = cirq.LineQubit.range(3)
        monkeypatch.setattr(
            qsd,
            "_recursive_decomposition",
            lambda qubits, u: iter([cirq.X(qubits[0])]),
        )
        ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
        assert ops == [cirq.X(qs[0])]

    def test_global_phase_added_for_generic_gate_with_phase(self, monkeypatch):
        qs = cirq.LineQubit.range(3)
        u4 = 1j * cirq.unitary(cirq.CZ)
        monkeypatch.setattr(
            qsd,
            "_recursive_decomposition",
            lambda qubits, u: iter([cirq.MatrixGate(u4).on(*qubits[1:])]),
        )
        ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
        phases = [o for o in ops if isinstance(o.gate, cirq.GlobalPhaseGate)]
        assert len(phases) == 1
        assert np.isclose(phases[0].gate.coefficient, 1j, atol=1e-8)

    def test_no_global_phase_added_when_not_needed(self, monkeypatch):
        qs = cirq.LineQubit.range(3)
        u4 = cirq.unitary(cirq.CZ)
        monkeypatch.setattr(
            qsd,
            "_recursive_decomposition",
            lambda qubits, u: iter([cirq.MatrixGate(u4).on(*qubits[1:])]),
        )
        ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
        assert not any(isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops)

    def test_global_phase_gate_emitted_when_phase_differs(self):
        qs = cirq.LineQubit.range(2)
        # A random 2-qubit unitary generally requires a global phase correction.
        u = _random_unitary(4, 0)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert any(isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops)
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_identity_does_not_emit_global_phase(self):
        qs = cirq.LineQubit.range(2)
        assert list(quantum_shannon_decomposition(qs, np.eye(4))) == []


class TestSingleQubitDecompositionExtra:
    def test_tiny_global_phase_is_treated_as_identity(self):
        q = cirq.LineQubit.range(1)
        assert list(qsd._single_qubit_decomposition(q[0], np.exp(1j * 1e-20) * np.eye(2))) == []

    def test_small_but_nonzero_top_left_entry_uses_first_branch(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.X) + 1e-7 * np.eye(2)
        assert abs(u[0, 0]) > 1e-9
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert [type(o.gate) for o in ops] == [cirq.Rz, cirq.YPowGate]

    def test_zero_top_left_entry_uses_second_branch(self):
        q = cirq.LineQubit.range(1)
        u = cirq.unitary(cirq.Y)
        assert u[0, 0] == 0
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 1
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_global_phase_attached_to_third_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.exp(1j * 0.9) * cirq.unitary(
            cirq.Circuit([cirq.ry(0.5).on(q[0]), cirq.rz(0.4).on(q[0])])
        )
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 3
        assert isinstance(ops[2].gate, cirq.ZPowGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_global_phase_attached_to_y_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.exp(1j * 0.9) * cirq.unitary(
            cirq.Circuit([cirq.rz(0.4).on(q[0]), cirq.ry(0.5).on(q[0])])
        )
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert [type(o.gate) for o in ops] == [cirq.Rz, cirq.YPowGate]
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)

    def test_global_phase_attached_to_z_gate(self):
        q = cirq.LineQubit.range(1)
        u = np.exp(1j * 0.9) * cirq.unitary(cirq.rz(0.4))
        ops = list(qsd._single_qubit_decomposition(q[0], u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.ZPowGate)
        assert np.allclose(_circuit_unitary(ops, q), u, atol=1e-8)


class TestMultiplexedCossinRotFunc:
    def test_custom_rot_func_uses_cnot(self):
        qs = cirq.LineQubit.range(2)
        ops = list(qsd._multiplexed_cossin(qs, [0.1, 0.3], cirq.rx))
        assert any(isinstance(o.gate, cirq.CXPowGate) for o in ops)
        assert not any(isinstance(o.gate, cirq.CZPowGate) for o in ops)
        rotations = [o.gate.exponent * np.pi for o in ops if isinstance(o.gate, cirq.Rx)]
        assert rotations == pytest.approx([0.4, -0.2])

    def test_arbitrary_callable_rot_func(self):
        qs = cirq.LineQubit.range(2)

        def my_rot(angle):
            return cirq.ry(angle)

        ops = list(qsd._multiplexed_cossin(qs, [0.1, 0.3], my_rot))
        # Only the exact `ops.ry` function triggers the CZ optimization.
        assert any(isinstance(o.gate, cirq.CXPowGate) for o in ops)


class TestDemuxerDegenerateExtra:
    def test_nearly_degenerate_non_hermitian_eigenvalues(self):
        qs = cirq.LineQubit.range(3)
        u2 = _random_unitary(4, 5)
        u1 = u2 @ np.diag([1.0, 1.0 + 1e-12, 1j, 1j]) @ u2.conj().T
        assert not cirq.is_hermitian(u1 @ u2.conj().T)
        ops = list(qsd._msb_demuxer(qs, u1, u2))
        exp = np.zeros((8, 8), dtype=complex)
        exp[:4, :4] = u1
        exp[4:, 4:] = u2
        assert np.allclose(_circuit_unitary(ops, qs), exp, atol=1e-8)

    def test_identity_demux(self):
        qs = cirq.LineQubit.range(3)
        ops = list(qsd._msb_demuxer(qs, np.eye(4), np.eye(4)))
        assert np.allclose(_circuit_unitary(ops, qs), np.eye(8), atol=1e-8)


class TestQuantumShannonDecompositionMoreUnitaries:
    def test_three_qubit_diagonal_unitary(self):
        qs = cirq.LineQubit.range(3)
        diag = np.exp(1j * np.linspace(0, 2 * np.pi, 8, endpoint=False))
        u = np.diag(diag)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_three_qubit_permutation_matrix(self):
        qs = cirq.LineQubit.range(3)
        perm = np.roll(np.eye(8), 3, axis=0)
        assert cirq.is_unitary(perm)
        ops = list(quantum_shannon_decomposition(qs, perm))
        assert np.allclose(_circuit_unitary(ops, qs), perm, atol=1e-8)

    def test_three_qubit_controlled_z(self):
        qs = cirq.LineQubit.range(3)
        u = cirq.unitary(cirq.CCZ)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_five_qubit_random_unitary(self):
        qs = cirq.LineQubit.range(5)
        u = _random_unitary(32, 0)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-6)
        assert all(len(o.qubits) <= 2 for o in ops)

    def test_two_qubit_gates_in_three_qubit_decomposition_are_two_qubit(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 0)
        ops = list(quantum_shannon_decomposition(qs, u))
        # Only single- and two-qubit gates (plus zero-qubit global phase ops).
        assert all(len(o.qubits) in (0, 1, 2) for o in ops)
        assert any(len(o.qubits) == 2 for o in ops)
        assert any(len(o.qubits) == 1 for o in ops)
        assert all(
            isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops if len(o.qubits) == 0
        )

    def test_three_qubit_gate_counts_are_stable(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 0)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert len(ops) == 70

    def test_global_phase_only_unitary_two_qubits(self):
        qs = cirq.LineQubit.range(2)
        u = np.exp(1j * 0.7) * np.eye(4)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_global_phase_only_unitary_three_qubits(self):
        qs = cirq.LineQubit.range(3)
        u = np.exp(1j * 0.7) * np.eye(8)
        ops = list(quantum_shannon_decomposition(qs, u))
        assert np.allclose(_circuit_unitary(ops, qs), u, atol=1e-8)

    def test_recursive_decomposition_does_not_mutate_input(self):
        qs = cirq.LineQubit.range(3)
        u = _random_unitary(8, 0)
        original = u.copy()
        list(qsd._recursive_decomposition(qs, u))
        assert np.array_equal(u, original)

    def test_two_qubit_decomposition_does_not_mutate_input(self):
        qs = cirq.LineQubit.range(2)
        u = _random_unitary(4, 0)
        original = u.copy()
        list(quantum_shannon_decomposition(qs, u))
        assert np.array_equal(u, original)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary_s1(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_close(u, v, atol=1e-06):
    overlap = np.trace(u.conj().T @ v) / u.shape[0]
    np.testing.assert_allclose(abs(overlap), 1.0, atol=atol)

def _assert_unitary_exact_phase(u, v, atol=1e-06):
    np.testing.assert_allclose(u, v, atol=atol)

def test_qsc_r1_nth_gray_values_s1_1():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    for n, e in enumerate(expected):
        assert _nth_gray(n) == e
    for n in range(15):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert bin(diff).count('1') == 1

def test_qsc_r1_single_qubit_generic_complex_unitary_s1_2():
    q = cirq.LineQubit(0)
    u = _random_unitary_s1(2, seed=7)
    ops_list = list(_single_qubit_decomposition(q, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_single_qubit_zero_00_entry_s1_3():
    q = cirq.LineQubit(0)
    u = np.array([[0, 1j], [1, 0]], dtype=complex)
    ops_list = list(_single_qubit_decomposition(q, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_single_qubit_pure_z_rotation_s1_4():
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.rz(0.37))
    ops_list = list(_single_qubit_decomposition(q, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_single_qubit_pure_y_rotation_s1_5():
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.ry(0.73))
    ops_list = list(_single_qubit_decomposition(q, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_global_phase_difference_s1_6():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=11)
    phase = np.exp(1j * 0.4)
    ops_list = [cirq.MatrixGate(u * phase).on(q0, q1)]
    diff = _global_phase_difference(u, ops_list)
    np.testing.assert_allclose(np.exp(1j * diff), np.exp(-1j * 0.4), atol=1e-06)

def test_qsc_r1_recursive_decomposition_2q_s1_7():
    q0, q1 = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=13)
    ops_list = list(_recursive_decomposition([q0, q1], u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_recursive_decomposition_3q_s1_8():
    qs = cirq.LineQubit.range(3)
    u = _random_unitary_s1(8, seed=17)
    ops_list = list(_recursive_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_recursive_decomposition_invalid_shapes_s1_9():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qs, np.eye(3, dtype=complex)))
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qs, np.eye(2, dtype=complex)))

def test_qsc_r1_msb_demuxer_3q_s1_10():
    qs = cirq.LineQubit.range(3)
    u1 = _random_unitary_s1(4, seed=23)
    u2 = _random_unitary_s1(4, seed=24)
    ops_list = list(_msb_demuxer(qs, u1, u2))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    _assert_unitary_close(expected, u_rec, atol=1e-06)

def test_qsc_r1_public_1q_s1_11():
    q = cirq.LineQubit(0)
    u = _random_unitary_s1(2, seed=31)
    ops_list = list(quantum_shannon_decomposition([q], u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_s1_12():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=33)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_3q_s1_13():
    qs = cirq.LineQubit.range(3)
    u = _random_unitary_s1(8, seed=35)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_preserved_s1_14():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=37)
    phase = np.exp(1j * 0.9)
    ops_list = list(quantum_shannon_decomposition(qs, u * phase))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u * phase, u_rec, atol=1e-06)

def test_qsc_r1_public_invalid_non_unitary_s1_15():
    qs = cirq.LineQubit.range(2)
    bad = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=complex)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qs, bad))

def test_qsc_r1_public_invalid_shape_s1_16():
    qs = cirq.LineQubit.range(2)
    bad = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qs, bad))

def test_qsc_r1_public_2q_cz_s1_17():
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZ)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_swap_s1_18():
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_gate_s1_19():
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZPowGate(exponent=0.37))
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_3q_phase_preserved_s1_20():
    qs = cirq.LineQubit.range(3)
    u = _random_unitary_s1(8, seed=41)
    phase = np.exp(1j * 1.3)
    ops_list = list(quantum_shannon_decomposition(qs, u * phase))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u * phase, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_adjoint_roundtrip_s1_21():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=43)
    ops_fwd = list(quantum_shannon_decomposition(qs, u))
    ops_adj = list(quantum_shannon_decomposition(qs, u.conj().T))
    u_fwd = cirq.unitary(cirq.Circuit(ops_fwd))
    u_adj = cirq.unitary(cirq.Circuit(ops_adj))
    _assert_unitary_exact_phase(u, u_fwd, atol=1e-06)
    _assert_unitary_exact_phase(u.conj().T, u_adj, atol=1e-06)
    np.testing.assert_allclose(u_fwd @ u_adj, np.eye(4), atol=1e-06)

def test_qsc_r1_public_2q_asymmetric_input_s1_22():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=53)
    swap = cirq.unitary(cirq.SWAP)
    assert not np.allclose(u, swap @ u @ swap, atol=0.001)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_non_hermitian_s1_23():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=59)
    assert not np.allclose(u, u.conj().T, atol=0.001)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_complex_phase_entries_s1_24():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=61)
    assert np.max(np.abs(np.imag(u))) > 0.1
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_global_phase_operation_present_s1_25():
    qs = cirq.LineQubit.range(2)
    u = _random_unitary_s1(4, seed=67)
    phase = np.exp(1j * 0.5)
    ops_list = list(quantum_shannon_decomposition(qs, u * phase))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u * phase, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_circuit_s1_26():
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.rz(0.37)(qs[0]), cirq.ry(0.73)(qs[1]), cirq.CZ(qs[0], qs[1]), cirq.rx(0.19)(qs[0]), cirq.rz(0.53)(qs[1]))
    u = cirq.unitary(circuit)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_controlled_phase_s1_27():
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZPowGate(exponent=0.37, global_shift=0.2))
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_swap_asymmetric_controlled_s1_28():
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.ControlledGate(cirq.ry(0.37)).on(qs[0], qs[1]))
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_controlled_ry_reversed_s1_29():
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.ControlledGate(cirq.ry(0.73)).on(qs[1], qs[0]))
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_diagonal_unitary_s1_30():
    qs = cirq.LineQubit.range(2)
    diag = np.exp(1j * np.array([0.1, 0.3, 0.7, 1.1]))
    u = np.diag(diag)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_permutation_matrix_s1_31():
    qs = cirq.LineQubit.range(2)
    u = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=complex)
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_s1_32():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_2_s1_33():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_3_s1_34():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_4_s1_35():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_5_s1_36():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_6_s1_37():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_7_s1_38():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_8_s1_39():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_9_s1_40():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_10_s1_41():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_11_s1_42():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_12_s1_43():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_13_s1_44():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_14_s1_45():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_15_s1_46():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_16_s1_47():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_17_s1_48():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_18_s1_49():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_19_s1_50():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_20_s1_51():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_21_s1_52():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_22_s1_53():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_23_s1_54():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_24_s1_55():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_25_s1_56():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_26_s1_57():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_27_s1_58():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_28_s1_59():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_29_s1_60():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_30_s1_61():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_31_s1_62():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_32_s1_63():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_33_s1_64():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_34_s1_65():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_35_s1_66():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_36_s1_67():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_37_s1_68():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_38_s1_69():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_39_s1_70():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_40_s1_71():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_41_s1_72():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_42_s1_73():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_43_s1_74():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_44_s1_75():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_45_s1_76():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_46_s1_77():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_47_s1_78():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_48_s1_79():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_49_s1_80():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_50_s1_81():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_51_s1_82():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_52_s1_83():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_53_s1_84():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)

def test_qsc_r1_public_2q_phase_rich_entangled_54_s1_85():
    qs = cirq.LineQubit.range(2)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    u = np.eye(4, dtype=complex)
    u[:, 0] = psi
    Q, R = np.linalg.qr(u)
    ph = np.diag(R) / np.abs(np.diag(R))
    u = Q * ph
    ops_list = list(quantum_shannon_decomposition(qs, u))
    u_rec = cirq.unitary(cirq.Circuit(ops_list))
    _assert_unitary_exact_phase(u, u_rec, atol=1e-06)
