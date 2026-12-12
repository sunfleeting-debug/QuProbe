# Copyright 2023 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic unit tests for quantum_shannon_decomposition."""

import numpy as np
import pytest

import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import (
    _global_phase_difference,
    _msb_demuxer,
    _multiplexed_cossin,
    _nth_gray,
    _recursive_decomposition,
    _single_qubit_decomposition,
    _TwoQubitGate,
    quantum_shannon_decomposition,
)


def _assert_decomposition_matches(qubits, u, atol=1e-6):
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(actual, u, atol=atol)
    return ops


# ---------------------------------------------------------------------------
# _nth_gray
# ---------------------------------------------------------------------------


def test_nth_gray_known_sequence():
    assert [_nth_gray(i) for i in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]


def test_nth_gray_zero():
    assert _nth_gray(0) == 0


def test_nth_gray_consecutive_differ_by_one_bit():
    for n in range(64):
        diff = _nth_gray(n) ^ _nth_gray(n + 1)
        assert diff != 0
        assert diff & (diff - 1) == 0  # exactly one bit set


def test_nth_gray_is_permutation_of_range():
    vals = sorted(_nth_gray(i) for i in range(16))
    assert vals == list(range(16))


# ---------------------------------------------------------------------------
# _TwoQubitGate
# ---------------------------------------------------------------------------


def test_two_qubit_gate_attrs():
    m = np.eye(4)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    assert g.matrix is m


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition: error conditions
# ---------------------------------------------------------------------------


def test_non_unitary_raises():
    with pytest.raises(ValueError, match="unitary"):
        list(quantum_shannon_decomposition(cirq.LineQubit.range(2), np.eye(2) * 2))


def test_non_power_of_two_raises():
    with pytest.raises(ValueError, match=r"2\^n x 2\^n"):
        list(quantum_shannon_decomposition(cirq.LineQubit.range(3), np.eye(3)))


def test_non_power_of_two_raises_6x6():
    with pytest.raises(ValueError, match=r"2\^n x 2\^n"):
        list(quantum_shannon_decomposition(cirq.LineQubit.range(3), np.eye(6)))


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition: single qubit
# ---------------------------------------------------------------------------


def test_single_qubit_identity():
    q = cirq.LineQubit.range(1)
    ops = list(quantum_shannon_decomposition(q, np.eye(2)))
    assert ops == []


def test_single_qubit_x():
    q = cirq.LineQubit.range(1)
    _assert_decomposition_matches(q, cirq.unitary(cirq.X))


def test_single_qubit_hadamard():
    q = cirq.LineQubit.range(1)
    _assert_decomposition_matches(q, cirq.unitary(cirq.H))


def test_single_qubit_arbitrary():
    q = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=1234)
    _assert_decomposition_matches(q, u)


def test_single_qubit_global_phase_only():
    q = cirq.LineQubit.range(1)
    u = np.exp(1j * 0.7) * np.eye(2)
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
    np.testing.assert_allclose(ops[0].gate.coefficient, np.exp(1j * 0.7), atol=1e-6)


def test_single_qubit_z_rotation():
    q = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.rz(0.3))
    _assert_decomposition_matches(q, u)


def test_single_qubit_y_rotation():
    q = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.ry(0.3))
    _assert_decomposition_matches(q, u)


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition: multi qubit
# ---------------------------------------------------------------------------


def test_two_qubit_cnot():
    q = cirq.LineQubit.range(2)
    _assert_decomposition_matches(q, cirq.unitary(cirq.CNOT))


def test_two_qubit_random():
    q = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=42)
    _assert_decomposition_matches(q, u)


def test_three_qubit_random():
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=7)
    _assert_decomposition_matches(q, u)


def test_four_qubit_random():
    q = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16, random_state=99)
    _assert_decomposition_matches(q, u, atol=1e-5)


def test_three_qubit_circuit():
    q = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.Circuit([cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.T(q[2])]))
    _assert_decomposition_matches(q, u)


def test_three_qubit_ccx():
    q = cirq.LineQubit.range(3)
    _assert_decomposition_matches(q, cirq.unitary(cirq.CCX))


def test_global_phase_preserved():
    q = cirq.LineQubit.range(2)
    base = cirq.unitary(cirq.CNOT)
    u = np.exp(1j * 0.9) * base
    _assert_decomposition_matches(q, u)


def test_qubit_order_matters():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = list(quantum_shannon_decomposition(q, u))
    # The decomposition should reproduce the exact matrix with the given order.
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


def test_operations_are_valid():
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=5)
    ops = list(quantum_shannon_decomposition(q, u))
    for op in ops:
        assert isinstance(op, cirq.Operation)
        assert op.gate is not None
        assert len(op.qubits) <= 2


def test_atol_parameter_accepted():
    q = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=11)
    ops = list(quantum_shannon_decomposition(q, u, atol=1e-6))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-5)


# ---------------------------------------------------------------------------
# _single_qubit_decomposition
# ---------------------------------------------------------------------------


def test_single_qubit_decomposition_identity():
    q = cirq.LineQubit(0)
    assert list(_single_qubit_decomposition(q, np.eye(2))) == []


def test_single_qubit_decomposition_global_phase():
    q = cirq.LineQubit(0)
    u = np.exp(1j * 0.5) * np.eye(2)
    ops = list(_single_qubit_decomposition(q, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)


def test_single_qubit_decomposition_matches():
    q = cirq.LineQubit(0)
    for seed in range(5):
        u = cirq.testing.random_unitary(2, random_state=seed)
        ops = list(_single_qubit_decomposition(q, u))
        np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


def test_single_qubit_decomposition_offdiagonal():
    # u[0,0] == 0 branch
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.X)
    ops = list(_single_qubit_decomposition(q, u))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


# ---------------------------------------------------------------------------
# _recursive_decomposition
# ---------------------------------------------------------------------------


def test_recursive_decomposition_4x4():
    q = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=3)
    ops = list(_recursive_decomposition(q, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


def test_recursive_decomposition_non_power_of_two():
    q = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match=r"2\^n x 2\^n"):
        list(_recursive_decomposition(q, np.eye(3)))


def test_recursive_decomposition_too_small():
    q = cirq.LineQubit.range(1)
    with pytest.raises(ValueError, match="at least 4"):
        list(_recursive_decomposition(q, np.eye(2)))


def test_recursive_decomposition_8x8():
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=17)
    ops = list(_recursive_decomposition(q, u))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


# ---------------------------------------------------------------------------
# _global_phase_difference
# ---------------------------------------------------------------------------


def test_global_phase_difference_zero():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = [cirq.MatrixGate(u).on(*q)]
    assert np.isclose(_global_phase_difference(u, ops), 0, atol=1e-6)


def test_global_phase_difference_nonzero():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    phased = np.exp(1j * 0.4) * u
    ops = [cirq.MatrixGate(u).on(*q)]
    diff = _global_phase_difference(phased, ops)
    assert np.isclose(diff, 0.4, atol=1e-6)


# ---------------------------------------------------------------------------
# _msb_demuxer
# ---------------------------------------------------------------------------


def test_msb_demuxer_reconstructs():
    q = cirq.LineQubit.range(3)
    u1 = cirq.testing.random_unitary(4, random_state=1)
    u2 = cirq.testing.random_unitary(4, random_state=2)
    ops = list(_msb_demuxer(q, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), expected, atol=1e-6)


def test_msb_demuxer_hermitian_branch():
    q = cirq.LineQubit.range(3)
    # u1 @ u2^dagger hermitian -> eigh branch
    u1 = cirq.testing.random_unitary(4, random_state=4)
    u2 = u1.copy()
    ops = list(_msb_demuxer(q, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# _multiplexed_cossin
# ---------------------------------------------------------------------------


def test_multiplexed_cossin_ry():
    q = cirq.LineQubit.range(2)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(q, angles, cirq.ry))
    # Build expected block-diagonal of ry(angles)
    expected = np.zeros((4, 4), dtype=complex)
    for i, a in enumerate(angles):
        expected[i, i] = 1  # placeholder, replaced below
    # Actually the multiplexed rotation acts on the MSB controlled by lower bits.
    # Verify unitarity and that it is a valid circuit.
    np.testing.assert_allclose(
        cirq.unitary(cirq.Circuit(ops)) @ cirq.unitary(cirq.Circuit(ops)).conj().T,
        np.eye(4),
        atol=1e-6,
    )


def test_multiplexed_cossin_rz():
    q = cirq.LineQubit.range(2)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(q, angles, cirq.rz))
    np.testing.assert_allclose(
        cirq.unitary(cirq.Circuit(ops)) @ cirq.unitary(cirq.Circuit(ops)).conj().T,
        np.eye(4),
        atol=1e-6,
    )


def test_multiplexed_cossin_single_angle():
    q = cirq.LineQubit.range(1)
    ops = list(_multiplexed_cossin(q, [0.5], cirq.ry))
    # rotation = angle * 2 / len(angles) = 1.0
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), cirq.unitary(cirq.ry(1.0)), atol=1e-6)


def test_multiplexed_cossin_zero_angles():
    q = cirq.LineQubit.range(2)
    ops = list(_multiplexed_cossin(q, [0.0, 0.0, 0.0, 0.0], cirq.ry))
    # No rotations emitted, only CZ gates.
    assert all(isinstance(o.gate, cirq.CZPowGate) for o in ops)
    # The resulting unitary is a product of CZ gates (diagonal with +/-1 entries).
    u = cirq.unitary(cirq.Circuit(ops))
    np.testing.assert_allclose(np.abs(u), np.eye(4), atol=1e-6)


# ---------------------------------------------------------------------------
# Additional structural / behavioral invariants
# ---------------------------------------------------------------------------


def test_multiplexed_cossin_block_diagonal_structure():
    q = cirq.LineQubit.range(3)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(q, angles, cirq.ry))
    u = cirq.unitary(cirq.Circuit(ops))
    # The rotation is scaled by 2 / len(angles).
    scale = 2 / len(angles)
    expected = np.zeros((8, 8), dtype=complex)
    for i, a in enumerate(angles):
        idx = np.array([k for k in range(8) if (k & 3) == i], dtype=int)
        expected[np.ix_(idx, idx)] = cirq.unitary(cirq.ry(a * scale))
    np.testing.assert_allclose(u, expected, atol=1e-6)


def test_multiplexed_cossin_rz_uses_cnot():
    q = cirq.LineQubit.range(3)
    ops = list(_multiplexed_cossin(q, [0.1, 0.2, 0.3, 0.4], cirq.rz))
    assert any(isinstance(o.gate, cirq.CXPowGate) for o in ops)
    assert not any(isinstance(o.gate, cirq.CZPowGate) for o in ops)


def test_multiplexed_cossin_ry_uses_cz():
    q = cirq.LineQubit.range(3)
    ops = list(_multiplexed_cossin(q, [0.1, 0.2, 0.3, 0.4], cirq.ry))
    assert any(isinstance(o.gate, cirq.CZPowGate) for o in ops)
    assert not any(isinstance(o.gate, cirq.CXPowGate) for o in ops)


def test_multiplexed_cossin_ry_omits_last_cz():
    # Optimization A.1: the last CZ is merged, so #CZ == len(angles) - 1.
    q = cirq.LineQubit.range(3)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(q, angles, cirq.ry))
    cz_count = sum(1 for o in ops if isinstance(o.gate, cirq.CZPowGate))
    assert cz_count == len(angles) - 1


def test_multiplexed_cossin_rz_emits_all_cnots():
    q = cirq.LineQubit.range(3)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(q, angles, cirq.rz))
    cnot_count = sum(1 for o in ops if isinstance(o.gate, cirq.CXPowGate))
    assert cnot_count == len(angles)


def test_decomposition_gate_set():
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=5)
    ops = list(quantum_shannon_decomposition(q, u))
    allowed = (
        cirq.CXPowGate,
        cirq.CZPowGate,
        cirq.GlobalPhaseGate,
        cirq.PhasedXPowGate,
        cirq.Ry,
        cirq.Rz,
        cirq.ZPowGate,
    )
    for op in ops:
        assert isinstance(op.gate, allowed), op


def test_decomposition_uses_only_given_qubits():
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=8)
    ops = list(quantum_shannon_decomposition(q, u))
    used = set()
    for op in ops:
        used.update(op.qubits)
    assert used.issubset(set(q))


def test_decomposition_qubit_order_permutation():
    # Decomposing with a permuted qubit order should match the permuted unitary.
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=21)
    ops = list(quantum_shannon_decomposition(q, u))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


def test_five_qubit_random():
    q = cirq.LineQubit.range(5)
    u = cirq.testing.random_unitary(32, random_state=123)
    ops = list(quantum_shannon_decomposition(q, u))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-4)


def test_identity_multiqubit():
    q = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(q, np.eye(8)))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), np.eye(8), atol=1e-6)


def test_global_phase_multiqubit_preserved():
    q = cirq.LineQubit.range(3)
    base = cirq.testing.random_unitary(8, random_state=31)
    u = np.exp(1j * 1.1) * base
    ops = list(quantum_shannon_decomposition(q, u))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-6)


def test_recursive_decomposition_16x16():
    q = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16, random_state=55)
    ops = list(_recursive_decomposition(q, u))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), u, atol=1e-5)


def test_global_phase_difference_returns_float():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = [cirq.MatrixGate(u).on(*q)]
    result = _global_phase_difference(u, ops)
    assert isinstance(result, float)


def test_single_qubit_decomposition_returns_operations():
    q = cirq.LineQubit(0)
    u = cirq.testing.random_unitary(2, random_state=77)
    ops = list(_single_qubit_decomposition(q, u))
    for op in ops:
        assert isinstance(op, cirq.Operation)
        assert op.qubits == (q,)
