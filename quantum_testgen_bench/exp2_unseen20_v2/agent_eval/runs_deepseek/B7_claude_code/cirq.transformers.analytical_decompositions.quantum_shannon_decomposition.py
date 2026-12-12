"""Deterministic pytest suite for
cirq.transformers.analytical_decompositions.quantum_shannon_decomposition.

Only the public package is imported (never the read-only source copy).
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import (
    quantum_shannon_decomposition,
)

# Import the module object to reach private helpers by name.
qsd_mod = importlib.import_module(
    "cirq.transformers.analytical_decompositions.quantum_shannon_decomposition"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _circuit_unitary(ops, qubits):
    return cirq.unitary(cirq.Circuit(ops))


def _assert_matches(u: np.ndarray, ops, qubits, atol: float = 1e-6, global_phase: bool = True):
    """Assert decomposed ops reproduce u (optionally up to global phase)."""
    v = _circuit_unitary(ops, qubits)
    assert v.shape == u.shape
    if global_phase:
        assert cirq.allclose_up_to_global_phase(v, u, atol=atol)
    else:
        assert np.allclose(v, u, atol=atol)


def _phase_of(u: np.ndarray, v: np.ndarray):
    """Return the global phase g such that u ~= exp(i g) v (best entry)."""
    i, j = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    return np.angle(u[i, j]) - np.angle(v[i, j])


# ---------------------------------------------------------------------------
# _nth_gray
# ---------------------------------------------------------------------------
def test_nth_gray_values():
    f = qsd_mod._nth_gray
    assert [f(i) for i in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]
    assert f(0) == 0


def test_nth_gray_properties():
    f = qsd_mod._nth_gray
    for n in range(64):
        g = f(n)
        # Gray code consecutive values differ by exactly one bit.
        assert bin(g ^ f(n + 1)).count("1") == 1
        assert g == n ^ (n >> 1)
    # Involutive-ish: gray(n) and n have same parity of set bits => different
    # property: gray is a permutation of 0..2^k-1 on a range.
    assert sorted(f(i) for i in range(16)) == list(range(16))


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition - error conditions
# ---------------------------------------------------------------------------
def test_non_unitary_raises():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="unitary"):
        list(quantum_shannon_decomposition(qubits, np.ones((4, 4))))


def test_scaled_unitary_raises():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="unitary"):
        list(quantum_shannon_decomposition(qubits, 2.0 * np.eye(4)))


def test_non_power_of_two_shape_raises():
    qubits = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match="shape"):
        list(quantum_shannon_decomposition(qubits, np.eye(6)))


def test_non_square_raises():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(qubits, np.eye(4)[:, :3]))


def test_one_by_one_unitary_raises():
    # 1x1 identity is unitary and 1 is a power of two, but the recursive step
    # requires size at least 4.
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="size at least 4"):
        list(quantum_shannon_decomposition(qubits, np.eye(1)))


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition - 1 qubit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "gate",
    [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.T, cirq.S, cirq.rx(0.3), cirq.ry(0.7), cirq.rz(1.1)],
)
def test_single_qubit_gates(gate):
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(gate)
    ops = list(quantum_shannon_decomposition([qubit], u))
    _assert_matches(u, ops, [qubit], atol=1e-7, global_phase=False)


def test_single_qubit_random_global_phase_preserved():
    qubit = cirq.LineQubit(0)
    for seed in range(5):
        u = cirq.testing.random_unitary(2, random_state=seed)
        ops = list(quantum_shannon_decomposition([qubit], u))
        # 2x2 case preserves global phase exactly (not just up to phase).
        _assert_matches(u, ops, [qubit], atol=1e-7, global_phase=False)


def test_single_qubit_extra_qubits_arg_ignored():
    qubit = cirq.LineQubit(0)
    other = cirq.LineQubit(5)
    u = cirq.unitary(cirq.H)
    ops = list(quantum_shannon_decomposition([qubit, other], u))
    _assert_matches(u, ops, [qubit], atol=1e-7, global_phase=False)


# ---------------------------------------------------------------------------
# _single_qubit_decomposition branches
# ---------------------------------------------------------------------------
def test_single_qubit_decomposition_identity_empty():
    qubit = cirq.LineQubit(0)
    ops = list(qsd_mod._single_qubit_decomposition(qubit, np.eye(2)))
    assert ops == []


def test_single_qubit_decomposition_global_phase_only():
    qubit = cirq.LineQubit(0)
    u = np.exp(0.4j) * np.eye(2)
    ops = list(qsd_mod._single_qubit_decomposition(qubit, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
    # GlobalPhaseGate contributes a 1x1 unitary; check the phase directly.
    assert np.isclose(cirq.unitary(cirq.Circuit(ops))[0, 0], np.exp(0.4j), atol=1e-9)


def test_single_qubit_decomposition_z_and_y_branches():
    qubit = cirq.LineQubit(0)
    z_ops = list(qsd_mod._single_qubit_decomposition(qubit, cirq.unitary(cirq.Z)))
    assert len(z_ops) == 1 and isinstance(z_ops[0].gate, cirq.ZPowGate)
    y_ops = list(qsd_mod._single_qubit_decomposition(qubit, cirq.unitary(cirq.Y)))
    assert len(y_ops) == 1 and isinstance(y_ops[0].gate, cirq.YPowGate)


def test_single_qubit_decomposition_zero_diagonal_branch():
    qubit = cirq.LineQubit(0)
    # X has zero diagonal => exercises the |u[0,0]| < 1e-9 branch.
    u = cirq.unitary(cirq.X)
    ops = list(qsd_mod._single_qubit_decomposition(qubit, u))
    _assert_matches(u, ops, [qubit], atol=1e-9, global_phase=False)


def test_single_qubit_decomposition_random_many():
    qubit = cirq.LineQubit(0)
    for seed in range(20):
        u = cirq.testing.random_unitary(2, random_state=seed)
        ops = list(qsd_mod._single_qubit_decomposition(qubit, u))
        _assert_matches(u, ops, [qubit], atol=1e-9, global_phase=False)


# ---------------------------------------------------------------------------
# _recursive_decomposition
# ---------------------------------------------------------------------------
def test_recursive_decomposition_size_two_raises():
    qubits = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="size at least 4"):
        list(qsd_mod._recursive_decomposition(qubits, np.eye(2)))


def test_recursive_decomposition_non_power_of_two_raises():
    qubits = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match="shape"):
        list(qsd_mod._recursive_decomposition(qubits, np.eye(6)))


def test_recursive_decomposition_four_is_matrix_gate():
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=1)
    ops = list(qsd_mod._recursive_decomposition(qubits, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    assert ops[0].qubits == tuple(qubits)
    assert np.allclose(cirq.unitary(ops[0]), u, atol=1e-9)


def test_recursive_decomposition_larger():
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=2)
    ops = list(qsd_mod._recursive_decomposition(qubits, u))
    _assert_matches(u, ops, qubits, atol=1e-6)


# ---------------------------------------------------------------------------
# _multiplexed_cossin
# ---------------------------------------------------------------------------
def test_multiplexed_cossin_ry_uses_cz_and_skips_last():
    qubits = cirq.LineQubit.range(3)
    angles = [0.5, -0.25, 0.75, 0.125]
    ops = list(qsd_mod._multiplexed_cossin(qubits, angles, cirq.ry))
    cnots = [o for o in ops if isinstance(o.gate, cirq.CZPowGate)]
    # For ry the final select gate is omitted (merged later).
    assert len(cnots) == len(angles) - 1
    assert all(isinstance(o.gate, (cirq.Ry, cirq.CZPowGate)) for o in ops)


def test_multiplexed_cossin_rz_uses_cnot_and_full():
    qubits = cirq.LineQubit.range(3)
    angles = [0.5, -0.25, 0.75, 0.125]
    ops = list(qsd_mod._multiplexed_cossin(qubits, angles, cirq.rz))
    cnots = [o for o in ops if isinstance(o.gate, cirq.CXPowGate)]
    assert len(cnots) == len(angles)
    assert all(isinstance(o.gate, (cirq.Rz, cirq.CXPowGate)) for o in ops)


def test_multiplexed_cossin_zero_angles_no_rotation():
    qubits = cirq.LineQubit.range(2)
    ops = list(qsd_mod._multiplexed_cossin(qubits, [0.0, 0.0], cirq.rz))
    # All rotations are zero, only CNOTs remain.
    assert all(isinstance(o.gate, cirq.CXPowGate) for o in ops)


def test_multiplexed_cossin_rotation_values():
    qubits = cirq.LineQubit.range(2)
    angles = [0.3, -0.7]
    ops = list(qsd_mod._multiplexed_cossin(qubits, angles, cirq.rz))
    rots = [o for o in ops if isinstance(o.gate, cirq.Rz)]
    # First rotation = sum of angles * 2/len = (0.3-0.7) = -0.4
    assert np.isclose(rots[0].gate._rads, -0.4, atol=1e-9)
    assert rots[0].qubits == (qubits[0],)


# ---------------------------------------------------------------------------
# _msb_demuxer
# ---------------------------------------------------------------------------
def test_msb_demuxer_hermitian_branch():
    qubits = cirq.LineQubit.range(3)
    a = cirq.testing.random_unitary(4, random_state=11)
    # u1 @ u2^dag == I is Hermitian -> uses eigh path.
    ops = list(qsd_mod._msb_demuxer(qubits, a, a))
    assert len(ops) > 0


def test_msb_demuxer_general_branch():
    qubits = cirq.LineQubit.range(3)
    a = cirq.testing.random_unitary(4, random_state=11)
    b = cirq.testing.random_unitary(4, random_state=12)
    ops = list(qsd_mod._msb_demuxer(qubits, a, b))
    assert len(ops) > 0
    # Reconstruct the full multiplexed matrix [a,0;0,b] from the ops.
    circuit = cirq.Circuit(ops)
    v = cirq.unitary(circuit)
    target = np.zeros((8, 8), dtype=np.complex128)
    target[:4, :4] = a
    target[4:, 4:] = b
    assert cirq.allclose_up_to_global_phase(v, target, atol=1e-5)


# ---------------------------------------------------------------------------
# _TwoQubitGate helper
# ---------------------------------------------------------------------------
def test_two_qubit_gate_helper():
    m = np.eye(4)
    g = qsd_mod._TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    assert g.matrix is m


# ---------------------------------------------------------------------------
# _global_phase_difference
# ---------------------------------------------------------------------------
def test_global_phase_difference_zero():
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(cirq.H)
    ops = list(qsd_mod._single_qubit_decomposition(qubit, u))
    assert np.isclose(qsd_mod._global_phase_difference(u, ops), 0.0, atol=1e-9)


def test_global_phase_difference_nonzero():
    qubit = cirq.LineQubit(0)
    base = cirq.unitary(cirq.H)
    phased = np.exp(0.7j) * base
    ops = list(qsd_mod._single_qubit_decomposition(qubit, base))
    diff = qsd_mod._global_phase_difference(phased, ops)
    assert np.isclose(diff, 0.7, atol=1e-9)


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition - 2 qubits
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "gate",
    [cirq.CNOT, cirq.CZ, cirq.SWAP, cirq.ISWAP, cirq.CNOT**0.5, cirq.XX**0.3],
)
def test_two_qubit_known_gates(gate):
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(gate)
    ops = list(quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits, atol=1e-6)


def test_two_qubit_random_preserves_global_phase():
    qubits = cirq.LineQubit.range(2)
    for seed in range(5):
        u = cirq.testing.random_unitary(4, random_state=seed)
        ops = list(quantum_shannon_decomposition(qubits, u))
        v = _circuit_unitary(ops, qubits)
        assert np.allclose(u, v, atol=1e-6)


def test_two_qubit_identity_empty():
    qubits = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition(qubits, np.eye(4)))
    assert ops == []


def test_two_qubit_only_supported_gate_types():
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=99)
    ops = list(quantum_shannon_decomposition(qubits, u))
    allowed = (
        cirq.CZPowGate,
        cirq.CXPowGate,
        cirq.GlobalPhaseGate,
        cirq.PhasedXPowGate,
        cirq.Rz,
        cirq.Ry,
        cirq.ZPowGate,
        cirq.YPowGate,
    )
    for o in ops:
        assert isinstance(o.gate, allowed), o


# ---------------------------------------------------------------------------
# quantum_shannon_decomposition - 3+ qubits
# ---------------------------------------------------------------------------
def test_three_qubit_random():
    qubits = cirq.LineQubit.range(3)
    for seed in range(3):
        u = cirq.testing.random_unitary(8, random_state=seed)
        ops = list(quantum_shannon_decomposition(qubits, u))
        _assert_matches(u, ops, qubits, atol=1e-6, global_phase=False)


def test_three_qubit_diagonal_and_controlled():
    qubits = cirq.LineQubit.range(3)
    # Diagonal unitary in the 3-qubit space.
    diag = np.diag(np.exp(1j * np.linspace(0.1, 1.2, 8)))
    ops = list(quantum_shannon_decomposition(qubits, diag))
    _assert_matches(diag, ops, qubits, atol=1e-6)

    # Controlled-H on the two least significant qubits (2 controls).
    ch = cirq.ControlledGate(cirq.H, num_controls=2)
    u = cirq.unitary(ch.on(*qubits))
    ops = list(quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits, atol=1e-6)


def test_three_qubit_ghz_like_and_toffoli():
    qubits = cirq.LineQubit.range(3)
    for gate in [cirq.CCX, cirq.unitary(cirq.CCX), cirq.CSWAP]:
        u = gate if isinstance(gate, np.ndarray) else cirq.unitary(gate)
        ops = list(quantum_shannon_decomposition(qubits, u))
        _assert_matches(u, ops, qubits, atol=1e-6)


def test_four_qubit_random():
    qubits = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16, random_state=7)
    ops = list(quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits, atol=1e-5)


def test_qubit_order_matters():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = list(quantum_shannon_decomposition(qubits, u))
    v = _circuit_unitary(ops, qubits)
    assert np.allclose(v, u, atol=1e-6)
    # CNOT is not symmetric: reversing order gives the other chirality.
    reversed_cnot = cirq.unitary(cirq.Circuit(cirq.CNOT(cirq.LineQubit(1), cirq.LineQubit(0))))
    assert not np.allclose(v, reversed_cnot, atol=1e-3)


def test_atol_is_forwarded():
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=4)
    # Loose atol still produces a valid decomposition.
    ops = list(quantum_shannon_decomposition(qubits, u, atol=1e-3))
    _assert_matches(u, ops, qubits, atol=1e-3)


def test_returns_iterable_not_materialized_circuit():
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=0)
    result = quantum_shannon_decomposition(qubits, u)
    # It's a generator/iterable supporting iteration.
    ops = list(result)
    assert len(ops) > 0
    for o in ops:
        assert isinstance(o, cirq.Operation)
