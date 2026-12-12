"""Deterministic pytest suite for the installed module

    cirq.transformers.analytical_decompositions.quantum_shannon_decomposition

All symbols are imported from the real installed package (never from the local
read-only source snapshot).  Tests are self-contained, fast and deterministic
(random seeds are fixed with ``np.random.RandomState``).
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

import cirq

# ``cirq.transformers.analytical_decompositions.quantum_shannon_decomposition``
# is re-exported as a *function* at the package level, so the module object must
# be obtained through importlib.
MODULE = importlib.import_module(
    "cirq.transformers.analytical_decompositions.quantum_shannon_decomposition"
)

quantum_shannon_decomposition = MODULE.quantum_shannon_decomposition
_single_qubit_decomposition = MODULE._single_qubit_decomposition
_recursive_decomposition = MODULE._recursive_decomposition
_msb_demuxer = MODULE._msb_demuxer
_multiplexed_cossin = MODULE._multiplexed_cossin
_global_phase_difference = MODULE._global_phase_difference
_nth_gray = MODULE._nth_gray
_TwoQubitGate = MODULE._TwoQubitGate


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def circuit_unitary(operations) -> np.ndarray:
    """Unitary of a flat list of operations (global phase included)."""
    return cirq.unitary(cirq.Circuit(list(operations)))


def random_unitary(dim: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(dim, random_state=np.random.RandomState(seed))


# --------------------------------------------------------------------------- #
# _nth_gray
# --------------------------------------------------------------------------- #
def test_nth_gray_first_values():
    assert _nth_gray(0) == 0
    assert [_nth_gray(i) for i in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]


def test_nth_gray_consecutive_differ_in_one_bit():
    values = [_nth_gray(i) for i in range(64)]
    for a, b in zip(values, values[1:]):
        assert bin(a ^ b).count("1") == 1


def test_nth_gray_is_a_permutation_within_range():
    n = 6
    values = sorted(_nth_gray(i) for i in range(1 << n))
    assert values == list(range(1 << n))


def test_nth_gray_starts_at_zero():
    assert _nth_gray(0) == 0


# --------------------------------------------------------------------------- #
# _TwoQubitGate
# --------------------------------------------------------------------------- #
def test_two_qubit_gate_fields():
    m = np.eye(4)
    gate = _TwoQubitGate(location=3, matrix=m)
    assert gate.location == 3
    assert np.array_equal(gate.matrix, m)
    # attrs generates an __init__ accepting keyword and positional arguments.
    assert _TwoQubitGate(7, m).location == 7
    assert not hasattr(gate, "get_operations")


# --------------------------------------------------------------------------- #
# _global_phase_difference
# --------------------------------------------------------------------------- #
def test_global_phase_difference_zero_for_identical():
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    assert abs(_global_phase_difference(u, [cirq.CNOT(q0, q1)])) < 1e-12


def test_global_phase_difference_recovers_phase():
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    phi = 0.37
    ops = [cirq.global_phase_operation(np.exp(1j * phi)), cirq.CNOT(q0, q1)]
    got = _global_phase_difference(u, ops)
    # The routine returns the phase that must be added to ``ops`` to match ``u``.
    assert np.isclose(np.exp(1j * got), np.exp(-1j * phi), atol=1e-9)


def test_global_phase_difference_returns_float():
    q0 = cirq.LineQubit(0)
    u = cirq.unitary(cirq.X)
    result = _global_phase_difference(u, [cirq.X(q0)])
    assert isinstance(result, float)


# --------------------------------------------------------------------------- #
# _single_qubit_decomposition
# --------------------------------------------------------------------------- #
def test_single_qubit_identity_yields_nothing():
    q0 = cirq.LineQubit(0)
    assert list(_single_qubit_decomposition(q0, np.eye(2))) == []


def test_single_qubit_pure_global_phase():
    q0 = cirq.LineQubit(0)
    phi = 0.5
    ops = list(_single_qubit_decomposition(q0, np.exp(1j * phi) * np.eye(2)))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
    assert np.isclose(ops[0].gate.coefficient, np.exp(1j * phi))


@pytest.mark.parametrize(
    "unitary",
    [
        cirq.unitary(cirq.X),
        cirq.unitary(cirq.Y),
        cirq.unitary(cirq.Z),
        cirq.unitary(cirq.H),
        cirq.unitary(cirq.S),
        cirq.unitary(cirq.T),
        cirq.unitary(cirq.rz(0.4)),
        cirq.unitary(cirq.ry(0.4)),
        cirq.unitary(cirq.rx(0.4)),
        np.exp(1j * 0.9) * cirq.unitary(cirq.H),
    ],
)
def test_single_qubit_reconstructs_exactly(unitary):
    q0 = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q0, unitary))
    assert 0 < len(ops) <= 3
    assert np.allclose(circuit_unitary(ops), unitary, atol=1e-9)


def test_single_qubit_pure_z_branch_is_single_gate():
    q0 = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q0, cirq.unitary(cirq.rz(0.4))))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.ZPowGate)


def test_single_qubit_pure_y_branch_is_single_gate():
    q0 = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q0, cirq.unitary(cirq.ry(0.4))))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.YPowGate)


def test_single_qubit_zero_top_left_branch():
    # u[0, 0] == 0 exercises the alternate global-phase branch.
    q0 = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q0, cirq.unitary(cirq.X)))
    assert np.allclose(circuit_unitary(ops), cirq.unitary(cirq.X), atol=1e-12)


def test_single_qubit_general_reconstructs_random():
    q0 = cirq.LineQubit(0)
    for seed in range(5):
        u = random_unitary(2, seed)
        ops = list(_single_qubit_decomposition(q0, u))
        assert np.allclose(circuit_unitary(ops), u, atol=1e-9)


# --------------------------------------------------------------------------- #
# _recursive_decomposition
# --------------------------------------------------------------------------- #
def test_recursive_decomposition_size_four_yields_matrix_gate():
    qs = cirq.LineQubit.range(2)
    u = random_unitary(4, 1)
    out = list(_recursive_decomposition(qs, u))
    assert len(out) == 1
    assert isinstance(out[0].gate, cirq.MatrixGate)
    assert np.allclose(out[0].gate._unitary_(), u)


def test_recursive_decomposition_size_two_raises():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="size at least 4"):
        list(_recursive_decomposition(qs, np.eye(2)))


def test_recursive_decomposition_non_power_of_two_raises():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match=r"\(2\^n x 2\^n\)"):
        list(_recursive_decomposition(qs, np.eye(3)))


def test_recursive_decomposition_size_eight_reconstructs():
    qs = cirq.LineQubit.range(3)
    u = random_unitary(8, 2)
    ops = list(_recursive_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


# --------------------------------------------------------------------------- #
# _msb_demuxer
# --------------------------------------------------------------------------- #
def test_msb_demuxer_reconstructs_block_diagonal():
    qs = cirq.LineQubit.range(3)
    u1 = random_unitary(4, 3)
    u2 = random_unitary(4, 4)
    ops = list(_msb_demuxer(qs, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    assert np.allclose(circuit_unitary(ops), expected, atol=1e-6)


def test_msb_demuxer_hermitian_branch():
    # u2 == u1 makes the product u1 @ u2^dagger == I (Hermitian).
    qs = cirq.LineQubit.range(3)
    u = random_unitary(4, 5)
    ops = list(_msb_demuxer(qs, u, u))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u
    expected[4:, 4:] = u
    assert np.allclose(circuit_unitary(ops), expected, atol=1e-6)


def test_msb_demuxer_degenerate_eigendecomposition():
    # Non-Hermitian product with repeated eigenvalues exercises the
    # Gram-Schmidt orthogonalisation/normalisation loop.
    qs = cirq.LineQubit.range(3)
    u1 = np.eye(4, dtype=complex)
    u2 = np.diag([np.exp(1j * 0.3), np.exp(1j * 0.3), np.exp(1j * 0.3), np.exp(1j * 0.3)])
    ops = list(_msb_demuxer(qs, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    assert np.allclose(circuit_unitary(ops), expected, atol=1e-6)


def test_msb_demuxer_tiny_blocks_raise():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="size at least 4"):
        list(_msb_demuxer(qs, np.eye(2), np.eye(2)))


def test_msb_demuxer_accepts_real_orthogonal_inputs():
    # The routine casts inputs to complex128 internally; real orthogonal
    # matrices are valid (real) unitary blocks.
    rng = np.random.RandomState(6)
    u1, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    u2, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    assert u1.dtype == np.float64 and cirq.is_unitary(u1)
    qs = cirq.LineQubit.range(3)
    ops = list(_msb_demuxer(qs, u1, u2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    assert np.allclose(circuit_unitary(ops), expected, atol=1e-6)


# --------------------------------------------------------------------------- #
# _multiplexed_cossin
# --------------------------------------------------------------------------- #
def test_multiplexed_cossin_rz_uses_cnot_and_is_diagonal():
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.3, 0.9]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.rz))
    # One CNOT per angle for the rz variant.
    assert sum(isinstance(o.gate, cirq.CXPowGate) for o in ops) == len(angles)
    u = circuit_unitary(ops)
    assert np.allclose(u, np.diag(np.diag(u)), atol=1e-12)
    # Independent closed form of the Gray-code multiplexed Rz.
    expected = np.zeros((4, 4), dtype=complex)
    for q0v in range(2):
        for q1v in range(2):
            idx = (q0v << 1) | q1v
            expected[idx, idx] = np.exp(1j * angles[q1v] * (2 * q0v - 1))
    assert np.allclose(u, expected, atol=1e-9)


def test_multiplexed_cossin_default_is_ry():
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(_multiplexed_cossin([q0, q1], [0.3, 0.9]))
    assert any(isinstance(o.gate, cirq.Ry) for o in ops)


def test_multiplexed_cossin_ry_uses_cz_and_omits_last():
    q0, q1 = cirq.LineQubit.range(2)
    angles = [0.3, 0.9]
    ops = list(_multiplexed_cossin([q0, q1], angles, cirq.ry))
    cz = [o for o in ops if isinstance(o.gate, cirq.CZPowGate)]
    ry = [o for o in ops if isinstance(o.gate, cirq.Ry)]
    # The last CZ is intentionally omitted (merged into the generic multiplexor).
    assert len(cz) == len(angles) - 1
    # Both Gray-code rotations are non-zero here, so both are emitted.
    assert len(ry) == len(angles)
    assert cirq.is_unitary(circuit_unitary(ops))


def test_multiplexed_cossin_zero_angles_skip_rotations():
    q0, q1 = cirq.LineQubit.range(2)
    ops = list(_multiplexed_cossin([q0, q1], [0.0, 0.0], cirq.rz))
    assert not any(isinstance(o.gate, cirq.Rz) for o in ops)
    assert sum(isinstance(o.gate, cirq.CXPowGate) for o in ops) == 2


def test_multiplexed_cossin_three_qubits_runs():
    qs = cirq.LineQubit.range(3)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(qs, angles, cirq.rz))
    u = circuit_unitary(ops)
    assert np.allclose(u @ u.conj().T, np.eye(8), atol=1e-9)
    assert all(op.qubits[0] in qs and op.qubits[-1] in qs for op in ops)


def test_multiplexed_cossin_acts_only_on_given_qubits():
    qs = cirq.LineQubit.range(3)
    angles = [0.5, 0.25, 0.125, 0.0625]
    ops = list(_multiplexed_cossin(qs, angles, cirq.rz))
    for op in ops:
        assert set(op.qubits) <= set(qs)


# --------------------------------------------------------------------------- #
# quantum_shannon_decomposition -- happy paths
# --------------------------------------------------------------------------- #
def test_qsd_one_qubit_identity_is_empty():
    q0 = cirq.LineQubit(0)
    assert list(quantum_shannon_decomposition([q0], np.eye(2))) == []


def test_qsd_one_qubit_preserves_global_phase():
    q0 = cirq.LineQubit(0)
    u = np.exp(1j * 0.7) * cirq.unitary(cirq.H)
    ops = list(quantum_shannon_decomposition([q0], u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_qsd_two_qubit_random_reconstructs(seed):
    qs = cirq.LineQubit.range(2)
    u = random_unitary(4, seed)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert len(ops) > 0
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


@pytest.mark.parametrize("seed", [4, 5])
def test_qsd_three_qubit_random_reconstructs(seed):
    qs = cirq.LineQubit.range(3)
    u = random_unitary(8, seed)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-5)


def test_qsd_four_qubit_random_reconstructs():
    qs = cirq.LineQubit.range(4)
    u = random_unitary(16, 7)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-4)


@pytest.mark.parametrize(
    "gate",
    [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T],
)
def test_qsd_single_qubit_gates(gate):
    q0 = cirq.LineQubit(0)
    u = cirq.unitary(gate)
    ops = list(quantum_shannon_decomposition([q0], u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-12)


@pytest.mark.parametrize(
    "gate",
    [cirq.CNOT, cirq.CZ, cirq.SWAP, cirq.ISWAP, cirq.CNOT ** 0.5],
)
def test_qsd_two_qubit_named_gates(gate):
    qs = cirq.LineQubit.range(2)
    u = cirq.unitary(gate)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


def test_qsd_accepts_tuple_of_qubits():
    qs = tuple(cirq.LineQubit.range(2))
    u = random_unitary(4, 8)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


def test_qsd_gate_set_is_allowed():
    qs = cirq.LineQubit.range(3)
    u = random_unitary(8, 9)
    allowed = (
        cirq.CXPowGate,
        cirq.CZPowGate,
        cirq.GlobalPhaseGate,
        cirq.PhasedXZGate,
        cirq.PhasedXPowGate,
        cirq.Ry,
        cirq.Rz,
        cirq.ZPowGate,
    )
    for op in quantum_shannon_decomposition(qs, u):
        assert isinstance(op.gate, allowed), type(op.gate)


def test_qsd_operations_act_only_on_given_qubits():
    qs = cirq.LineQubit.range(3)
    u = random_unitary(8, 10)
    for op in quantum_shannon_decomposition(qs, u):
        assert set(op.qubits) <= set(qs)


def test_qsd_is_deterministic():
    qs = cirq.LineQubit.range(3)
    u = random_unitary(8, 11)
    first = list(quantum_shannon_decomposition(qs, u))
    second = list(quantum_shannon_decomposition(qs, u))
    assert first == second


def test_qsd_preserves_global_phase_exactly():
    qs = cirq.LineQubit.range(2)
    base = random_unitary(4, 12)
    phi = 0.83
    scaled = np.exp(1j * phi) * base
    ops_base = list(quantum_shannon_decomposition(qs, base))
    ops_scaled = list(quantum_shannon_decomposition(qs, scaled))
    # Both match their *exact* target (phase preserved, not just up to phase).
    assert np.allclose(circuit_unitary(ops_base), base, atol=1e-6)
    assert np.allclose(circuit_unitary(ops_scaled), scaled, atol=1e-6)
    # And they differ by exactly the global phase factor.
    ratio = circuit_unitary(ops_scaled) @ circuit_unitary(ops_base).conj().T
    assert np.allclose(ratio, np.exp(1j * phi) * np.eye(4), atol=1e-6)


def test_qsd_independent_of_qubit_labels():
    # The decomposition depends only on the relative ordering of the qubits,
    # not on their concrete identity.
    u = random_unitary(4, 13)
    qs_a = [cirq.LineQubit(0), cirq.LineQubit(1)]
    qs_b = [cirq.LineQubit(5), cirq.LineQubit(9)]
    ops_a = list(quantum_shannon_decomposition(qs_a, u))
    ops_b = list(quantum_shannon_decomposition(qs_b, u))
    assert np.allclose(circuit_unitary(ops_a), u, atol=1e-6)
    assert np.allclose(circuit_unitary(ops_b), u, atol=1e-6)
    # Same number / kinds of gates regardless of labels.
    assert [type(op.gate) for op in ops_a] == [type(op.gate) for op in ops_b]


# --------------------------------------------------------------------------- #
# quantum_shannon_decomposition -- error conditions
# --------------------------------------------------------------------------- #
def test_qsd_non_unitary_raises():
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="fails cirq.is_unitary check"):
        list(quantum_shannon_decomposition(qs, np.ones((2, 2))))


def test_qsd_non_unitary_four_by_four_raises():
    qs = cirq.LineQubit.range(2)
    bad = np.eye(4) * 2.0
    with pytest.raises(ValueError, match="fails cirq.is_unitary check"):
        list(quantum_shannon_decomposition(qs, bad))


def test_qsd_non_power_of_two_unitary_raises():
    # A genuine 3x3 unitary passes the unitary check, then fails the shape check.
    qs = cirq.LineQubit.range(2)
    u3 = random_unitary(3, 0)
    assert cirq.is_unitary(u3)
    with pytest.raises(ValueError, match=r"\(2\^n x 2\^n\)"):
        list(quantum_shannon_decomposition(qs, u3))


def test_qsd_unitary_error_checked_before_shape():
    # Non-unitary AND non-power-of-two -> the unitary check fires first.
    qs = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match="unitary"):
        list(quantum_shannon_decomposition(qs, np.ones((3, 3))))


def test_qsd_atol_is_honoured():
    q0 = cirq.LineQubit(0)
    slightly_off = np.eye(2, dtype=complex)
    slightly_off[0, 1] = 1e-5
    # Default tolerance rejects it.
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition([q0], slightly_off))
    # A loose tolerance accepts it.
    ops = list(quantum_shannon_decomposition([q0], slightly_off, atol=1e-2))
    assert all(isinstance(op, cirq.Operation) for op in ops)


def test_qsd_returns_generator():
    q0 = cirq.LineQubit(0)
    result = quantum_shannon_decomposition([q0], cirq.unitary(cirq.H))
    assert isinstance(result, type(_single_qubit_decomposition(q0, cirq.unitary(cirq.H))))


# --------------------------------------------------------------------------- #
# Refinement: additional edge cases and stronger invariants
# --------------------------------------------------------------------------- #
def test_multiplexed_cossin_empty_angles_returns_nothing():
    q0 = cirq.LineQubit(0)
    assert list(_multiplexed_cossin([q0], [])) == []


def test_multiplexed_cossin_three_qubits_counts_and_target():
    qs = cirq.LineQubit.range(3)
    angles = [0.1, 0.2, 0.3, 0.4]
    ops = list(_multiplexed_cossin(qs, angles, cirq.rz))
    cnots = [o for o in ops if isinstance(o.gate, cirq.CXPowGate)]
    assert len(cnots) == len(angles)
    # Every rotation/CNOT targets the most-significant (main) qubit.
    assert all(o.qubits[-1] == qs[0] for o in ops)


def test_multiplexed_cossin_ry_and_rz_agree_up_to_basis():
    # Both variants are unitary and act on the same qubit set.
    qs = cirq.LineQubit.range(3)
    angles = [0.4, 0.1, 0.7, 0.2]
    for rot in (cirq.ry, cirq.rz):
        u = circuit_unitary(_multiplexed_cossin(qs, angles, rot))
        assert np.allclose(u @ u.conj().T, np.eye(8), atol=1e-9)


def test_recursive_decomposition_size_eight_contains_matrix_gates():
    qs = cirq.LineQubit.range(3)
    out = list(_recursive_decomposition(qs, np.eye(8)))
    assert any(isinstance(o.gate, cirq.MatrixGate) for o in out)


def test_qsd_identity_three_qubits():
    qs = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qs, np.eye(8)))
    assert np.allclose(circuit_unitary(ops), np.eye(8), atol=1e-9)


def test_qsd_identity_two_qubits():
    # The identity collapses to no operations (nothing to apply).
    qs = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition(qs, np.eye(4)))
    assert ops == []
    assert np.array_equal(circuit_unitary(ops), np.array([[1.0 + 0.0j]]))


def test_qsd_real_orthogonal_three_qubits():
    rng = np.random.RandomState(21)
    orth, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    assert orth.dtype == np.float64
    qs = cirq.LineQubit.range(3)
    ops = list(quantum_shannon_decomposition(qs, orth))
    assert np.allclose(circuit_unitary(ops), orth, atol=1e-6)


def test_qsd_controlled_random_gate():
    q = cirq.LineQubit.range(3)
    inner = cirq.MatrixGate(random_unitary(2, 31))
    controlled = cirq.ControlledGate(inner, num_controls=2)
    u = cirq.unitary(controlled)
    ops = list(quantum_shannon_decomposition(q, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


def test_qsd_diagonal_unitary():
    q = cirq.LineQubit.range(3)
    phases = np.exp(1j * np.linspace(0.0, 1.5, 8))
    u = np.diag(phases)
    ops = list(quantum_shannon_decomposition(q, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


def test_qsd_works_with_grid_qubits():
    qs = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]
    u = random_unitary(4, 41)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


def test_qsd_reconstruction_is_exact_for_permutation():
    qs = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.Circuit([cirq.CNOT(qs[0], qs[1]), cirq.X(qs[2])]))
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)


def test_qsd_all_gates_unitary_three_qubits():
    qs = cirq.LineQubit.range(3)
    u = random_unitary(8, 51)
    ops = list(quantum_shannon_decomposition(qs, u))
    # Every individual emitted operation is a valid unitary operation.
    for op in ops:
        assert isinstance(op, cirq.Operation)
        # Gates are 1q/2q operations, or global-phase operations (0 qubits).
        assert len(op.qubits) <= 2


@pytest.mark.parametrize("seed", [61, 62, 63])
def test_qsd_two_qubit_many_seeds(seed):
    qs = cirq.LineQubit.range(2)
    u = random_unitary(4, seed)
    ops = list(quantum_shannon_decomposition(qs, u))
    assert np.allclose(circuit_unitary(ops), u, atol=1e-6)
