"""Deterministic pytest suite for
``cirq.transformers.analytical_decompositions.quantum_shannon_decomposition``.

The module under test is imported from the installed ``cirq`` package (never from
``target_source_readonly``).  Tests cover the public decomposition entry point as
well as the private helpers that implement the individual algorithmic stages.

All randomness is seeded so the suite is fully deterministic.
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest
from scipy.linalg import block_diag

import cirq

# Import the *installed* submodule.  Note: ``cirq.transformers.analytical_decompositions``
# re-exports the function ``quantum_shannon_decomposition``, so ``import ... as`` would
# bind the function instead of the module; ``importlib`` unambiguously gives the module.
qsd = importlib.import_module(
    "cirq.transformers.analytical_decompositions.quantum_shannon_decomposition"
)

ATOL = 1e-8


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _ops_unitary(ops, qubits) -> np.ndarray:
    """Unitary of ``ops`` in the computational basis ordered by ``qubits``."""
    return cirq.Circuit(ops).unitary(qubit_order=list(qubits))


def _assert_matches(u: np.ndarray, ops, qubits, atol: float = ATOL) -> np.ndarray:
    """Assert the decomposition reproduces ``u`` *including* global phase."""
    actual = _ops_unitary(ops, qubits)
    assert actual.shape == u.shape
    np.testing.assert_allclose(actual, u, atol=atol)
    return actual


def _random_unitary(n: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(n, random_state=seed)


def _multiplexed_expected(angles, rot_func, num_qubits: int) -> np.ndarray:
    """Reference operator for a rotation multiplexed on ``num_qubits - 1`` controls.

    For every control-register value ``c`` the main (most significant) qubit gets
    ``rot_func(2 * angles[c])``.  The returned matrix uses cirq's big-endian qubit
    ordering where the main qubit is the most significant one.
    """
    n_angles = len(angles)
    dim = 2 * n_angles
    expected = np.zeros((dim, dim), dtype=np.complex128)
    for c, angle in enumerate(angles):
        block = cirq.unitary(rot_func(2 * angle))
        for m in range(2):
            for mp in range(2):
                expected[m * n_angles + c, mp * n_angles + c] = block[m, mp]
    return expected


# --------------------------------------------------------------------------------------
# Public API: shape / return type / laziness
# --------------------------------------------------------------------------------------


def test_returns_lazy_generator():
    u = np.eye(2)
    result = qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], u)
    assert inspect.isgenerator(result)
    # A lazy generator defers the validation error until it is consumed.
    bad = np.array([[1.0, 0.0], [0.0, 2.0]])
    generator = qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], bad)
    with pytest.raises(ValueError, match="unitary"):
        list(generator)


def test_default_atol_signature():
    params = inspect.signature(qsd.quantum_shannon_decomposition).parameters
    assert list(params) == ["qubits", "u", "atol"]
    assert params["atol"].default == 1e-8


# --------------------------------------------------------------------------------------
# Public API: reconstruction (global phase preserved) for 1..4 qubits
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
def test_random_unitary_reconstruction(n_qubits):
    qubits = cirq.LineQubit.range(n_qubits)
    u = _random_unitary(2**n_qubits, seed=1000 + n_qubits)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u, atol=ATOL))
    _assert_matches(u, ops, qubits)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_reconstruction_is_stable_across_seeds_two_qubits(seed):
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=seed)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits)


@pytest.mark.parametrize(
    "u",
    [
        cirq.unitary(cirq.X),
        cirq.unitary(cirq.Y),
        cirq.unitary(cirq.Z),
        cirq.unitary(cirq.H),
        cirq.unitary(cirq.S),
        cirq.unitary(cirq.T),
        cirq.unitary(cirq.rz(0.7)),
        cirq.unitary(cirq.ry(-0.4)),
        cirq.unitary(cirq.rx(1.3)),
        np.exp(1j * 0.9) * np.eye(2),
        -np.eye(2),
        np.eye(2),
    ],
    ids=lambda u: f"det={np.linalg.det(u):.3f}",
)
def test_known_single_qubit_unitaries(u):
    qubit = cirq.LineQubit(2)
    ops = list(qsd.quantum_shannon_decomposition([qubit], u))
    _assert_matches(u, ops, [qubit])


@pytest.mark.parametrize(
    "u",
    [
        cirq.unitary(cirq.CNOT),
        cirq.unitary(cirq.CZ),
        cirq.unitary(cirq.SWAP),
        cirq.unitary(cirq.ISWAP),
        np.kron(cirq.unitary(cirq.H), cirq.unitary(cirq.T)),
        np.exp(1j * 1.2) * np.eye(4),
        np.eye(4),
    ],
    ids=["cnot", "cz", "swap", "iswap", "kron", "global_phase", "identity"],
)
def test_known_two_qubit_unitaries(u):
    qubits = cirq.LineQubit.range(2)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits)


@pytest.mark.parametrize("n_qubits", [2, 3])
def test_reconstruction_of_circuit_derived_unitary(n_qubits):
    """A unitary produced by a real circuit decomposes back to the same matrix."""
    qubits = cirq.LineQubit.range(n_qubits)
    circuit = cirq.Circuit(
        cirq.H(qubits[0]),
        cirq.CNOT(qubits[0], qubits[1]) if n_qubits > 1 else cirq.I(qubits[0]),
        cirq.T(qubits[-1]),
        cirq.rx(0.37)(qubits[0]),
    )
    if n_qubits > 2:
        circuit.append(cirq.CZ(qubits[1], qubits[2]))
        circuit.append(cirq.ry(-0.8)(qubits[1]))
    u = circuit.unitary(qubit_order=qubits)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    _assert_matches(u, ops, qubits)


def test_tighter_atol_does_not_change_well_conditioned_result():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=123)
    loose = list(qsd.quantum_shannon_decomposition(qubits, u, atol=1e-6))
    tight = list(qsd.quantum_shannon_decomposition(qubits, u, atol=1e-12))
    np.testing.assert_allclose(_ops_unitary(loose, qubits), _ops_unitary(tight, qubits), atol=1e-9)


def test_global_phase_is_preserved_exactly():
    qubits = cirq.LineQubit.range(3)
    base = _random_unitary(8, seed=11)
    phase = np.exp(1j * 0.876)
    ops = list(qsd.quantum_shannon_decomposition(qubits, phase * base))
    actual = _assert_matches(phase * base, ops, qubits)
    # The phase really is kept: a naive decomposition would only match up to a scalar.
    ratio = np.vdot(base.ravel(), actual.ravel()) / np.vdot(base.ravel(), base.ravel())
    assert np.isclose(ratio, phase, atol=1e-7)


def test_decomposition_does_not_leave_matrix_gates():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=7)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    assert ops, "non-trivial decomposition must produce operations"
    assert all(isinstance(op, cirq.Operation) for op in ops)
    assert not any(isinstance(op.gate, cirq.MatrixGate) for op in ops)


def test_all_gates_belong_to_documented_gate_set():
    allowed = (
        cirq.GlobalPhaseGate,
        cirq.ZPowGate,
        cirq.YPowGate,
        cirq.XPowGate,
        cirq.CZPowGate,
        cirq.CXPowGate,
        cirq.PhasedXPowGate,
        cirq.PhasedXZGate,
    )
    qubits = cirq.LineQubit.range(3)
    for seed in range(3):
        u = _random_unitary(8, seed=seed)
        ops = list(qsd.quantum_shannon_decomposition(qubits, u))
        for op in ops:
            assert isinstance(op.gate, allowed), f"unexpected gate {op.gate!r}"


def test_operations_only_act_on_requested_qubits():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=5)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    allowed_qubits = set(qubits)
    for op in ops:
        assert set(op.qubits) <= allowed_qubits


@pytest.mark.parametrize(
    "qubits",
    [
        [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1), cirq.GridQubit(1, 0)],
        [cirq.NamedQubit("alpha"), cirq.NamedQubit("beta")],
        [cirq.LineQubit(3), cirq.LineQubit(10)],
    ],
    ids=["grid", "named", "sparse_line"],
)
def test_works_with_various_qubit_types(qubits):
    u = _random_unitary(2 ** len(qubits), seed=99)
    ops = list(qsd.quantum_shannon_decomposition(qubits, u))
    assert all(set(op.qubits) <= set(qubits) for op in ops)
    _assert_matches(u, ops, qubits)


def test_identity_reconstructs_identity_for_multiple_sizes():
    for n_qubits in (1, 2, 3):
        qubits = cirq.LineQubit.range(n_qubits)
        ops = list(qsd.quantum_shannon_decomposition(qubits, np.eye(2**n_qubits)))
        _assert_matches(np.eye(2**n_qubits), ops, qubits)


# --------------------------------------------------------------------------------------
# Public API: error conditions
# --------------------------------------------------------------------------------------


def test_non_unitary_matrix_raises_value_error():
    qubits = cirq.LineQubit.range(2)
    non_unitary = np.diag([1.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="unitary"):
        list(qsd.quantum_shannon_decomposition(qubits, non_unitary))


def test_non_unitary_single_qubit_raises_value_error():
    with pytest.raises(ValueError, match="unitary"):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], np.array([[1.0, 0], [0, 2]])))


def test_non_power_of_two_shape_raises_value_error():
    # A 3x3 identity is unitary, so the shape check is what fires.
    with pytest.raises(ValueError, match=r"2\^n x 2\^n"):
        list(qsd.quantum_shannon_decomposition(cirq.LineQubit.range(2), np.eye(3)))


def test_non_square_matrix_raises_value_error():
    bad = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        list(qsd.quantum_shannon_decomposition(cirq.LineQubit.range(2), bad))


def test_one_by_one_matrix_is_rejected_by_recursive_step():
    with pytest.raises(ValueError, match="at least 4"):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], np.eye(1)))


def test_wrong_number_of_qubits_for_matrix_size_raises():
    # 4x4 needs two qubits; giving one makes MatrixGate reject the qubit count.
    with pytest.raises(ValueError):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], np.eye(4)))


def test_single_qubit_matrix_with_no_qubits_raises_index_error():
    with pytest.raises(IndexError):
        list(qsd.quantum_shannon_decomposition([], np.eye(2)))


def test_atol_is_forwarded_to_unitarity_check():
    # An off-diagonal perturbation of size 1e-6 is non-unitary at the default
    # tolerance but passes with a looser atol.  A 2x2 input takes the single-qubit
    # branch, so no MatrixGate re-validation gets in the way.
    u = np.eye(2, dtype=np.complex128)
    u[0, 1] = 1e-6
    with pytest.raises(ValueError, match="unitary"):
        list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], u, atol=1e-8))
    ops = list(qsd.quantum_shannon_decomposition([cirq.LineQubit(0)], u, atol=1e-4))
    assert isinstance(ops, list)


# --------------------------------------------------------------------------------------
# Helper: _single_qubit_decomposition
# --------------------------------------------------------------------------------------


def test_single_qubit_decomposition_generic_produces_three_ops():
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(cirq.PhasedXPowGate(phase_exponent=0.3, exponent=0.4))
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    assert len(ops) == 3
    assert isinstance(ops[0].gate, cirq.ZPowGate)
    assert isinstance(ops[1].gate, cirq.YPowGate)
    assert isinstance(ops[2].gate, cirq.ZPowGate)
    _assert_matches(u, ops, [qubit])


@pytest.mark.parametrize(
    "u, expected_gate_types",
    [
        (cirq.unitary(cirq.ry(0.4)), (cirq.YPowGate,)),
        (-cirq.unitary(cirq.H), (cirq.ZPowGate, cirq.YPowGate)),
        (cirq.unitary(cirq.X), (cirq.ZPowGate, cirq.YPowGate)),
        (cirq.unitary(cirq.Y), (cirq.YPowGate,)),
        (cirq.unitary(cirq.Z), (cirq.ZPowGate,)),
        (cirq.unitary(cirq.S), (cirq.ZPowGate,)),
        (cirq.unitary(cirq.T), (cirq.ZPowGate,)),
        (cirq.unitary(cirq.ZPowGate(exponent=0.25, global_shift=0.3)), (cirq.ZPowGate,)),
        (np.exp(1j * 0.9) * np.eye(2), (cirq.GlobalPhaseGate,)),
        (1j * np.eye(2), (cirq.GlobalPhaseGate,)),
        (np.eye(2), ()),
    ],
    ids=[
        "pure_y",
        "z_then_y",
        "x_gate",
        "y_gate",
        "z_gate",
        "s_gate",
        "t_gate",
        "zpow_global_shift",
        "global_phase",
        "i_global_phase",
        "identity",
    ],
)
def test_single_qubit_decomposition_special_branches(u, expected_gate_types):
    qubit = cirq.LineQubit(0)
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    assert len(ops) == len(expected_gate_types)
    for op, gate_type in zip(ops, expected_gate_types):
        assert isinstance(op.gate, gate_type)
    _assert_matches(u, ops, [qubit])


@pytest.mark.parametrize("seed", range(8))
def test_single_qubit_decomposition_random_preserves_unitary(seed):
    qubit = cirq.LineQubit(0)
    u = _random_unitary(2, seed=500 + seed)
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    _assert_matches(u, ops, [qubit])


def test_single_qubit_decomposition_global_phase_value():
    qubit = cirq.LineQubit(0)
    ops = list(qsd._single_qubit_decomposition(qubit, np.exp(1j * 0.9) * np.eye(2)))
    assert len(ops) == 1
    np.testing.assert_allclose(ops[0].gate.coefficient, np.exp(1j * 0.9), atol=1e-12)


# --------------------------------------------------------------------------------------
# Helper: _recursive_decomposition
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
def test_recursive_decomposition_rejects_small_matrices(n):
    with pytest.raises(ValueError, match="at least 4"):
        list(qsd._recursive_decomposition(cirq.LineQubit.range(2), np.eye(n)))


@pytest.mark.parametrize("n", [3, 6, 12])
def test_recursive_decomposition_rejects_non_power_of_two(n):
    with pytest.raises(ValueError, match=r"2\^n x 2\^n"):
        list(qsd._recursive_decomposition(cirq.LineQubit.range(4), np.eye(n)))


def test_recursive_decomposition_two_qubit_yields_single_matrix_gate():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=21)
    ops = list(qsd._recursive_decomposition(qubits, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    assert ops[0].qubits == tuple(qubits)
    np.testing.assert_allclose(cirq.unitary(ops[0].gate), u, atol=1e-12)


def test_recursive_decomposition_three_qubit_reconstruction():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=22)
    ops = list(qsd._recursive_decomposition(qubits, u))
    assert ops
    _assert_matches(u, ops, qubits)


def test_recursive_decomposition_four_qubit_contains_matrix_gates():
    qubits = cirq.LineQubit.range(4)
    u = _random_unitary(16, seed=23)
    ops = list(qsd._recursive_decomposition(qubits, u))
    assert any(isinstance(op.gate, cirq.MatrixGate) for op in ops)
    _assert_matches(u, ops, qubits, atol=1e-7)


# --------------------------------------------------------------------------------------
# Helper: _msb_demuxer
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_qubits", [3, 4])
def test_msb_demuxer_reconstructs_block_diagonal(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    half = 2 ** (num_qubits - 1)
    u1 = _random_unitary(half, seed=31)
    u2 = _random_unitary(half, seed=32)
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    target = block_diag(u1, u2)
    _assert_matches(target, ops, qubits, atol=1e-7)


def test_msb_demuxer_preserves_hermitian_fast_path():
    # A Hermitian product u1 @ u2^dagger exercises the eigh branch.
    qubits = cirq.LineQubit.range(3)
    u1 = _random_unitary(4, seed=41)
    u2 = u1.copy()  # u1 @ u2^dagger = I is Hermitian
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    _assert_matches(block_diag(u1, u2), ops, qubits, atol=1e-8)


def test_msb_demuxer_degenerate_eigenvalues_triggers_gram_schmidt():
    # A non-Hermitian product with repeated eigenvalues exercises the
    # eig + Gram-Schmidt normalization branch.
    qubits = cirq.LineQubit.range(3)
    u1 = np.diag([1.0, 1.0, 1j, 1j]).astype(np.complex128)
    u2 = np.eye(4)
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    _assert_matches(block_diag(u1, u2), ops, qubits, atol=1e-8)


def test_msb_demuxer_requires_at_least_three_qubits():
    with pytest.raises(ValueError, match="at least 4"):
        list(qsd._msb_demuxer(cirq.LineQubit.range(2), np.eye(2), np.eye(2)))


def test_msb_demuxer_accepts_real_matrices_and_normalizes_dtype():
    qubits = cirq.LineQubit.range(3)
    u1 = np.eye(4, dtype=np.float64)
    u2 = np.eye(4, dtype=np.float64)
    ops = list(qsd._msb_demuxer(qubits, u1, u2))
    _assert_matches(np.eye(8), ops, qubits)


# --------------------------------------------------------------------------------------
# Helper: _multiplexed_cossin
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_qubits", [2, 3, 4])
def test_multiplexed_cossin_rz_is_exact_control_diagonal(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    angles = list(np.linspace(0.1, 0.9, 2 ** (num_qubits - 1)))
    ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.rz))
    actual = _ops_unitary(ops, qubits)
    expected = _multiplexed_expected(angles, cirq.rz, num_qubits)
    np.testing.assert_allclose(actual, expected, atol=1e-10)


@pytest.mark.parametrize("num_qubits", [2, 3, 4])
def test_multiplexed_cossin_ry_differs_by_diagonal_phases(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    angles = list(np.linspace(0.1, 0.9, 2 ** (num_qubits - 1)))
    ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.ry))
    actual = _ops_unitary(ops, qubits)
    expected = _multiplexed_expected(angles, cirq.ry, num_qubits)
    residual = actual @ expected.conj().T
    # The CZ-merge optimization leaves a diagonal matrix with +/-1 entries.
    np.testing.assert_allclose(residual, np.diag(np.diag(residual)), atol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(residual)), np.ones(len(residual)), atol=1e-10)


@pytest.mark.parametrize("num_qubits", [2, 3])
def test_multiplexed_cossin_uses_expected_entangler_counts(num_qubits):
    qubits = cirq.LineQubit.range(num_qubits)
    n_angles = 2 ** (num_qubits - 1)
    angles = list(np.linspace(0.1, 0.9, n_angles))

    ry_ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.ry))
    assert sum(isinstance(op.gate, cirq.CZPowGate) for op in ry_ops) == n_angles - 1
    assert not any(isinstance(op.gate, cirq.CXPowGate) for op in ry_ops)

    rz_ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.rz))
    assert sum(isinstance(op.gate, cirq.CXPowGate) for op in rz_ops) == n_angles
    assert not any(isinstance(op.gate, cirq.CZPowGate) for op in rz_ops)


def test_multiplexed_cossin_first_rotation_is_twice_the_mean_angle():
    qubits = cirq.LineQubit.range(3)
    angles = [0.2, 0.4, 0.6, 0.8]
    ops = list(qsd._multiplexed_cossin(qubits, angles, cirq.ry))
    expected_angle = 2 * float(np.mean(angles))
    np.testing.assert_allclose(cirq.unitary(ops[0]), cirq.unitary(cirq.ry(expected_angle)), atol=1e-10)


def test_multiplexed_cossin_zero_angles_yields_nothing():
    qubits = cirq.LineQubit.range(3)
    ops = list(qsd._multiplexed_cossin(qubits, [0.0, 0.0, 0.0, 0.0], cirq.ry))
    # All rotations vanish, only the CZ merge gates remain (N - 1 of them).
    assert all(isinstance(op.gate, cirq.CZPowGate) for op in ops)
    assert len(ops) == 3


def test_multiplexed_cossin_single_qubit_ry_doubles_angle():
    qubit = cirq.LineQubit(0)
    ops = list(qsd._multiplexed_cossin([qubit], [0.3], cirq.ry))
    assert len(ops) == 1
    np.testing.assert_allclose(cirq.unitary(ops[0]), cirq.unitary(cirq.ry(0.6)), atol=1e-12)


def test_multiplexed_cossin_single_qubit_rz_needs_a_control():
    # With a single qubit there is no control line for the CNOT used by the rz path.
    with pytest.raises(IndexError):
        list(qsd._multiplexed_cossin([cirq.LineQubit(0)], [0.3], cirq.rz))


def test_multiplexed_cossin_empty_angles_yields_nothing():
    qubits = cirq.LineQubit.range(3)
    assert list(qsd._multiplexed_cossin(qubits, [], cirq.rz)) == []


# --------------------------------------------------------------------------------------
# Helper: _global_phase_difference
# --------------------------------------------------------------------------------------


def test_global_phase_difference_matching_is_zero():
    assert np.isclose(qsd._global_phase_difference(np.eye(4), []), 0.0, atol=1e-12)


def test_global_phase_difference_detects_scalar_phase():
    assert np.isclose(qsd._global_phase_difference(np.exp(1j * 0.7) * np.eye(4), []), 0.7, atol=1e-12)


def test_global_phase_difference_minus_identity_is_pi():
    result = qsd._global_phase_difference(-np.eye(4), [])
    assert np.isclose(abs(result), np.pi, atol=1e-12)


def test_global_phase_difference_with_real_operations():
    qubit = cirq.LineQubit(0)
    u = cirq.unitary(cirq.X)
    assert np.isclose(qsd._global_phase_difference(u, [cirq.X(qubit)]), 0.0, atol=1e-12)


def test_global_phase_difference_with_negative_operation():
    qubit = cirq.LineQubit(0)
    u = -cirq.unitary(cirq.X)
    result = qsd._global_phase_difference(u, [cirq.X(qubit)])
    assert np.isclose(abs(result), np.pi, atol=1e-12)


def test_global_phase_difference_of_own_single_qubit_decomposition():
    qubit = cirq.LineQubit(0)
    u = _random_unitary(2, seed=77)
    ops = list(qsd._single_qubit_decomposition(qubit, u))
    assert np.isclose(qsd._global_phase_difference(u, ops), 0.0, atol=1e-12)


# --------------------------------------------------------------------------------------
# Helper: _nth_gray and _TwoQubitGate
# --------------------------------------------------------------------------------------


def test_nth_gray_known_values():
    expected = [0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8]
    assert [qsd._nth_gray(i) for i in range(len(expected))] == expected


def test_nth_gray_is_a_permutation_and_single_bit_transitions():
    for order in (1, 2, 3, 4, 5):
        limit = 2**order
        codes = [qsd._nth_gray(i) for i in range(limit)]
        assert sorted(codes) == list(range(limit))
        for i in range(limit - 1):
            xor = qsd._nth_gray(i) ^ qsd._nth_gray(i + 1)
            assert xor > 0 and (xor & (xor - 1)) == 0


def test_two_qubit_gate_container_is_mutable():
    matrix = np.eye(4)
    gate = qsd._TwoQubitGate(location=2, matrix=matrix)
    assert gate.location == 2
    np.testing.assert_allclose(gate.matrix, matrix)
    # The public algorithm mutates ``matrix`` in place, so the container must be mutable.
    replacement = np.diag([1.0, 1.0, 1.0, -1.0])
    gate.matrix = replacement
    np.testing.assert_allclose(gate.matrix, replacement)
