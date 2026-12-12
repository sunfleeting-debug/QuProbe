"""Comprehensive, deterministic pytest suite for

``pennylane.ops.op_math.decompositions.controlled_decompositions``.

All symbols are imported from the *installed* package (never from the local
read-only reference file).
"""

import numpy as np
import pytest

import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd


# ---------------------------------------------------------------------------
# Reference matrices and helpers
# ---------------------------------------------------------------------------

X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
HAD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
PHASE = np.diag([1.0, 1j]).astype(complex)  # S gate, real main diagonal


def ops_matrix(ops_list, wire_order):
    """Return the unitary implemented by a list of queued operators."""
    with qp.tape.QuantumTape() as tape:
        for op in ops_list:
            qp.apply(op)
        qp.state()
    return qp.matrix(tape, wire_order=list(wire_order))


def controlled_matrix(op, control_wires, wire_order):
    return qp.matrix(
        qp.ctrl(op, control=Wires(control_wires)), wire_order=list(wire_order)
    )


def assert_global_phase_equal(a, b, atol=1e-8):
    """Assert ``a == exp(i phi) * b`` for some phase ``phi``."""
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    ratio = a[idx] / b[idx]
    assert np.allclose(a, ratio * b, atol=atol), "matrices differ beyond a global phase"


def work_zero_block(matrix, n_work):
    """Block of ``matrix`` with every work wire measured as ``0`` on both sides.

    Assumes the work wires are the least-significant wires in the wire order.
    """
    step = 2 ** n_work
    keep = [i for i in range(matrix.shape[0]) if i % step == 0]
    return matrix[np.ix_(keep, keep)]


def resource_count(resources, op_type):
    """Sum resource counts whose key refers to ``op_type``."""
    return sum(
        count
        for key, count in resources.items()
        if getattr(key, "op_type", key) is op_type
    )


def su2(theta, phi):
    """A generic element of SU(2)."""
    return np.array(
        [
            [np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)],
            [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)],
        ],
        dtype=complex,
    )


# Target-operation factories used across the public API tests.
TARGETS = [
    ("T", lambda w: qp.T(w)),
    ("Hadamard", lambda w: qp.Hadamard(w)),
    ("S", lambda w: qp.S(w)),
    ("PauliZ", lambda w: qp.PauliZ(w)),
    ("RX", lambda w: qp.RX(0.7, w)),
    ("UnitaryY", lambda w: qp.QubitUnitary(Y, w)),
    ("UnitaryHadamard", lambda w: qp.QubitUnitary(HAD, w)),
]
TARGET_IDS = [name for name, _ in TARGETS]


# ---------------------------------------------------------------------------
# Public: ctrl_decomp_bisect
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,builder", TARGETS, ids=TARGET_IDS)
@pytest.mark.parametrize("n_controls", [2, 3, 4])
def test_ctrl_decomp_bisect_matches_controlled(name, builder, n_controls):
    target = builder(n_controls)
    controls = Wires(list(range(n_controls)))
    wire_order = list(range(n_controls + 1))

    decomp = cd.ctrl_decomp_bisect(target, controls)

    assert isinstance(decomp, list)
    assert len(decomp) > 0
    assert all(isinstance(op, Operation) for op in decomp)
    assert np.allclose(
        ops_matrix(decomp, wire_order),
        controlled_matrix(target, controls, wire_order),
        atol=1e-8,
    )


def test_ctrl_decomp_bisect_rejects_multi_qubit_target():
    with pytest.raises(ValueError, match="single-qubit"):
        cd.ctrl_decomp_bisect(qp.CNOT(wires=[0, 1]), Wires([2]))


def test_ctrl_decomp_bisect_is_deterministic():
    op = qp.Hadamard(3)
    first = cd.ctrl_decomp_bisect(op, Wires([0, 1, 2]))
    second = cd.ctrl_decomp_bisect(op, Wires([0, 1, 2]))

    assert [type(o).__name__ for o in first] == [type(o).__name__ for o in second]
    assert [list(o.wires) for o in first] == [list(o.wires) for o in second]


def test_ctrl_decomp_bisect_queues_into_active_context():
    op = qp.T(2)
    with qp.queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_bisect(op, Wires([0, 1]))

    assert len(q.queue) == len(result) > 0


# ---------------------------------------------------------------------------
# Public: ctrl_decomp_zyz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,builder", TARGETS, ids=TARGET_IDS)
def test_ctrl_decomp_zyz_single_control_matches_controlled(name, builder):
    target = builder(1)
    controls = Wires([0])
    wire_order = [0, 1]

    decomp = cd.ctrl_decomp_zyz(target, controls)

    assert isinstance(decomp, list)
    assert all(isinstance(op, Operation) for op in decomp)
    assert np.allclose(
        ops_matrix(decomp, wire_order),
        controlled_matrix(target, controls, wire_order),
        atol=1e-8,
    )


@pytest.mark.parametrize("n_controls", [2, 3])
@pytest.mark.parametrize("work_wire_type", ["borrowed", "zeroed"])
def test_ctrl_decomp_zyz_multi_control_with_work_wires(n_controls, work_wire_type):
    target = qp.RX(0.37, n_controls)
    controls = Wires(list(range(n_controls)))
    work_wires = Wires(list(range(n_controls + 1, n_controls + 3)))
    wire_order = list(range(n_controls + 1))

    decomp = cd.ctrl_decomp_zyz(
        target, controls, work_wires=work_wires, work_wire_type=work_wire_type
    )

    assert np.allclose(
        ops_matrix(decomp, wire_order),
        controlled_matrix(target, controls, wire_order),
        atol=1e-8,
    )


@pytest.mark.parametrize("n_controls", [2, 4])
def test_ctrl_decomp_zyz_multi_control_no_work_wires(n_controls):
    target = qp.Hadamard(n_controls)
    controls = Wires(list(range(n_controls)))
    wire_order = list(range(n_controls + 1))

    decomp = cd.ctrl_decomp_zyz(target, controls)
    assert np.allclose(
        ops_matrix(decomp, wire_order),
        controlled_matrix(target, controls, wire_order),
        atol=1e-8,
    )


def test_ctrl_decomp_zyz_accepts_non_operation_operator():
    # A Sum of a single Pauli is an Operator but not an Operation: exercises the
    # ``else`` branch which directly uses ``zyz_rotation_angles``.
    target = qp.sum(qp.PauliX(1))
    assert isinstance(target, Operator) and not isinstance(target, Operation)
    controls = Wires([0])
    wire_order = [0, 1]

    decomp = cd.ctrl_decomp_zyz(target, controls)

    assert np.allclose(
        ops_matrix(decomp, wire_order),
        controlled_matrix(target, controls, wire_order),
        atol=1e-8,
    )


def test_ctrl_decomp_zyz_handles_operation_without_rot_angles():
    # QubitUnitary is an Operation whose ``single_qubit_rot_angles`` raises
    # NotImplementedError, exercising the ``except`` fallback.
    target = qp.QubitUnitary(PHASE, 1)
    with pytest.raises(NotImplementedError):
        target.single_qubit_rot_angles()
    controls = Wires([0])
    wire_order = [0, 1]

    decomp = cd.ctrl_decomp_zyz(target, controls)

    assert np.allclose(
        ops_matrix(decomp, wire_order),
        controlled_matrix(qp.QubitUnitary(PHASE, 1), controls, wire_order),
        atol=1e-8,
    )


def test_ctrl_decomp_zyz_rejects_multi_qubit_target():
    with pytest.raises(ValueError, match="single-qubit"):
        cd.ctrl_decomp_zyz(qp.CNOT(wires=[0, 1]), Wires([2]))


def test_ctrl_decomp_zyz_rejects_zero_wire_target():
    with pytest.raises(ValueError, match="single-qubit"):
        cd.ctrl_decomp_zyz(qp.GlobalPhase(0.3), Wires([0]))


def test_ctrl_decomp_zyz_skips_zero_angle_rotations():
    # Identity has all ZYZ angles equal to zero: only the two CNOTs remain.
    target = qp.QubitUnitary(np.eye(2, dtype=complex), 1)
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))

    assert [type(o).__name__ for o in decomp] == ["CNOT", "CNOT"]


def test_ctrl_decomp_zyz_is_deterministic():
    op = qp.RX(0.123, 2)
    first = cd.ctrl_decomp_zyz(op, Wires([0, 1]))
    second = cd.ctrl_decomp_zyz(op, Wires([0, 1]))

    assert [type(o).__name__ for o in first] == [type(o).__name__ for o in second]
    assert [list(o.wires) for o in first] == [list(o.wires) for o in second]


def test_ctrl_decomp_zyz_queues_into_active_context():
    op = qp.Hadamard(1)
    with qp.queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_zyz(op, Wires([0]))

    assert len(q.queue) == len(result) > 0


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


def test_ctrl_decomp_bisect_condition():
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 3) is False
    assert cd._ctrl_decomp_bisect_condition(3, 5) is False


def test_single_ctrl_decomp_zyz_condition():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False


def test_multi_ctrl_decomp_zyz_condition():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(2, 3) is False


def test_mcx_many_workers_condition():
    assert cd._mcx_many_workers_condition(num_control_wires=5, num_work_wires=3) is True
    assert cd._mcx_many_workers_condition(num_control_wires=5, num_work_wires=4) is True
    assert cd._mcx_many_workers_condition(num_control_wires=5, num_work_wires=2) is False
    assert cd._mcx_many_workers_condition(num_control_wires=2, num_work_wires=0) is False


def test_mcx_two_workers_condition():
    cond = cd._mcx_two_workers_condition
    assert cond(num_control_wires=4, num_work_wires=2) is True
    assert cond(num_control_wires=5, num_work_wires=1) is True
    assert cond(num_control_wires=5, num_work_wires=0) is False
    assert cond(num_control_wires=6, num_work_wires=1) is False
    assert cond(num_control_wires=2, num_work_wires=2) is False


def test_mcx_one_worker_condition():
    cond = cd._mcx_one_worker_condition
    assert cond(num_control_wires=3, num_work_wires=1) is True
    assert cond(num_control_wires=3, num_work_wires=2) is False
    assert cond(num_control_wires=2, num_work_wires=1) is False


# ---------------------------------------------------------------------------
# Resource functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_controls", [2, 3, 4, 5])
def test_ctrl_decomp_bisect_resources(n_controls):
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=n_controls)

    assert resource_count(res, qp.ops.QubitUnitary) == 4
    assert resource_count(res, qp.ops.Hadamard) == 2
    # Total number of controlled-X blocks is 6 in both the equal and unequal case.
    total_x = resource_count(res, qp.ops.CNOT) + resource_count(res, qp.ops.MultiControlledX)
    assert total_x == 6
    # A single controlled global phase is always present.
    assert resource_count(res, qp.ops.op_math.Controlled) == 1


def test_ctrl_decomp_bisect_resources_equal_and_unequal_sizes():
    even = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    odd = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)

    assert len(even) == 5
    assert len(odd) == 6  # two distinct controlled-X reps when len_k1 != len_k2


def test_single_ctrl_decomp_zyz_resources():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert resource_count(res, qp.ops.RZ) == 3
    assert resource_count(res, qp.ops.RY) == 2
    assert resource_count(res, qp.ops.CNOT) == 2
    assert len(res) == 4


def test_multi_ctrl_decomp_zyz_resources():
    res = cd._multi_ctrl_decomp_zyz_resources(
        num_control_wires=3, num_work_wires=1, work_wire_type="borrowed"
    )
    assert resource_count(res, qp.ops.CRZ) == 3
    assert resource_count(res, qp.ops.CRY) == 2
    total_x = resource_count(res, qp.ops.CNOT) + resource_count(res, qp.ops.MultiControlledX)
    assert total_x == 2
    assert resource_count(res, qp.ops.op_math.Controlled) == 1
    assert len(res) == 4


@pytest.mark.parametrize("n_controls", [3, 4])
def test_mcx_many_workers_resource(n_controls):
    borrowed = cd._mcx_many_workers_resource(
        num_control_wires=n_controls, work_wire_type="borrowed", num_work_wires=n_controls - 2
    )
    assert resource_count(borrowed, qp.ops.Toffoli) == 4 * (n_controls - 2)

    exact = cd._mcx_many_workers_resource(
        num_control_wires=n_controls, work_wire_type="zeroed", num_work_wires=n_controls - 2
    )
    assert resource_count(exact, qp.TemporaryAND) == n_controls - 2
    assert resource_count(exact, qp.ops.Toffoli) == 1

    extra = cd._mcx_many_workers_resource(
        num_control_wires=n_controls, work_wire_type="zeroed", num_work_wires=n_controls + 2
    )
    assert resource_count(extra, qp.TemporaryAND) == n_controls - 2
    assert resource_count(extra, qp.ops.MultiControlledX) == 1


@pytest.mark.parametrize("n_controls", [4, 6])
def test_mcx_two_workers_resource(n_controls):
    is_small = n_controls < 6

    zeroed = cd._mcx_two_workers_resource(n_controls, "zeroed")
    n_ccx = 2 * n_controls - 3
    n_pairs = 2 - is_small
    assert resource_count(zeroed, qp.ops.Toffoli) == n_ccx - 2 * n_pairs
    assert resource_count(zeroed, qp.TemporaryAND) == n_pairs
    assert resource_count(zeroed, qp.ops.X) == (n_ccx - 3 if is_small else n_ccx - 5)

    borrowed = cd._mcx_two_workers_resource(n_controls, "borrowed")
    n_ccx = 4 * n_controls - 8
    assert resource_count(borrowed, qp.ops.Toffoli) == n_ccx
    assert resource_count(borrowed, qp.ops.X) == (n_ccx - 4 if is_small else n_ccx - 8)


@pytest.mark.parametrize("n_controls", [3, 4, 6])
def test_mcx_one_worker_resource(n_controls):
    zeroed = cd._mcx_one_worker_resource(n_controls, "zeroed")
    n_ccx = 2 * n_controls - 5
    assert resource_count(zeroed, qp.ops.Toffoli) == n_ccx
    assert resource_count(zeroed, qp.TemporaryAND) == 1
    assert resource_count(zeroed, qp.ops.X) == n_ccx - 1

    borrowed = cd._mcx_one_worker_resource(n_controls, "borrowed")
    n_ccx = 4 * n_controls - 8
    assert resource_count(borrowed, qp.ops.Toffoli) == n_ccx
    assert resource_count(borrowed, qp.ops.X) == n_ccx - 4


@pytest.mark.parametrize("n_controls", [3, 4, 5, 6])
def test_decompose_mcx_no_worker_resource(n_controls):
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=n_controls)
    assert resource_count(res, qp.ops.Hadamard) == 2
    assert resource_count(res, qp.ops.QubitUnitary) == 2
    # Two k1-controlled and two k2-controlled X blocks (4 total) are realised
    # either as CNOTs or as MultiControlledX reps.
    total_x = resource_count(res, qp.ops.CNOT) + resource_count(res, qp.ops.MultiControlledX)
    assert total_x == 4


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def test_not_zero():
    assert cd._not_zero(0) is np.False_ or not cd._not_zero(0)
    assert not cd._not_zero(0)
    assert not cd._not_zero(1e-12)
    assert cd._not_zero(1)
    assert cd._not_zero(-0.5)
    assert isinstance(cd._not_zero(0.5), np.bool_)


def test_param_su2_builds_expected_matrix():
    matrix = cd._param_su2(0.3, 0.4, 0.5, 0.6)
    expected = np.array(
        [[0.3 + 0.4j, -0.5 + 0.6j], [0.5 + 0.6j, 0.3 - 0.4j]], dtype=complex
    )
    assert np.allclose(matrix, expected)


def test_param_su2_is_su2_for_normalised_parameters():
    a, b = 0.6, 0.8
    matrix = cd._param_su2(a, 0.0, b, 0.0)
    assert np.allclose(matrix @ matrix.conj().T, np.eye(2))
    assert np.isclose(np.linalg.det(matrix), 1.0)


def test_convert_to_real_diagonal_makes_diagonal_real_and_preserves_unitarity():
    q = np.array([[1j, 0.0], [0.0, np.exp(0.3j)]], dtype=complex)
    result = cd._convert_to_real_diagonal(q)

    assert np.allclose(np.diag(result).imag, 0.0, atol=1e-10)
    assert np.allclose(result @ result.conj().T, np.eye(2))


def test_convert_to_real_diagonal_changes_column_phases():
    q = np.diag([1j, -1j]).astype(complex)
    result = cd._convert_to_real_diagonal(q)
    assert np.allclose(result, np.eye(2))


@pytest.mark.parametrize("theta,phi", [(0.7, 0.0), (2.3, np.pi), (1.1, 0.0)])
def test_bisect_compute_a_reconstructs_real_offdiagonal_unitary(theta, phi):
    u = su2(theta, phi)
    a = cd._bisect_compute_a(u)
    at = a.conj().T
    reconstructed = at @ X @ a @ X @ at @ X @ a @ X

    assert np.allclose(a @ a.conj().T, np.eye(2), atol=1e-8)
    assert np.allclose(reconstructed, u, atol=1e-8)


def test_bisect_compute_a_special_zr_minus_one_branch():
    # ``zr == -1`` takes the hard-coded branch.
    a = cd._bisect_compute_a(np.diag([1.0, -1.0]).astype(complex))
    expected = np.array([[1.0, -1.0], [1.0, 1.0]], dtype=complex) / np.sqrt(2)
    assert np.allclose(a, expected)


@pytest.mark.parametrize("theta,phi", [(0.7, 0.3), (0.7, 1.1), (2.3, 0.4)])
def test_bisect_compute_b_reconstructs_unitary(theta, phi):
    u = su2(theta, phi)
    b = cd._bisect_compute_b(u)
    bt = b.conj().T
    reconstructed = HAD @ bt @ X @ b @ X @ HAD

    assert np.allclose(b @ b.conj().T, np.eye(2), atol=1e-8)
    assert np.allclose(reconstructed, u, atol=1e-8)


@pytest.mark.parametrize(
    "u",
    [
        np.diag([1.0, -1.0]).astype(complex),
        np.diag([-1.0, 1.0]).astype(complex),
        np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex),
        np.array([[0.0, 1j], [1j, 0.0]], dtype=complex),
    ],
)
def test_bisect_compute_b_branches_return_unitary(u):
    b = cd._bisect_compute_b(u)
    assert b.shape == (2, 2)
    assert np.allclose(b @ b.conj().T, np.eye(2), atol=1e-8)


def test_single_control_zyz_generic_sequences():
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.3, 0.5, 0.7, wires=[0, 1])

    assert [type(op).__name__ for op in q.queue] == [
        "RZ",
        "RY",
        "CNOT",
        "RY",
        "RZ",
        "CNOT",
        "RZ",
    ]


def test_single_control_zyz_zero_angles():
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.0, 0.0, 0.0, wires=[0, 1])

    assert [type(op).__name__ for op in q.queue] == ["CNOT", "CNOT"]


@pytest.mark.parametrize(
    "angles,expected",
    [
        ((0.3, 0.0, 0.0), ["RZ", "CNOT", "RZ", "CNOT", "RZ"]),
        ((0.0, 0.5, 0.0), ["RY", "CNOT", "RY", "CNOT"]),
        ((0.0, 0.0, 0.7), ["CNOT", "RZ", "CNOT", "RZ"]),
    ],
)
def test_single_control_zyz_partial_zero_angles(angles, expected):
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(*angles, wires=[0, 1])
    assert [type(op).__name__ for op in q.queue] == expected


def test_multi_control_zyz_sequences():
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(
            0.3, 0.5, 0.7, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type="borrowed"
        )
    assert [type(op).__name__ for op in q.queue] == [
        "CRZ",
        "CRY",
        "CNOT",
        "CRY",
        "CRZ",
        "CNOT",
        "CRZ",
    ]

    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(
            0.0, 0.0, 0.0, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type="borrowed"
        )
    assert [type(op).__name__ for op in q.queue] == ["CNOT", "CNOT"]


def test_ctrl_global_phase_matrix_and_wires():
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.4, Wires([0, 1]))

    assert len(q.queue) == 1
    op = q.queue[0]
    assert isinstance(op, Operation)
    # ``_ctrl_global_phase`` applies the *negative* phase via a multi-controlled
    # ``GlobalPhase(-phase)`` gate.
    expected = np.diag([1.0, 1.0, 1.0, np.exp(0.4j)])
    assert np.allclose(qp.matrix(op, wire_order=[0, 1]), expected)


def test_ctrl_global_phase_with_work_wires():
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.25, Wires([0, 1]), work_wires=Wires([2]), work_wire_type="borrowed")
    assert len(q.queue) == 1


@pytest.mark.parametrize(
    "n_wires,expected_ret,expected_queue",
    [(3, 2, []), (4, 1, ["Toffoli", "PauliX"])],
)
def test_build_linear_depth_ladder_small(n_wires, expected_ret, expected_queue):
    wires = list(range(n_wires))
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(wires)
    assert ret == expected_ret
    assert [type(op).__name__ for op in q.queue] == expected_queue


@pytest.mark.parametrize("n_wires", [5, 6, 7, 8, 9])
def test_build_linear_depth_ladder_large(n_wires):
    wires = list(range(n_wires))
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(wires)
    assert ret == 0
    assert len(q.queue) == 2 * (n_wires - 3)
    names = [type(op).__name__ for op in q.queue]
    assert names[0::2] == ["Toffoli"] * (n_wires - 3)
    assert names[1::2] == ["PauliX"] * (n_wires - 3)


@pytest.mark.parametrize(
    "n_wires,expected",
    [
        (3, [2]),
        (4, [1]),
        (5, [0]),
        (6, [0, 5]),
        (7, [0, 4]),
        (8, [0, 3]),
        (9, [0, 2]),
        (10, [0, 1]),
        (11, [0, 1, 10]),
    ],
)
def test_build_log_n_depth_ccx_ladder_expected(n_wires, expected):
    result = cd._build_log_n_depth_ccx_ladder(list(range(n_wires)))
    assert result == expected


@pytest.mark.parametrize("n_wires", range(4, 14))
def test_build_log_n_depth_ccx_ladder_indices_are_valid(n_wires):
    wires = list(range(n_wires))
    result = cd._build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)
    assert result == sorted(result)
    assert len(set(result)) == len(result)
    assert all(0 <= idx <= n_wires - 1 for idx in result)


def test_n_parallel_ccx_x_queue():
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])

    assert [type(op).__name__ for op in q.queue] == [
        "PauliX",
        "Toffoli",
        "PauliX",
        "Toffoli",
    ]
    assert q.queue[1].wires == Wires([0, 2, 4])
    assert q.queue[3].wires == Wires([1, 3, 5])


# ---------------------------------------------------------------------------
# Decomposition rules (called through ``_impl``)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "u",
    [su2(0.7, 0.0), su2(0.7, np.pi), su2(0.7, 1.1), HAD, Y],
    ids=["od", "od_pi", "general", "hadamard", "pauli_y"],
)
def test_ctrl_decomp_bisect_rule_matches_controlled(u):
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule._impl(u, wires)

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-8)


def test_ctrl_decomp_bisect_rule_is_applicable():
    rule = cd.ctrl_decomp_bisect_rule
    assert rule.is_applicable(num_target_wires=1, num_control_wires=2) is True
    assert rule.is_applicable(num_target_wires=1, num_control_wires=1) is False


def test_single_ctrl_decomp_zyz_rule_matches_controlled():
    u = su2(0.7, 0.3)
    wires = [0, 1]
    with qp.queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule._impl(u, wires)

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-8)


def test_multi_control_decomp_zyz_rule_matches_controlled():
    u = su2(0.7, 0.3)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule._impl(
            u, wires, work_wires=None, work_wire_type="borrowed"
        )

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-8)


def test_controlled_two_qubit_unitary_rule_matches_controlled():
    rng = np.random.default_rng(1234)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, _ = np.linalg.qr(raw)

    for n_controls in (1, 2):
        wires = list(range(n_controls + 2))
        with qp.queuing.AnnotatedQueue() as q:
            cd.controlled_two_qubit_unitary_rule._impl(
                u, wires, [True] * n_controls, Wires([]), "borrowed"
            )

        expected = qp.matrix(
            qp.ctrl(qp.QubitUnitary(u, wires=wires[-2:]), control=wires[:-2]),
            wire_order=wires,
        )
        assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-8)


def test_controlled_two_qubit_unitary_rule_zero_control_values():
    rng = np.random.default_rng(99)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, _ = np.linalg.qr(raw)

    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule._impl(
            u, wires, [False], Wires([]), "borrowed"
        )

    names = [type(op).__name__ for op in q.queue]
    assert names[0] == "PauliX"
    assert names[-1] == "PauliX"
    # The central controlled unitary is a single controlled block.
    assert any(isinstance(op, qp.ops.op_math.Controlled) for op in q.queue)


# ---------------------------------------------------------------------------
# MCX decomposition rules
# ---------------------------------------------------------------------------


def _mcx_rule_matrix(rule_impl, n_controls, work_wires, work_wire_type):
    wires = list(range(n_controls + 1))
    all_wires = wires + list(work_wires)
    with qp.queuing.AnnotatedQueue() as q:
        rule_impl(wires, work_wires, work_wire_type=work_wire_type)
    return wires, all_wires, ops_matrix(q.queue, all_wires)


def _assert_mcx(rule_impl, n_controls, work_wires, work_wire_type):
    wires, all_wires, matrix = _mcx_rule_matrix(
        rule_impl, n_controls, work_wires, work_wire_type
    )
    expected = qp.matrix(
        qp.MultiControlledX(wires=wires[:-1] + [wires[-1]]), wire_order=wires
    )
    if work_wires:
        matrix = work_zero_block(matrix, len(work_wires))
    assert_global_phase_equal(matrix, expected)


def test_mcx_one_worker_borrowed_matrix():
    _assert_mcx(cd._mcx_one_worker._impl, 4, [5], "borrowed")


def test_mcx_one_worker_zeroed_matrix_on_work_zero_subspace():
    _assert_mcx(cd._mcx_one_worker._impl, 4, [5], "zeroed")


def test_mcx_two_workers_borrowed_matrix():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5, 6], "borrowed")
    _assert_mcx(cd._mcx_two_workers._impl, 6, [7, 8], "borrowed")


def test_mcx_two_workers_zeroed_matrix_on_work_zero_subspace():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5, 6], "zeroed")
    _assert_mcx(cd._mcx_two_workers._impl, 6, [7, 8], "zeroed")


def test_mcx_two_workers_small_single_work_wire():
    # ``num_control_wires < 6`` allows a single borrowed work wire.
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5], "borrowed")


def test_mcx_many_workers_borrowed_matrix():
    _assert_mcx(cd._mcx_many_workers._impl, 5, [6, 7, 8], "borrowed")


def test_mcx_many_workers_zeroed_matrix_on_work_zero_subspace():
    _assert_mcx(cd._mcx_many_workers._impl, 5, [6, 7, 8], "zeroed")


def test_mcx_many_workers_extra_work_wires_branch():
    # More work wires than needed exercises the ``MultiControlledX`` branch.
    _assert_mcx(cd._mcx_many_workers._impl, 5, [6, 7, 8, 9], "zeroed")


def test_decompose_mcx_with_no_worker_matrix():
    for n_controls in (3, 4):
        wires = list(range(n_controls + 1))
        with qp.queuing.AnnotatedQueue() as q:
            cd._decompose_mcx_with_no_worker._impl(wires)

        expected = qp.matrix(
            qp.MultiControlledX(wires=wires[:-1] + [wires[-1]]), wire_order=wires
        )
        assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-8)


@pytest.mark.parametrize(
    "rule,n_controls",
    [
        (cd._mcx_one_zeroed_worker, 4),
        (cd._mcx_one_borrowed_worker, 4),
        (cd._mcx_two_zeroed_workers, 6),
        (cd._mcx_two_borrowed_workers, 6),
        (cd._mcx_many_zeroed_workers, 5),
        (cd._mcx_many_borrowed_workers, 5),
    ],
)
def test_allocation_mcx_rules_queue_allocate(rule, n_controls):
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        rule(wires)

    assert len(q.queue) > 0
    assert type(q.queue[0]).__name__ == "Allocate"


def test_allocation_mcx_rules_resource_counts():
    zeroed_one = cd._mcx_one_zeroed_worker.compute_resources(
        num_control_wires=4, num_work_wires=0
    )
    assert resource_count(zeroed_one.gate_counts, qp.ops.Toffoli) == 3
    assert resource_count(zeroed_one.gate_counts, qp.TemporaryAND) == 1

    borrowed_one = cd._mcx_one_borrowed_worker.compute_resources(
        num_control_wires=4, num_work_wires=0
    )
    assert resource_count(borrowed_one.gate_counts, qp.ops.Toffoli) == 8

    zeroed_two = cd._mcx_two_zeroed_workers.compute_resources(
        num_control_wires=6, num_work_wires=0
    )
    assert resource_count(zeroed_two.gate_counts, qp.ops.Toffoli) == 5
    assert resource_count(zeroed_two.gate_counts, qp.TemporaryAND) == 2

    many_zeroed = cd._mcx_many_zeroed_workers.compute_resources(
        num_control_wires=5, num_work_wires=0
    )
    assert resource_count(many_zeroed.gate_counts, qp.TemporaryAND) == 3

    many_borrowed = cd._mcx_many_borrowed_workers.compute_resources(
        num_control_wires=5, num_work_wires=0
    )
    assert resource_count(many_borrowed.gate_counts, qp.ops.Toffoli) == 12


def test_flip_zero_control_wrapper_names():
    assert cd.decompose_mcx_with_no_worker.name == "no_workers"
    assert cd.decompose_mcx_one_worker_explicit.name == "one_explicit_worker"
    assert cd.decompose_mcx_one_zeroed_worker.name == "one_zeroed_worker"
    assert cd.decompose_mcx_one_borrowed_worker.name == "one_borrowed_worker"
    assert cd.decompose_mcx_two_workers_explicit.name == "two_explicit_workers"
    assert cd.decompose_mcx_two_zeroed_workers.name == "two_zeroed_workers"
    assert cd.decompose_mcx_two_borrowed_workers.name == "two_borrowed_workers"
    assert cd.decompose_mcx_many_workers_explicit.name == "many_explicit_workers"
    assert cd.decompose_mcx_many_zeroed_workers.name == "many_zeroed_workers"
    assert cd.decompose_mcx_many_borrowed_workers.name == "many_borrowed_workers"


@pytest.mark.parametrize(
    "rule,num_control_wires,num_work_wires,expected",
    [
        (cd.decompose_mcx_with_no_worker, 3, 0, True),
        (cd.decompose_mcx_with_no_worker, 2, 0, False),
        (cd.decompose_mcx_one_worker_explicit, 4, 1, True),
        (cd.decompose_mcx_one_worker_explicit, 4, 2, False),
        (cd.decompose_mcx_two_workers_explicit, 5, 2, True),
        (cd.decompose_mcx_two_workers_explicit, 5, 0, False),
        (cd.decompose_mcx_many_workers_explicit, 5, 3, True),
        (cd.decompose_mcx_many_workers_explicit, 5, 2, False),
    ],
)
def test_mcx_rules_is_applicable(rule, num_control_wires, num_work_wires, expected):
    assert (
        rule.is_applicable(
            num_control_wires=num_control_wires, num_work_wires=num_work_wires
        )
        is expected
    )


# ---------------------------------------------------------------------------
# Framework registration / integration
# ---------------------------------------------------------------------------


def test_decompositions_registered_for_mcx():
    names = {rule.name for rule in qp.decomposition.list_decomps(qp.MultiControlledX)}
    assert {
        "one_explicit_worker",
        "one_zeroed_worker",
        "one_borrowed_worker",
        "two_explicit_workers",
        "two_zeroed_workers",
        "two_borrowed_workers",
        "many_explicit_workers",
        "many_zeroed_workers",
        "many_borrowed_workers",
        "no_workers",
    }.issubset(names)


def test_decompositions_registered_for_controlled_qubit_unitary():
    names = {
        rule.name for rule in qp.decomposition.list_decomps(qp.ControlledQubitUnitary)
    }
    assert any("ctrl_decomp_bisect_rule" in name for name in names)
    assert any("single_ctrl_decomp_zyz_rule" in name for name in names)
    assert any("multi_control_decomp_zyz_rule" in name for name in names)


@pytest.mark.parametrize("n_controls", [1, 2, 3])
def test_controlled_qubit_unitary_decomposition_matches_controlled(n_controls):
    op = qp.ControlledQubitUnitary(HAD, wires=list(range(n_controls + 1)))
    wire_order = list(range(n_controls + 1))
    decomp = op.decomposition()

    assert np.allclose(
        ops_matrix(decomp, wire_order),
        qp.matrix(op, wire_order=wire_order),
        atol=1e-8,
    )


@pytest.mark.parametrize("n_controls", [3, 4])
def test_multicontrolled_x_decomposition_matches_mcx(n_controls):
    wires = list(range(n_controls + 1))
    op = qp.MultiControlledX(wires=wires)
    decomp = op.decomposition()

    assert np.allclose(
        ops_matrix(decomp, wires),
        qp.matrix(op, wire_order=wires),
        atol=1e-8,
    )


def test_multicontrolled_x_decomposition_with_zero_control_values():
    op = qp.MultiControlledX(wires=[0, 1, 2, 3], control_values=[0, 1, 1])
    wires = [0, 1, 2, 3]
    decomp = op.decomposition()

    assert np.allclose(
        ops_matrix(decomp, wires),
        qp.matrix(op, wire_order=wires),
        atol=1e-8,
    )


# ---------------------------------------------------------------------------
# Refinement pass: direct bisect algorithms and ZYZ helpers
# ---------------------------------------------------------------------------


def _su2_imag_offdiag(c=0.6, s=0.8):
    """An SU(2) matrix with a real main diagonal and imaginary off-diagonal."""
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


@pytest.mark.parametrize("n_controls", [2, 3, 4])
def test_ctrl_decomp_bisect_od_direct_matrix(n_controls):
    u = su2(0.7, 0.0)  # real off-diagonal
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(u, wires)

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)


def test_ctrl_decomp_bisect_od_skip_initial_cx_reduces_gate_count():
    u = su2(0.7, 0.0)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as full:
        cd._ctrl_decomp_bisect_od(u, wires, skip_initial_cx=False)
    with qp.queuing.AnnotatedQueue() as skipped:
        cd._ctrl_decomp_bisect_od(u, wires, skip_initial_cx=True)

    assert len(skipped.queue) == len(full.queue) - 1


@pytest.mark.parametrize("n_controls", [2, 3, 4])
def test_ctrl_decomp_bisect_md_direct_matrix(n_controls):
    u = _su2_imag_offdiag()  # real main diagonal, imaginary off-diagonal
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_md(u, wires)

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)


@pytest.mark.parametrize("n_controls", [2, 3])
def test_ctrl_decomp_bisect_general_direct_matrix(n_controls):
    raw = qp.matrix(qp.RZ(0.4, 0)) @ su2(0.7, 0.3)
    u, _ = qp.math.convert_to_su2(raw, return_global_phase=True)
    imag = np.imag(u)
    # Sanity check that this really is the "general" case.
    assert not np.allclose(imag[0, 1], 0)
    assert not np.allclose(imag[1, 0], 0)
    assert not np.allclose(imag[0, 0], 0)

    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(u, wires)

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)


@pytest.mark.parametrize(
    "u,expected_first",
    [
        (HAD, "QubitUnitary"),  # od branch
        (_su2_imag_offdiag(), "Hadamard"),  # md branch (starts with H)
        (qp.matrix(qp.RZ(0.4, 0)) @ su2(0.7, 0.3), "QubitUnitary"),  # general branch
    ],
    ids=["od", "md", "general"],
)
def test_ctrl_decomp_bisect_rule_all_branches_matrix(u, expected_first):
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule._impl(u, wires)

    assert type(q.queue[0]).__name__ == expected_first
    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]),
        wire_order=wires,
    )
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)


def test_single_control_zyz_matches_controlled_rotation():
    u = su2(0.7, 0.3)
    phi, theta, omega, _ = qp.math.decomposition.zyz_rotation_angles(
        u, return_global_phase=True
    )
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=[0, 1])

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=1), control=[0]), wire_order=[0, 1]
    )
    assert_global_phase_equal(ops_matrix(q.queue, [0, 1]), expected)


def test_multi_control_zyz_matches_controlled_rotation():
    u = su2(0.7, 0.3)
    phi, theta, omega, _ = qp.math.decomposition.zyz_rotation_angles(
        u, return_global_phase=True
    )
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(
            phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type="borrowed"
        )

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=2), control=[0, 1]), wire_order=[0, 1, 2]
    )
    assert_global_phase_equal(ops_matrix(q.queue, [0, 1, 2]), expected)


# ---------------------------------------------------------------------------
# Refinement pass: flip-zero-control framework paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("control_values", [[0, 1], [0, 0], [1, 0]])
def test_controlled_qubit_unitary_multi_ctrl_zero_values(control_values):
    op = qp.ControlledQubitUnitary(HAD, wires=[0, 1, 2], control_values=control_values)
    wires = [0, 1, 2]
    decomp = op.decomposition()

    assert np.allclose(
        ops_matrix(decomp, wires), qp.matrix(op, wire_order=wires), atol=1e-8
    )


def test_controlled_qubit_unitary_single_ctrl_zero_value():
    op = qp.ControlledQubitUnitary(HAD, wires=[0, 1], control_values=[0])
    decomp = op.decomposition()

    assert np.allclose(
        ops_matrix(decomp, [0, 1]), qp.matrix(op, wire_order=[0, 1]), atol=1e-8
    )


@pytest.mark.parametrize("control_values", [[0, 1, 1], [0, 0, 0]])
def test_multicontrolled_x_zero_control_values(control_values):
    op = qp.MultiControlledX(wires=[0, 1, 2, 3], control_values=control_values)
    wires = [0, 1, 2, 3]
    decomp = op.decomposition()

    assert np.allclose(
        ops_matrix(decomp, wires), qp.matrix(op, wire_order=wires), atol=1e-8
    )


# ---------------------------------------------------------------------------
# Refinement pass: additional rule / helper edge cases
# ---------------------------------------------------------------------------


def test_mcx_one_worker_skip_toggle_detection():
    wires = list(range(5))
    work = [5]
    with qp.queuing.AnnotatedQueue() as full:
        cd._mcx_one_worker(wires, work, work_wire_type="borrowed", _skip_toggle_detection=False)
    with qp.queuing.AnnotatedQueue() as skipped:
        cd._mcx_one_worker(wires, work, work_wire_type="borrowed", _skip_toggle_detection=True)

    assert len(skipped.queue) < len(full.queue)


def test_mcx_two_workers_zeroed_single_work_wire():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5], "zeroed")


def test_mcx_one_worker_many_controls():
    _assert_mcx(cd._mcx_one_worker._impl, 6, [7], "borrowed")
    _assert_mcx(cd._mcx_one_worker._impl, 6, [7], "zeroed")


def test_controlled_two_qubit_unitary_resource_zero_controls():
    res = cd._controlled_two_qubit_unitary_resource(
        num_target_wires=2,
        num_control_wires=1,
        num_zero_control_values=2,
        num_work_wires=0,
        work_wire_type="borrowed",
    )
    assert resource_count(res, qp.ops.X) == 4


def test_not_zero_array_input():
    assert not cd._not_zero(np.zeros(3))
    assert cd._not_zero(np.array([0.0, 1.0]))
    assert not cd._not_zero(np.array([0.0, 1e-12]))


def test_build_log_n_depth_ccx_ladder_queues_gates():
    with qp.queuing.AnnotatedQueue() as q:
        cd._build_log_n_depth_ccx_ladder(list(range(8)))
    assert len(q.queue) > 0
    assert all(type(op).__name__ in ("Toffoli", "PauliX") for op in q.queue)


def test_build_log_n_depth_ccx_ladder_base_case_queues_nothing():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(list(range(3)))
    assert result == [2]
    assert len(q.queue) == 0


def test_n_parallel_ccx_x_single_branch():
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0], [2], [4])
    assert [type(op).__name__ for op in q.queue] == ["PauliX", "Toffoli"]
    assert q.queue[1].wires == Wires([0, 2, 4])


def test_ctrl_decomp_zyz_with_work_wires_and_zero_angle_target():
    # Identity has all rotations zero, so only the two controlled-X blocks remain
    # (using the provided work wires).
    target = qp.QubitUnitary(np.eye(2, dtype=complex), 2)
    work_wires = Wires([3, 4])
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_zyz(target, Wires([0, 1]), work_wires=work_wires)

    assert np.allclose(
        ops_matrix(q.queue, [0, 1, 2]),
        controlled_matrix(target, Wires([0, 1]), [0, 1, 2]),
        atol=1e-8,
    )


def test_convert_to_real_diagonal_is_idempotent_on_diagonal_of_real_phases():
    q = np.diag([1.0, 1.0]).astype(complex)
    assert np.allclose(cd._convert_to_real_diagonal(q), q)


def test_param_su2_default_bi_is_zero():
    matrix = cd._param_su2(0.5, 0.5, 0.5)
    # bi defaults to 0, so the (0, 1) and (1, 0) entries are real.
    assert matrix[0, 1].imag == 0
    assert matrix[1, 0].imag == 0


# ---------------------------------------------------------------------------
# Refinement pass 2: input-type flexibility and work-wire placement
# ---------------------------------------------------------------------------


def test_ctrl_decomp_bisect_accepts_list_control_wires():
    op = qp.Hadamard(3)
    dec = cd.ctrl_decomp_bisect(op, [0, 1, 2])
    expected = qp.matrix(qp.ctrl(op, control=[0, 1, 2]), wire_order=[0, 1, 2, 3])
    assert_global_phase_equal(ops_matrix(dec, [0, 1, 2, 3]), expected)


def test_ctrl_decomp_zyz_list_control_and_work_wires():
    op = qp.RX(0.321, 4)
    wires = [0, 1, 4, 5, 6]
    dec = cd.ctrl_decomp_zyz(op, [0, 1], work_wires=[5, 6])

    expected = qp.matrix(qp.ctrl(op, control=[0, 1]), wire_order=[0, 1, 4])
    assert_global_phase_equal(work_zero_block(ops_matrix(dec, wires), 2), expected)
    # No wire outside the supplied control/target/work set is used.
    used = {w for o in dec for w in o.wires}
    assert used <= set(wires)


def test_multi_ctrl_decomp_zyz_rule_with_work_wires_matrix():
    u = su2(0.4, 0.2)
    wires = [0, 1, 2]
    all_wires = wires + [3]
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule._impl(
            u, wires, work_wires=Wires([3]), work_wire_type="borrowed"
        )

    expected = qp.matrix(
        qp.ctrl(qp.QubitUnitary(u, wires=2), control=[0, 1]), wire_order=wires
    )
    full = ops_matrix(q.queue, all_wires)
    # Borrowed work wires are restored, so the full unitary is controlled-U ⊗ I.
    assert np.allclose(full, np.kron(expected, np.eye(2)), atol=1e-8)
