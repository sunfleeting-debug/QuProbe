"""Comprehensive, deterministic pytest suite for the installed module
``pennylane.ops.qubit.parametric_ops_single_qubit``.

All symbols are imported from the real installed package (never from the
read-only copy of the source in this workspace).
"""

import math

import numpy as np
import pytest
import scipy.sparse as sparse
from scipy.linalg import expm, logm

import pennylane as qp
import pennylane.numpy as pnp
from pennylane.exceptions import DecompositionUndefinedError, PowUndefinedError
from pennylane.operation import Operation
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
from pennylane.ops.qubit.parametric_ops_single_qubit import (
    RX,
    RY,
    RZ,
    PhaseShift,
    Rot,
    U1,
    U2,
    U3,
)
from pennylane.wires import Wires

# ---------------------------------------------------------------------------
# Reference matrices (independent of the module under test)
# ---------------------------------------------------------------------------


def ref_rx(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ref_ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def ref_rz(theta):
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex
    )


def ref_phaseshift(phi):
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)


def ref_rot(phi, theta, omega):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array(
        [
            [np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s],
            [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c],
        ],
        dtype=complex,
    )


def ref_u2(phi, delta):
    return (
        np.array(
            [
                [1.0, -np.exp(1j * delta)],
                [np.exp(1j * phi), np.exp(1j * (phi + delta))],
            ],
            dtype=complex,
        )
        / np.sqrt(2)
    )


def ref_u3(theta, phi, delta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * delta) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c],
        ],
        dtype=complex,
    )


# (class, reference function, scalar params).
CASES = [
    (RX, ref_rx, (0.7,)),
    (RY, ref_ry, (0.7,)),
    (RZ, ref_rz, (-0.35,)),
    (PhaseShift, ref_phaseshift, (0.7,)),
    (Rot, ref_rot, (0.1, 0.2, 0.3)),
    (U1, ref_phaseshift, (0.7,)),
    (U2, ref_u2, (0.1, 0.2)),
    (U3, ref_u3, (0.1, 0.2, 0.3)),
]

SINGLE_PARAM_CASES = [c for c in CASES if len(c[2]) == 1]

POW_SUPPORTED = [(RX, (0.7,)), (RY, (0.7,)), (RZ, (0.7,)), (PhaseShift, (0.7,)), (U1, (0.7,))]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _capture(rule, *params, wires, **kwargs):
    """Run a decomposition rule inside a tape and return the recorded ops."""
    with qp.tape.QuantumTape() as tape:
        rule(*params, wires=wires, **kwargs)
    return tape.operations


def _tape_matrix(ops, wire_order):
    return qp.matrix(qp.tape.QuantumScript(ops), wire_order=list(wire_order))


def _assert_close(a, b, atol=1e-8):
    assert np.asarray(a).shape == np.asarray(b).shape
    assert np.allclose(a, b, atol=atol)


def _assert_global_phase_close(a, b, atol=1e-8):
    """Assert ``a == c * b`` for some unit-modulus complex scalar ``c``."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    assert a.shape == b.shape
    mask = np.abs(b) > 1e-12
    assert np.allclose(a[~mask], 0.0, atol=atol)
    ratios = a[mask] / b[mask]
    assert np.allclose(ratios, ratios[0], atol=atol)


# ---------------------------------------------------------------------------
# Class-level attributes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,_,params", CASES)
def test_class_attributes(cls, _, params):
    assert issubclass(cls, Operation)
    assert cls.num_wires == 1
    assert cls.num_params == len(params)
    assert cls.ndim_params == (0,) * len(params)
    assert cls.grad_method == "A"
    assert cls.parameter_frequencies == [(1,)] * len(params)
    assert cls.resource_keys == set()


@pytest.mark.parametrize(
    "cls,basis",
    [(RX, "X"), (RY, "Y"), (RZ, "Z"), (PhaseShift, "Z")],
)
def test_basis_attribute(cls, basis):
    assert cls.basis == basis


def test_resource_params_is_empty():
    for cls, _, params in CASES:
        op = cls(*params, wires=0)
        assert op.resource_params == {}


def test_operations_are_single_wire():
    for cls, _, params in CASES:
        op = cls(*params, wires=3)
        assert op.wires == Wires([3])
        assert op.num_wires == 1


# ---------------------------------------------------------------------------
# compute_matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,ref,params", CASES)
def test_compute_matrix_matches_reference(cls, ref, params):
    mat = cls.compute_matrix(*params)
    _assert_close(mat, ref(*params))


@pytest.mark.parametrize("cls,ref,params", CASES)
def test_compute_matrix_is_unitary(cls, ref, params):
    mat = cls.compute_matrix(*params)
    _assert_close(mat @ mat.conj().T, np.eye(2))


@pytest.mark.parametrize("cls,ref,params", CASES)
def test_matrix_method_matches_compute_matrix(cls, ref, params):
    op = cls(*params, wires=0)
    _assert_close(qp.matrix(op), cls.compute_matrix(*params))


@pytest.mark.parametrize("cls,ref,params", CASES)
def test_compute_matrix_is_complex(cls, ref, params):
    assert np.iscomplexobj(cls.compute_matrix(*params))


@pytest.mark.parametrize("cls,ref,params", CASES)
def test_batched_compute_matrix(cls, ref, params):
    batch = 3
    batched = tuple(np.linspace(0.05, 0.7, batch) + i * 0.1 for i in range(len(params)))
    mat = cls.compute_matrix(*batched)
    assert mat.shape == (batch, 2, 2)
    for k in range(batch):
        _assert_close(mat[k], ref(*[p[k] for p in batched]))


def test_phaseshift_and_u1_matrices_agree():
    phi = 0.63
    _assert_close(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi))


def test_rotation_matrices_at_known_angles():
    # RZ(pi) == -i Z, RX(pi) == -i X, RY(pi) == -i Y (up to a global phase).
    _assert_close(ref_rz(np.pi), np.diag([-1j, 1j]))
    _assert_close(qp.matrix(RX(np.pi, 0)), ref_rx(np.pi))
    _assert_close(qp.matrix(RY(np.pi, 0)), ref_ry(np.pi))
    _assert_close(qp.matrix(RZ(np.pi, 0)), ref_rz(np.pi))


# ---------------------------------------------------------------------------
# Sparse matrices and eigenvalues
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,params", [(RX, (0.7,)), (RY, (0.7,)), (RZ, (-0.35,))])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_compute_sparse_matrix(cls, params, fmt):
    dense = cls.compute_matrix(*params)
    sparse_mat = cls.compute_sparse_matrix(*params, format=fmt)
    assert sparse.issparse(sparse_mat)
    _assert_close(sparse_mat.toarray(), dense)


@pytest.mark.parametrize("cls,params", [(RX, (0.4,)), (RY, (0.4,)), (RZ, (0.4,))])
def test_sparse_matrix_default_format_is_csr(cls, params):
    assert cls.compute_sparse_matrix(*params).format == "csr"


@pytest.mark.parametrize("cls,ref,params", [(RZ, ref_rz, (0.7,)), (PhaseShift, ref_phaseshift, (0.7,))])
def test_compute_eigvals_match_matrix_diagonal(cls, ref, params):
    eigvals = cls.compute_eigvals(*params)
    _assert_close(eigvals, np.diag(cls.compute_matrix(*params)))


@pytest.mark.parametrize("cls", [RZ, PhaseShift])
def test_batched_compute_eigvals(cls):
    values = np.array([0.1, 0.2, 0.3])
    eigvals = cls.compute_eigvals(values)
    assert eigvals.shape == (3, 2)
    for k, v in enumerate(values):
        _assert_close(eigvals[k], cls.compute_eigvals(float(v)))


def test_rz_eigvals_are_phase_factors():
    theta = 0.9
    eigvals = RZ.compute_eigvals(theta)
    _assert_close(eigvals, [np.exp(-0.5j * theta), np.exp(0.5j * theta)])


# ---------------------------------------------------------------------------
# Adjungation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,ref,params", CASES)
def test_adjoint_matrix_is_conjugate_transpose(cls, ref, params):
    op = cls(*params, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, cls)
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)


def test_adjoint_scalar_rotations_negate_parameter():
    for cls in (RX, RY, RZ, PhaseShift, U1):
        op = cls(0.42, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, cls)
        _assert_close(adj.data[0], -0.42)


def test_adjoint_rot_reverses_angles():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    _assert_close(adj.parameters, (-0.3, -0.2, -0.1))
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)


def test_adjoint_u2_formula():
    op = U2(0.3, 0.4, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_phi = (np.pi - 0.4) % (2 * np.pi)
    expected_delta = (np.pi - 0.3) % (2 * np.pi)
    _assert_close(adj.parameters[0], expected_phi)
    _assert_close(adj.parameters[1], expected_delta)
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)


def test_adjoint_u3_formula():
    op = U3(0.2, 0.3, 0.4, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    _assert_close(adj.parameters[0], 0.2)
    _assert_close(adj.parameters[1], (np.pi - 0.4) % (2 * np.pi))
    _assert_close(adj.parameters[2], (np.pi - 0.3) % (2 * np.pi))
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)


# ---------------------------------------------------------------------------
# Powers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,params", POW_SUPPORTED)
def test_pow_integer_matches_matrix_power(cls, params):
    op = cls(*params, wires=0)
    powered = op.pow(3)
    assert len(powered) == 1
    assert isinstance(powered[0], cls)
    _assert_close(powered[0].data[0], 3 * params[0])
    _assert_close(qp.matrix(powered[0]), np.linalg.matrix_power(qp.matrix(op), 3))


@pytest.mark.parametrize("cls,params", POW_SUPPORTED)
def test_pow_non_integer_matrix_power(cls, params):
    op = cls(*params, wires=0)
    z = 1.5
    powered = op.pow(z)
    assert len(powered) == 1
    _assert_close(powered[0].data[0], z * params[0])
    _assert_close(qp.matrix(powered[0]), expm(z * logm(qp.matrix(op))), atol=1e-7)


@pytest.mark.parametrize("cls,params", POW_SUPPORTED)
def test_pow_zero_gives_identity_matrix(cls, params):
    op = cls(*params, wires=0)
    _assert_close(qp.matrix(op.pow(0)[0]), np.eye(2))


@pytest.mark.parametrize(
    "op",
    [Rot(0.1, 0.2, 0.3, wires=0), U2(0.1, 0.2, wires=0), U3(0.1, 0.2, 0.3, wires=0)],
)
def test_pow_non_integer_undefined_for_multi_param_gates(op):
    with pytest.raises(PowUndefinedError):
        op.pow(1.5)


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------


def test_generator_of_rx_ry_rz():
    _assert_close(
        qp.matrix(RX(0.3, wires=0).generator()),
        qp.matrix(qp.Hamiltonian([-0.5], [qp.PauliX(0)])),
    )
    _assert_close(
        qp.matrix(RY(0.3, wires=0).generator()),
        qp.matrix(qp.Hamiltonian([-0.5], [qp.PauliY(0)])),
    )
    _assert_close(
        qp.matrix(RZ(0.3, wires=0).generator()),
        qp.matrix(qp.Hamiltonian([-0.5], [qp.PauliZ(0)])),
    )


@pytest.mark.parametrize("cls", [PhaseShift, U1])
def test_generator_of_phase_gates_is_projector(cls):
    gen = cls(0.3, wires=0).generator()
    assert isinstance(gen, qp.Projector)
    _assert_close(qp.matrix(gen), np.diag([0.0, 1.0]))


# ---------------------------------------------------------------------------
# Rot angles / controlled constructors / labels
# ---------------------------------------------------------------------------


def test_single_qubit_rot_angles():
    _assert_close(RX(0.3, wires=0).single_qubit_rot_angles(), [np.pi / 2, 0.3, -np.pi / 2])
    _assert_close(RY(0.3, wires=0).single_qubit_rot_angles(), [0.0, 0.3, 0.0])
    _assert_close(RZ(0.3, wires=0).single_qubit_rot_angles(), [0.3, 0.0, 0.0])
    _assert_close(PhaseShift(0.3, wires=0).single_qubit_rot_angles(), [0.3, 0.0, 0.0])
    _assert_close(Rot(0.1, 0.2, 0.3, wires=0).single_qubit_rot_angles(), [0.1, 0.2, 0.3])


@pytest.mark.parametrize(
    "cls,params,expected_cls",
    [
        (RX, (0.3,), qp.CRX),
        (RY, (0.3,), qp.CRY),
        (RZ, (0.3,), qp.CRZ),
        (PhaseShift, (0.3,), qp.ControlledPhaseShift),
        (Rot, (0.1, 0.2, 0.3), qp.CRot),
    ],
)
def test_controlled_method(cls, params, expected_cls):
    op = cls(*params, wires=0)
    controlled = op._controlled(Wires([1]))
    assert isinstance(controlled, expected_cls)
    assert controlled.wires == Wires([1, 0])


def test_phaseshift_label_uses_rphi():
    assert PhaseShift(0.3, wires=0).label() == "R\u03d5"
    assert PhaseShift(0.3, wires=0).label(decimals=2).startswith("R\u03d5")


def test_rx_label():
    assert RX(0.3, wires=0).label() == "RX"


# ---------------------------------------------------------------------------
# compute_decomposition for RX / RY / RZ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [RX, RY, RZ])
def test_compute_decomposition_undefined_for_rotations(cls):
    assert cls.has_decomposition is False
    with pytest.raises(DecompositionUndefinedError):
        cls.compute_decomposition(0.7, wires=0)


@pytest.mark.parametrize("cls", [RX, RY, RZ])
def test_decomposition_method_raises(cls):
    with pytest.raises(DecompositionUndefinedError):
        cls(0.7, wires=0).decomposition()


def test_explicit_decompositions_defined():
    for cls in (Rot, PhaseShift, U1, U2, U3):
        assert cls.has_decomposition is True
        assert len(cls.compute_decomposition(*([0.3] * cls.num_params), wires=0)) >= 1


# ---------------------------------------------------------------------------
# Named static decompositions
# ---------------------------------------------------------------------------


def test_phaseshift_compute_decomposition():
    ops = PhaseShift.compute_decomposition(1.234, wires=0)
    assert len(ops) == 2
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], qp.GlobalPhase)
    _assert_close(ops[0].data[0], 1.234)
    _assert_close(ops[1].data[0], -1.234 / 2)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(PhaseShift(1.234, 0)))


def test_rot_compute_decomposition():
    ops = Rot.compute_decomposition(1.2, 2.3, 3.4, wires=0)
    classes = [type(op) for op in ops]
    assert classes == [RZ, RY, RZ]
    _assert_close([op.data[0] for op in ops], [1.2, 2.3, 3.4])
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(Rot(1.2, 2.3, 3.4, 0)))


def test_u1_compute_decomposition():
    ops = U1.compute_decomposition(1.234, wires=0)
    assert len(ops) == 1
    assert isinstance(ops[0], PhaseShift)
    _assert_close(ops[0].data[0], 1.234)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(U1(1.234, 0)))


@pytest.mark.parametrize("cls", [U2, U3])
def test_u2_u3_compute_decomposition_structure(cls):
    ops = cls.compute_decomposition(1.23, 2.34, wires=0) if cls is U2 else cls.compute_decomposition(
        1.23, 2.34, 3.45, wires=0
    )
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert all(isinstance(op, PhaseShift) for op in ops[1:])


def test_u2_compute_decomposition_values():
    phi, delta = 1.23, 2.34
    ops = U2.compute_decomposition(phi, delta, wires=0)
    _assert_close(ops[0].parameters[0], delta)
    _assert_close(ops[0].parameters[1], np.pi / 2)
    _assert_close(ops[0].parameters[2], -delta)
    _assert_close(ops[1].data[0], delta)
    _assert_close(ops[2].data[0], phi)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(U2(phi, delta, 0)))


def test_u3_compute_decomposition_values():
    theta, phi, delta = 1.23, 2.34, 3.45
    ops = U3.compute_decomposition(theta, phi, delta, wires=0)
    _assert_close(ops[0].parameters[0], delta)
    _assert_close(ops[0].parameters[1], theta)
    _assert_close(ops[0].parameters[2], -delta)
    _assert_close(ops[1].data[0], delta)
    _assert_close(ops[2].data[0], phi)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(U3(theta, phi, delta, 0)))


# ---------------------------------------------------------------------------
# Graph-decomposition rules: resources and matrices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rule,plain_resources,plain_expected,rep_expected",
    [
        (mod._rx_to_rot, mod._rx_to_rot_resources, {Rot: 1}, {mod.resource_rep(Rot): 1}),
        (
            mod._rx_to_rz_ry,
            mod._rx_to_rz_ry_resources,
            {RZ: 2, RY: 1},
            {mod.resource_rep(RZ): 2, mod.resource_rep(RY): 1},
        ),
        (
            mod._rx_to_ppr,
            mod._rx_to_ppr_resources,
            {mod.resource_rep(qp.PauliRot, pauli_word="X"): 1},
            {mod.resource_rep(qp.PauliRot, pauli_word="X"): 1},
        ),
        (
            mod._rx_to_ry_cliff,
            mod._rx_to_ry_cliff_resources,
            {mod.change_op_basis_resource_rep(qp.S, qp.RY): 1},
            {mod.change_op_basis_resource_rep(qp.S, qp.RY): 1},
        ),
        (
            mod._rx_to_rz_cliff,
            mod._rx_to_rz_cliff_resources,
            {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1},
            {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1},
        ),
    ],
)
def test_rx_rule_resources(rule, plain_resources, plain_expected, rep_expected):
    assert plain_resources() == plain_expected
    resources = rule.compute_resources()
    assert resources.gate_counts == rep_expected
    assert resources.num_gates == sum(rep_expected.values())


@pytest.mark.parametrize(
    "rule,plain_resources,plain_expected,rep_expected",
    [
        (mod._ry_to_rot, mod._ry_to_rot_resources, {Rot: 1}, {mod.resource_rep(Rot): 1}),
        (
            mod._ry_to_rz_rx,
            mod._ry_to_rz_rx_resources,
            {RZ: 2, RX: 1},
            {mod.resource_rep(RZ): 2, mod.resource_rep(RX): 1},
        ),
        (
            mod._ry_to_ppr,
            mod._ry_to_ppr_resources,
            {mod.resource_rep(qp.PauliRot, pauli_word="Y"): 1},
            {mod.resource_rep(qp.PauliRot, pauli_word="Y"): 1},
        ),
        (
            mod._ry_to_rx_cliff,
            mod._ry_to_rx_cliff_resources,
            {mod.change_op_basis_resource_rep(mod.adjoint_resource_rep(qp.S), qp.RX, qp.S): 1},
            {mod.change_op_basis_resource_rep(mod.adjoint_resource_rep(qp.S), qp.RX, qp.S): 1},
        ),
    ],
)
def test_ry_rule_resources(rule, plain_resources, plain_expected, rep_expected):
    assert plain_resources() == plain_expected
    resources = rule.compute_resources()
    assert resources.gate_counts == rep_expected
    assert resources.num_gates == sum(rep_expected.values())


@pytest.mark.parametrize(
    "rule,plain_resources,plain_expected,rep_expected",
    [
        (
            mod._rz_to_ps,
            mod._rz_to_ps_resources,
            {PhaseShift: 1, qp.GlobalPhase: 1},
            {mod.resource_rep(PhaseShift): 1, mod.resource_rep(qp.GlobalPhase): 1},
        ),
        (mod._rz_to_rot, mod._rz_to_rot_resources, {Rot: 1}, {mod.resource_rep(Rot): 1}),
        (
            mod._rz_to_ry_rx,
            mod._rz_to_ry_rx_resources,
            {RY: 2, RX: 1},
            {mod.resource_rep(RY): 2, mod.resource_rep(RX): 1},
        ),
        (
            mod._rz_to_ppr,
            mod._rz_to_ppr_resources,
            {mod.resource_rep(qp.PauliRot, pauli_word="Z"): 1},
            {mod.resource_rep(qp.PauliRot, pauli_word="Z"): 1},
        ),
        (
            mod._rz_to_rx_cliff,
            mod._rz_to_rx_cliff_resources,
            {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RX, qp.Hadamard): 1},
            {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RX, qp.Hadamard): 1},
        ),
    ],
)
def test_rz_rule_resources(rule, plain_resources, plain_expected, rep_expected):
    assert plain_resources() == plain_expected
    resources = rule.compute_resources()
    assert resources.gate_counts == rep_expected
    assert resources.num_gates == sum(rep_expected.values())


def test_ry_to_rz_cliff_resources_consistency():
    plain = mod._ry_to_rz_cliff_resources()
    assert len(plain) == 1
    assert list(plain.values()) == [1]
    assert mod._ry_to_rz_cliff.compute_resources().gate_counts == plain


def test_rz_to_ry_cliff_resources_consistency():
    plain = mod._rz_to_ry_cliff_resources()
    assert len(plain) == 1
    assert list(plain.values()) == [1]
    assert mod._rz_to_ry_cliff.compute_resources().gate_counts == plain


RX_RULES = [mod._rx_to_rot, mod._rx_to_rz_ry, mod._rx_to_ry_cliff, mod._rx_to_rz_cliff, mod._rx_to_ppr]
RY_RULES = [mod._ry_to_rot, mod._ry_to_rz_rx, mod._ry_to_rx_cliff, mod._ry_to_rz_cliff, mod._ry_to_ppr]
RZ_RULES = [
    mod._rz_to_ps,
    mod._rz_to_rot,
    mod._rz_to_ry_rx,
    mod._rz_to_rx_cliff,
    mod._rz_to_ry_cliff,
    mod._rz_to_ppr,
]


@pytest.mark.parametrize("rule", RX_RULES)
def test_rx_decomposition_rule_matrix(rule):
    phi = 0.7
    ops = _capture(rule, phi, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(RX(phi, 0)))


@pytest.mark.parametrize("rule", RY_RULES)
def test_ry_decomposition_rule_matrix(rule):
    phi = 0.7
    ops = _capture(rule, phi, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(RY(phi, 0)))


@pytest.mark.parametrize("rule", RZ_RULES)
def test_rz_decomposition_rule_matrix(rule):
    phi = 0.7
    ops = _capture(rule, phi, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(RZ(phi, 0)))


def test_rot_decomposition_rule_matrix():
    ops = _capture(mod._rot_to_rz_ry_rz, 0.1, 0.2, 0.3, wires=0)
    assert [type(op) for op in ops] == [RZ, RY, RZ]
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(Rot(0.1, 0.2, 0.3, 0)))


@pytest.mark.parametrize("rule", [mod._adjoint_rot, mod._adjoint_u2, mod._adjoint_u3])
def test_adjoint_decomposition_rules(rule):
    params = {
        mod._adjoint_rot: (0.1, 0.2, 0.3),
        mod._adjoint_u2: (0.3, 0.4),
        mod._adjoint_u3: (0.2, 0.3, 0.4),
    }[rule]
    base = {mod._adjoint_rot: Rot, mod._adjoint_u2: U2, mod._adjoint_u3: U3}[rule]
    ops = _capture(rule, *params, wires=0)
    expected = qp.matrix(base(*params, wires=0)).conj().T
    _assert_close(_tape_matrix(ops, [0]), expected)


@pytest.mark.parametrize(
    "rule,base,params,expected",
    [
        (mod._u1_phaseshift, U1, (0.7,), {mod.resource_rep(PhaseShift): 1}),
        (
            mod._u2_phaseshift_rot,
            U2,
            (0.7, 0.4),
            {mod.resource_rep(PhaseShift): 2, mod.resource_rep(Rot): 1},
        ),
        (
            mod._u3_phaseshift_rot,
            U3,
            (0.2, 0.7, 0.4),
            {mod.resource_rep(PhaseShift): 2, mod.resource_rep(Rot): 1},
        ),
        (
            mod._phaseshift_to_rz_gp,
            PhaseShift,
            (0.7,),
            {mod.resource_rep(RZ): 1, mod.resource_rep(qp.GlobalPhase): 1},
        ),
    ],
)
def test_u_and_phaseshift_decomposition_rules(rule, base, params, expected):
    assert rule.compute_resources().gate_counts == expected
    ops = _capture(rule, *params, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(base(*params, wires=0)))


# ---------------------------------------------------------------------------
# Controlled resources and decompositions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resource_fn,controlled_cls",
    [
        (mod._controlled_rx_resource, qp.CRX),
        (mod._controlled_ry_resource, qp.CRY),
        (mod._controlled_rz_resource, qp.CRZ),
        (mod._controlled_rot_resource, qp.CRot),
    ],
)
def test_controlled_resource_single_control(resource_fn, controlled_cls):
    resources = resource_fn(0.7, num_control_wires=1, num_work_wires=0, work_wire_type=None)
    assert resources == {controlled_cls: 1}


def _mcr(num_control_wires, num_work_wires, work_wire_type):
    return mod.resource_rep(
        qp.MultiControlledX,
        num_control_wires=num_control_wires,
        num_zero_control_values=0,
        num_work_wires=num_work_wires,
        work_wire_type=work_wire_type,
    )


def test_controlled_rx_resource_multi_control():
    resources = mod._controlled_rx_resource(
        0.7, num_control_wires=3, num_work_wires=2, work_wire_type="zeroed"
    )
    assert resources == {qp.H: 2, qp.RZ: 2, _mcr(3, 2, "zeroed"): 2}


@pytest.mark.parametrize(
    "resource_fn,rotation_cls",
    [
        (mod._controlled_ry_resource, qp.RY),
        (mod._controlled_rz_resource, qp.RZ),
    ],
)
def test_controlled_rotation_resource_multi_control(resource_fn, rotation_cls):
    resources = resource_fn(0.7, num_control_wires=2, num_work_wires=1, work_wire_type="borrowed")
    assert resources == {rotation_cls: 2, _mcr(2, 1, "borrowed"): 2}


def test_controlled_rot_resource_multi_control():
    resources = mod._controlled_rot_resource(
        0.1, 0.2, 0.3, num_control_wires=2, num_work_wires=0, work_wire_type=None
    )
    assert resources == {qp.RZ: 3, qp.RY: 2, _mcr(2, 0, None): 2}


@pytest.mark.parametrize(
    "rule,base,params,expected",
    [
        (mod._controlled_rx_decomp, RX, (0.7,), {mod.resource_rep(qp.CRX): 1}),
        (mod._controlled_ry_decomp, RY, (0.7,), {mod.resource_rep(qp.CRY): 1}),
        (mod._controlled_rz_decomp, RZ, (0.7,), {mod.resource_rep(qp.CRZ): 1}),
        (mod._controlled_rot_decomp, Rot, (0.1, 0.2, 0.3), {mod.resource_rep(qp.CRot): 1}),
    ],
)
def test_controlled_decomposition_single_control(rule, base, params, expected):
    assert rule.compute_resources(num_control_wires=1, num_work_wires=0, work_wire_type=None).gate_counts == expected
    ops = _capture(
        rule, *params, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type="borrowed"
    )
    expected_matrix = qp.matrix(qp.ctrl(base(*params, wires=1), control=Wires([0])))
    _assert_close(_tape_matrix(ops, [0, 1]), expected_matrix)


@pytest.mark.parametrize(
    "rule,base,params",
    [
        (mod._controlled_rx_decomp, RX, (0.7,)),
        (mod._controlled_ry_decomp, RY, (0.7,)),
        (mod._controlled_rz_decomp, RZ, (0.7,)),
        (mod._controlled_rot_decomp, Rot, (0.1, 0.2, 0.3)),
    ],
)
def test_controlled_decomposition_multi_control(rule, base, params):
    ops = _capture(
        rule,
        *params,
        wires=[0, 1, 2],
        control_wires=[0, 1],
        work_wires=None,
        work_wire_type="borrowed",
    )
    expected_matrix = qp.matrix(qp.ctrl(base(*params, wires=2), control=Wires([0, 1])))
    _assert_close(_tape_matrix(ops, [0, 1, 2]), expected_matrix)


def test_cphase_to_ppr_resource():
    resources = mod._cphase_to_ppr_resource(2)
    assert resources == {
        mod.resource_rep(qp.PauliRot, pauli_word="Z"): 3,
        mod.resource_rep(qp.PauliRot, pauli_word="ZZ"): 3,
        mod.resource_rep(qp.PauliRot, pauli_word="ZZZ"): 1,
        mod.resource_rep(qp.GlobalPhase): 1,
    }
    assert mod._cphase_to_ppr.compute_resources(num_control_wires=2).gate_counts == resources


@pytest.mark.parametrize("num_control", [1, 2, 3])
def test_cphase_to_ppr_matrix(num_control):
    theta = 0.7
    wires = list(range(num_control + 1))
    ops = _capture(mod._cphase_to_ppr, theta, wires=wires)
    expected = qp.matrix(
        qp.ctrl(PhaseShift(theta, wires=wires[-1]), control=Wires(wires[:-1]))
    )
    _assert_close(_tape_matrix(ops, wires), expected)


# ---------------------------------------------------------------------------
# simplify()
# ---------------------------------------------------------------------------


def test_simplify_rx():
    op = RX(4 * np.pi, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    simplified = RX(0.3 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RX)
    _assert_close(simplified.data[0], 0.3)
    unchanged = RX(0.3, wires=0).simplify()
    assert isinstance(unchanged, RX)
    _assert_close(qp.matrix(unchanged), qp.matrix(RX(0.3, 0)))


def test_simplify_ry():
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    simplified = RY(-0.3, wires=0).simplify()
    assert isinstance(simplified, RY)
    _assert_close(simplified.data[0], (-0.3) % (4 * np.pi))
    _assert_close(qp.matrix(simplified), qp.matrix(RY(-0.3, 0)))


def test_simplify_rz():
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    simplified = RZ(0.3 + 8 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RZ)
    _assert_close(simplified.data[0], 0.3)


def test_simplify_phaseshift_and_u1():
    for cls in (PhaseShift, U1):
        assert isinstance(cls(2 * np.pi, wires=0).simplify(), qp.Identity)
        simplified = cls(0.3 + 2 * np.pi, wires=0).simplify()
        assert isinstance(simplified, cls)
        _assert_close(simplified.data[0], 0.3)


def test_simplify_rot_branches():
    identity = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(identity, qp.Identity)

    rx = Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    _assert_close(rx.data[0], 0.5)

    ry = Rot(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    _assert_close(ry.data[0], 0.5)

    rz = Rot(0.3, 0.0, 0.4, wires=0).simplify()
    assert isinstance(rz, RZ)
    _assert_close(rz.data[0], 0.7)

    hadamard = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(hadamard, mod.Hadamard)

    generic = Rot(0.13, 0.57, 0.99, wires=0).simplify()
    assert isinstance(generic, Rot)
    _assert_close(generic.data, [0.13, 0.57, 0.99])


def test_simplify_rot_matches_original_matrix():
    for op in [
        Rot(0.0, 0.0, 0.0, wires=0),
        Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0),
        Rot(0.0, 0.5, 0.0, wires=0),
        Rot(0.3, 0.0, 0.4, wires=0),
        Rot(np.pi, np.pi / 2, 0.0, wires=0),
        Rot(0.13, 0.57, 0.99, wires=0),
    ]:
        _assert_global_phase_close(qp.matrix(op.simplify()), qp.matrix(op))


def test_simplify_u2_branches():
    ry = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    _assert_close(ry.data[0], np.pi / 2)

    rx1 = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx1, RX)
    _assert_close(rx1.data[0], np.pi / 2)

    rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx2, RX)
    _assert_close(rx2.data[0], 3 * np.pi / 2)

    generic = U2(0.2, 0.4, wires=0).simplify()
    assert isinstance(generic, U2)
    _assert_close(generic.data, [0.2, 0.4])


def test_simplify_u3_branches():
    identity = U3(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(identity, qp.Identity)

    phase = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(phase, PhaseShift)
    _assert_close(phase.data[0], 0.5)

    rx = U3(0.4, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    _assert_close(rx.data[0], 0.4)

    ry = U3(0.4, 0.0, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    _assert_close(ry.data[0], 0.4)

    generic = U3(0.4, 0.5, 0.6, wires=0).simplify()
    assert isinstance(generic, U3)
    _assert_close(generic.data, [0.4, 0.5, 0.6])


# ---------------------------------------------------------------------------
# Module level helpers
# ---------------------------------------------------------------------------


def test_can_replace():
    assert mod._can_replace(0.0, 0.0)
    assert mod._can_replace(1e-12, 0.0)
    assert not mod._can_replace(0.1, 0.0)
    assert mod._can_replace(np.array([0.0, 1e-12]), np.array([0.0, 0.0]))


def test_can_replace_rejects_requires_grad():
    value = pnp.array(0.0, requires_grad=True)
    assert not mod._can_replace(value, 0.0)


def test_stack_last():
    result = mod.stack_last([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
    assert result.shape == (2, 2)
    _assert_close(result, np.array([[1.0, 3.0], [2.0, 4.0]]))


def test_stack_last_batches_last_axis():
    result = mod.stack_last([np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])])
    assert result.shape == (3, 2)
    _assert_close(result, np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]))


# ---------------------------------------------------------------------------
# Refinement pass: rule metadata, gate identities, op-level decompositions,
# differentiability and controlled matrices.
# ---------------------------------------------------------------------------

ALL_RULES = (
    RX_RULES
    + RY_RULES
    + RZ_RULES
    + [
        mod._rot_to_rz_ry_rz,
        mod._adjoint_rot,
        mod._adjoint_u2,
        mod._adjoint_u3,
        mod._u1_phaseshift,
        mod._u2_phaseshift_rot,
        mod._u3_phaseshift_rot,
        mod._phaseshift_to_rz_gp,
        mod._controlled_rx_decomp,
        mod._controlled_ry_decomp,
        mod._controlled_rz_decomp,
        mod._controlled_rot_decomp,
        mod._cphase_to_ppr,
    ]
)


@pytest.mark.parametrize("rule", ALL_RULES)
def test_decomposition_rule_metadata(rule):
    assert isinstance(rule.name, str) and rule.name
    assert rule.exact_resources is True
    assert callable(rule.is_applicable)
    assert callable(rule.compute_resources)
    assert callable(rule)


def test_rot_matches_ry_and_rz_at_special_angles():
    _assert_close(qp.matrix(Rot(0.0, 0.7, 0.0, 0)), qp.matrix(RY(0.7, 0)))
    _assert_close(qp.matrix(Rot(0.3, 0.0, 0.4, 0)), qp.matrix(RZ(0.7, 0)))


def test_u2_is_u3_at_pi_over_two():
    _assert_close(qp.matrix(U2(0.2, 0.4, 0)), qp.matrix(U3(np.pi / 2, 0.2, 0.4, 0)))


def test_u1_equals_phaseshift():
    _assert_close(qp.matrix(U1(0.5, 0)), qp.matrix(PhaseShift(0.5, 0)))


@pytest.mark.parametrize(
    "base,params",
    [
        (PhaseShift, (1.234,)),
        (Rot, (1.2, 2.3, 3.4)),
        (U1, (1.234,)),
        (U2, (1.23, 2.34)),
        (U3, (1.23, 2.34, 3.45)),
    ],
)
def test_op_level_decomposition_matches_static(base, params):
    op = base(*params, wires=0)
    ops = op.decomposition()
    static = base.compute_decomposition(*params, wires=0)
    assert [type(o) for o in ops] == [type(o) for o in static]
    _assert_close(_tape_matrix(ops, [0]), _tape_matrix(static, [0]))


@pytest.mark.parametrize(
    "cls,expected_grad",
    [
        (RX, lambda t: -math.sin(t)),
        (RY, lambda t: -math.sin(t)),
        (RZ, lambda t: 0.0),
    ],
)
def test_gradient_of_expectation_value(cls, expected_grad):
    dev = qp.device("default.qubit")

    @qp.qnode(dev)
    def circuit(x):
        cls(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    theta = 0.42
    grad = qp.grad(circuit)(pnp.array(theta, requires_grad=True))
    _assert_close(float(grad), expected_grad(theta), atol=1e-7)


@pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, Rot])
def test_controlled_operator_matches_ctrl(cls):
    params = {
        RX: (0.3,),
        RY: (0.3,),
        RZ: (0.3,),
        PhaseShift: (0.3,),
        Rot: (0.1, 0.2, 0.3),
    }[cls]
    op = cls(*params, wires=1)
    controlled = op._controlled(Wires([0]))
    _assert_close(qp.matrix(controlled), qp.matrix(qp.ctrl(op, control=Wires([0]))))


def test_stack_last_with_matrix_blocks():
    a = np.arange(4, dtype=float).reshape(2, 2)
    b = a + 10
    result = mod.stack_last([a, b])
    assert result.shape == (2, 2, 2)
    _assert_close(result[..., 0], a)
    _assert_close(result[..., 1], b)


@pytest.mark.parametrize(
    "op",
    [Rot(0.1, 0.2, 0.3, wires=0), U2(0.1, 0.2, wires=0), U3(0.1, 0.2, 0.3, wires=0)],
)
def test_integer_power_multi_param_gates(op):
    powered = op.pow(2)
    assert len(powered) == 2
    assert all(isinstance(p, type(op)) for p in powered)
    product = qp.matrix(qp.tape.QuantumScript(powered), wire_order=[0])
    _assert_close(product, np.linalg.matrix_power(qp.matrix(op), 2))
    assert op.pow(0) == []
    _assert_close(qp.matrix(qp.tape.QuantumScript(op.pow(0)), wire_order=[0]), np.eye(2))


@pytest.mark.parametrize(
    "cls,params",
    [
        (RX, (np.array([0.1, 0.2, 0.3]),)),
        (RY, (np.array([0.1, 0.2, 0.3]),)),
        (RZ, (np.array([0.1, 0.2, 0.3]),)),
        (PhaseShift, (np.array([0.1, 0.2, 0.3]),)),
        (Rot, (np.array([0.1, 0.2]), np.array([0.3, 0.4]), np.array([0.5, 0.6]))),
    ],
)
def test_batched_adjoint(cls, params):
    op = cls(*params, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, cls)
    _assert_close(qp.matrix(adj), np.conjugate(np.transpose(qp.matrix(op), axes=(0, 2, 1))))


@pytest.mark.parametrize("num_control", [1, 2, 3, 4])
def test_cphase_to_ppr_resource_formula(num_control):
    expected = {
        mod.resource_rep(qp.PauliRot, pauli_word="Z" * i): math.comb(num_control + 1, i)
        for i in range(1, num_control + 2)
    }
    expected[mod.resource_rep(qp.GlobalPhase)] = 1
    assert mod._cphase_to_ppr_resource(num_control) == expected
    resources = mod._cphase_to_ppr.compute_resources(num_control_wires=num_control)
    assert resources.gate_counts == expected
    assert resources.num_gates == sum(expected.values())


def test_can_replace_accepts_sequences():
    assert mod._can_replace([0.0, 1e-12], [0.0, 0.0])
    assert not mod._can_replace([0.0, 0.1], [0.0, 0.0])


def test_stack_last_is_stack_along_last_axis():
    assert mod.stack_last.func is qp.math.stack
    assert mod.stack_last.keywords == {"axis": -1}
