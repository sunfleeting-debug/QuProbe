# === Segment 0 ===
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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.wires import Wires

def ref_rx(theta):
    c, s = (math.cos(theta / 2), math.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def ref_ry(theta):
    c, s = (math.cos(theta / 2), math.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def ref_rz(theta):
    return np.array([[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex)

def ref_phaseshift(phi):
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)

def ref_rot(phi, theta, omega):
    c, s = (math.cos(theta / 2), math.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def ref_u2(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def ref_u3(theta, phi, delta):
    c, s = (math.cos(theta / 2), math.sin(theta / 2))
    return np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]], dtype=complex)
CASES = [(RX, ref_rx, (0.7,)), (RY, ref_ry, (0.7,)), (RZ, ref_rz, (-0.35,)), (PhaseShift, ref_phaseshift, (0.7,)), (Rot, ref_rot, (0.1, 0.2, 0.3)), (U1, ref_phaseshift, (0.7,)), (U2, ref_u2, (0.1, 0.2)), (U3, ref_u3, (0.1, 0.2, 0.3))]
SINGLE_PARAM_CASES = [c for c in CASES if len(c[2]) == 1]
POW_SUPPORTED = [(RX, (0.7,)), (RY, (0.7,)), (RZ, (0.7,)), (PhaseShift, (0.7,)), (U1, (0.7,))]

def _capture(rule, *params, wires, **kwargs):
    """Run a decomposition rule inside a tape and return the recorded ops."""
    with qp.tape.QuantumTape() as tape:
        rule(*params, wires=wires, **kwargs)
    return tape.operations

def _tape_matrix(ops, wire_order):
    return qp.matrix(qp.tape.QuantumScript(ops), wire_order=list(wire_order))

def _assert_close(a, b, atol=1e-08):
    assert np.asarray(a).shape == np.asarray(b).shape
    assert np.allclose(a, b, atol=atol)

def _assert_global_phase_close(a, b, atol=1e-08):
    """Assert ``a == c * b`` for some unit-modulus complex scalar ``c``."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    assert a.shape == b.shape
    mask = np.abs(b) > 1e-12
    assert np.allclose(a[~mask], 0.0, atol=atol)
    ratios = a[mask] / b[mask]
    assert np.allclose(ratios, ratios[0], atol=atol)

@pytest.mark.parametrize('cls,_,params', CASES)
def test_class_attributes_s0_1(cls, _, params):
    assert issubclass(cls, Operation)
    assert cls.num_wires == 1
    assert cls.num_params == len(params)
    assert cls.ndim_params == (0,) * len(params)
    assert cls.grad_method == 'A'
    assert cls.parameter_frequencies == [(1,)] * len(params)
    assert cls.resource_keys == set()

@pytest.mark.parametrize('cls,basis', [(RX, 'X'), (RY, 'Y'), (RZ, 'Z'), (PhaseShift, 'Z')])
def test_basis_attribute_s0_2(cls, basis):
    assert cls.basis == basis

def test_resource_params_is_empty_s0_3():
    for cls, _, params in CASES:
        op = cls(*params, wires=0)
        assert op.resource_params == {}

def test_operations_are_single_wire_s0_4():
    for cls, _, params in CASES:
        op = cls(*params, wires=3)
        assert op.wires == Wires([3])
        assert op.num_wires == 1

@pytest.mark.parametrize('cls,ref,params', CASES)
def test_compute_matrix_matches_reference_s0_5(cls, ref, params):
    mat = cls.compute_matrix(*params)
    _assert_close(mat, ref(*params))

@pytest.mark.parametrize('cls,ref,params', CASES)
def test_compute_matrix_is_unitary_s0_6(cls, ref, params):
    mat = cls.compute_matrix(*params)
    _assert_close(mat @ mat.conj().T, np.eye(2))

@pytest.mark.parametrize('cls,ref,params', CASES)
def test_matrix_method_matches_compute_matrix_s0_7(cls, ref, params):
    op = cls(*params, wires=0)
    _assert_close(qp.matrix(op), cls.compute_matrix(*params))

@pytest.mark.parametrize('cls,ref,params', CASES)
def test_compute_matrix_is_complex_s0_8(cls, ref, params):
    assert np.iscomplexobj(cls.compute_matrix(*params))

@pytest.mark.parametrize('cls,ref,params', CASES)
def test_batched_compute_matrix_s0_9(cls, ref, params):
    batch = 3
    batched = tuple((np.linspace(0.05, 0.7, batch) + i * 0.1 for i in range(len(params))))
    mat = cls.compute_matrix(*batched)
    assert mat.shape == (batch, 2, 2)
    for k in range(batch):
        _assert_close(mat[k], ref(*[p[k] for p in batched]))

def test_phaseshift_and_u1_matrices_agree_s0_10():
    phi = 0.63
    _assert_close(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi))

def test_rotation_matrices_at_known_angles_s0_11():
    _assert_close(ref_rz(np.pi), np.diag([-1j, 1j]))
    _assert_close(qp.matrix(RX(np.pi, 0)), ref_rx(np.pi))
    _assert_close(qp.matrix(RY(np.pi, 0)), ref_ry(np.pi))
    _assert_close(qp.matrix(RZ(np.pi, 0)), ref_rz(np.pi))

@pytest.mark.parametrize('cls,params', [(RX, (0.7,)), (RY, (0.7,)), (RZ, (-0.35,))])
@pytest.mark.parametrize('fmt', ['csr', 'csc'])
def test_compute_sparse_matrix_s0_12(cls, params, fmt):
    dense = cls.compute_matrix(*params)
    sparse_mat = cls.compute_sparse_matrix(*params, format=fmt)
    assert sparse.issparse(sparse_mat)
    _assert_close(sparse_mat.toarray(), dense)

@pytest.mark.parametrize('cls,params', [(RX, (0.4,)), (RY, (0.4,)), (RZ, (0.4,))])
def test_sparse_matrix_default_format_is_csr_s0_13(cls, params):
    assert cls.compute_sparse_matrix(*params).format == 'csr'

@pytest.mark.parametrize('cls,ref,params', [(RZ, ref_rz, (0.7,)), (PhaseShift, ref_phaseshift, (0.7,))])
def test_compute_eigvals_match_matrix_diagonal_s0_14(cls, ref, params):
    eigvals = cls.compute_eigvals(*params)
    _assert_close(eigvals, np.diag(cls.compute_matrix(*params)))

@pytest.mark.parametrize('cls', [RZ, PhaseShift])
def test_batched_compute_eigvals_s0_15(cls):
    values = np.array([0.1, 0.2, 0.3])
    eigvals = cls.compute_eigvals(values)
    assert eigvals.shape == (3, 2)
    for k, v in enumerate(values):
        _assert_close(eigvals[k], cls.compute_eigvals(float(v)))

def test_rz_eigvals_are_phase_factors_s0_16():
    theta = 0.9
    eigvals = RZ.compute_eigvals(theta)
    _assert_close(eigvals, [np.exp(-0.5j * theta), np.exp(0.5j * theta)])

@pytest.mark.parametrize('cls,ref,params', CASES)
def test_adjoint_matrix_is_conjugate_transpose_s0_17(cls, ref, params):
    op = cls(*params, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, cls)
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)

def test_adjoint_scalar_rotations_negate_parameter_s0_18():
    for cls in (RX, RY, RZ, PhaseShift, U1):
        op = cls(0.42, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, cls)
        _assert_close(adj.data[0], -0.42)

def test_adjoint_rot_reverses_angles_s0_19():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    _assert_close(adj.parameters, (-0.3, -0.2, -0.1))
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)

def test_adjoint_u2_formula_s0_20():
    op = U2(0.3, 0.4, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_phi = (np.pi - 0.4) % (2 * np.pi)
    expected_delta = (np.pi - 0.3) % (2 * np.pi)
    _assert_close(adj.parameters[0], expected_phi)
    _assert_close(adj.parameters[1], expected_delta)
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)

def test_adjoint_u3_formula_s0_21():
    op = U3(0.2, 0.3, 0.4, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    _assert_close(adj.parameters[0], 0.2)
    _assert_close(adj.parameters[1], (np.pi - 0.4) % (2 * np.pi))
    _assert_close(adj.parameters[2], (np.pi - 0.3) % (2 * np.pi))
    _assert_close(qp.matrix(adj), qp.matrix(op).conj().T)

@pytest.mark.parametrize('cls,params', POW_SUPPORTED)
def test_pow_integer_matches_matrix_power_s0_22(cls, params):
    op = cls(*params, wires=0)
    powered = op.pow(3)
    assert len(powered) == 1
    assert isinstance(powered[0], cls)
    _assert_close(powered[0].data[0], 3 * params[0])
    _assert_close(qp.matrix(powered[0]), np.linalg.matrix_power(qp.matrix(op), 3))

@pytest.mark.parametrize('cls,params', POW_SUPPORTED)
def test_pow_non_integer_matrix_power_s0_23(cls, params):
    op = cls(*params, wires=0)
    z = 1.5
    powered = op.pow(z)
    assert len(powered) == 1
    _assert_close(powered[0].data[0], z * params[0])
    _assert_close(qp.matrix(powered[0]), expm(z * logm(qp.matrix(op))), atol=1e-07)

@pytest.mark.parametrize('cls,params', POW_SUPPORTED)
def test_pow_zero_gives_identity_matrix_s0_24(cls, params):
    op = cls(*params, wires=0)
    _assert_close(qp.matrix(op.pow(0)[0]), np.eye(2))

@pytest.mark.parametrize('op', [Rot(0.1, 0.2, 0.3, wires=0), U2(0.1, 0.2, wires=0), U3(0.1, 0.2, 0.3, wires=0)])
def test_pow_non_integer_undefined_for_multi_param_gates_s0_25(op):
    with pytest.raises(PowUndefinedError):
        op.pow(1.5)

def test_generator_of_rx_ry_rz_s0_26():
    _assert_close(qp.matrix(RX(0.3, wires=0).generator()), qp.matrix(qp.Hamiltonian([-0.5], [qp.PauliX(0)])))
    _assert_close(qp.matrix(RY(0.3, wires=0).generator()), qp.matrix(qp.Hamiltonian([-0.5], [qp.PauliY(0)])))
    _assert_close(qp.matrix(RZ(0.3, wires=0).generator()), qp.matrix(qp.Hamiltonian([-0.5], [qp.PauliZ(0)])))

@pytest.mark.parametrize('cls', [PhaseShift, U1])
def test_generator_of_phase_gates_is_projector_s0_27(cls):
    gen = cls(0.3, wires=0).generator()
    assert isinstance(gen, qp.Projector)
    _assert_close(qp.matrix(gen), np.diag([0.0, 1.0]))

def test_single_qubit_rot_angles_s0_28():
    _assert_close(RX(0.3, wires=0).single_qubit_rot_angles(), [np.pi / 2, 0.3, -np.pi / 2])
    _assert_close(RY(0.3, wires=0).single_qubit_rot_angles(), [0.0, 0.3, 0.0])
    _assert_close(RZ(0.3, wires=0).single_qubit_rot_angles(), [0.3, 0.0, 0.0])
    _assert_close(PhaseShift(0.3, wires=0).single_qubit_rot_angles(), [0.3, 0.0, 0.0])
    _assert_close(Rot(0.1, 0.2, 0.3, wires=0).single_qubit_rot_angles(), [0.1, 0.2, 0.3])

@pytest.mark.parametrize('cls,params,expected_cls', [(RX, (0.3,), qp.CRX), (RY, (0.3,), qp.CRY), (RZ, (0.3,), qp.CRZ), (PhaseShift, (0.3,), qp.ControlledPhaseShift), (Rot, (0.1, 0.2, 0.3), qp.CRot)])
def test_controlled_method_s0_29(cls, params, expected_cls):
    op = cls(*params, wires=0)
    controlled = op._controlled(Wires([1]))
    assert isinstance(controlled, expected_cls)
    assert controlled.wires == Wires([1, 0])

def test_phaseshift_label_uses_rphi_s0_30():
    assert PhaseShift(0.3, wires=0).label() == 'Rϕ'
    assert PhaseShift(0.3, wires=0).label(decimals=2).startswith('Rϕ')

def test_rx_label_s0_31():
    assert RX(0.3, wires=0).label() == 'RX'

@pytest.mark.parametrize('cls', [RX, RY, RZ])
def test_compute_decomposition_undefined_for_rotations_s0_32(cls):
    assert cls.has_decomposition is False
    with pytest.raises(DecompositionUndefinedError):
        cls.compute_decomposition(0.7, wires=0)

@pytest.mark.parametrize('cls', [RX, RY, RZ])
def test_decomposition_method_raises_s0_33(cls):
    with pytest.raises(DecompositionUndefinedError):
        cls(0.7, wires=0).decomposition()

def test_explicit_decompositions_defined_s0_34():
    for cls in (Rot, PhaseShift, U1, U2, U3):
        assert cls.has_decomposition is True
        assert len(cls.compute_decomposition(*[0.3] * cls.num_params, wires=0)) >= 1

def test_phaseshift_compute_decomposition_s0_35():
    ops = PhaseShift.compute_decomposition(1.234, wires=0)
    assert len(ops) == 2
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], qp.GlobalPhase)
    _assert_close(ops[0].data[0], 1.234)
    _assert_close(ops[1].data[0], -1.234 / 2)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(PhaseShift(1.234, 0)))

def test_rot_compute_decomposition_s0_36():
    ops = Rot.compute_decomposition(1.2, 2.3, 3.4, wires=0)
    classes = [type(op) for op in ops]
    assert classes == [RZ, RY, RZ]
    _assert_close([op.data[0] for op in ops], [1.2, 2.3, 3.4])
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(Rot(1.2, 2.3, 3.4, 0)))

def test_u1_compute_decomposition_s0_37():
    ops = U1.compute_decomposition(1.234, wires=0)
    assert len(ops) == 1
    assert isinstance(ops[0], PhaseShift)
    _assert_close(ops[0].data[0], 1.234)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(U1(1.234, 0)))

@pytest.mark.parametrize('cls', [U2, U3])
def test_u2_u3_compute_decomposition_structure_s0_38(cls):
    ops = cls.compute_decomposition(1.23, 2.34, wires=0) if cls is U2 else cls.compute_decomposition(1.23, 2.34, 3.45, wires=0)
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert all((isinstance(op, PhaseShift) for op in ops[1:]))

def test_u2_compute_decomposition_values_s0_39():
    phi, delta = (1.23, 2.34)
    ops = U2.compute_decomposition(phi, delta, wires=0)
    _assert_close(ops[0].parameters[0], delta)
    _assert_close(ops[0].parameters[1], np.pi / 2)
    _assert_close(ops[0].parameters[2], -delta)
    _assert_close(ops[1].data[0], delta)
    _assert_close(ops[2].data[0], phi)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(U2(phi, delta, 0)))

def test_u3_compute_decomposition_values_s0_40():
    theta, phi, delta = (1.23, 2.34, 3.45)
    ops = U3.compute_decomposition(theta, phi, delta, wires=0)
    _assert_close(ops[0].parameters[0], delta)
    _assert_close(ops[0].parameters[1], theta)
    _assert_close(ops[0].parameters[2], -delta)
    _assert_close(ops[1].data[0], delta)
    _assert_close(ops[2].data[0], phi)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(U3(theta, phi, delta, 0)))

@pytest.mark.parametrize('rule,plain_resources,plain_expected,rep_expected', [(mod._rx_to_rot, mod._rx_to_rot_resources, {Rot: 1}, {mod.resource_rep(Rot): 1}), (mod._rx_to_rz_ry, mod._rx_to_rz_ry_resources, {RZ: 2, RY: 1}, {mod.resource_rep(RZ): 2, mod.resource_rep(RY): 1}), (mod._rx_to_ppr, mod._rx_to_ppr_resources, {mod.resource_rep(qp.PauliRot, pauli_word='X'): 1}, {mod.resource_rep(qp.PauliRot, pauli_word='X'): 1}), (mod._rx_to_ry_cliff, mod._rx_to_ry_cliff_resources, {mod.change_op_basis_resource_rep(qp.S, qp.RY): 1}, {mod.change_op_basis_resource_rep(qp.S, qp.RY): 1}), (mod._rx_to_rz_cliff, mod._rx_to_rz_cliff_resources, {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1}, {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1})])
def test_rx_rule_resources_s0_41(rule, plain_resources, plain_expected, rep_expected):
    assert plain_resources() == plain_expected
    resources = rule.compute_resources()
    assert resources.gate_counts == rep_expected
    assert resources.num_gates == sum(rep_expected.values())

@pytest.mark.parametrize('rule,plain_resources,plain_expected,rep_expected', [(mod._ry_to_rot, mod._ry_to_rot_resources, {Rot: 1}, {mod.resource_rep(Rot): 1}), (mod._ry_to_rz_rx, mod._ry_to_rz_rx_resources, {RZ: 2, RX: 1}, {mod.resource_rep(RZ): 2, mod.resource_rep(RX): 1}), (mod._ry_to_ppr, mod._ry_to_ppr_resources, {mod.resource_rep(qp.PauliRot, pauli_word='Y'): 1}, {mod.resource_rep(qp.PauliRot, pauli_word='Y'): 1}), (mod._ry_to_rx_cliff, mod._ry_to_rx_cliff_resources, {mod.change_op_basis_resource_rep(mod.adjoint_resource_rep(qp.S), qp.RX, qp.S): 1}, {mod.change_op_basis_resource_rep(mod.adjoint_resource_rep(qp.S), qp.RX, qp.S): 1})])
def test_ry_rule_resources_s0_42(rule, plain_resources, plain_expected, rep_expected):
    assert plain_resources() == plain_expected
    resources = rule.compute_resources()
    assert resources.gate_counts == rep_expected
    assert resources.num_gates == sum(rep_expected.values())

@pytest.mark.parametrize('rule,plain_resources,plain_expected,rep_expected', [(mod._rz_to_ps, mod._rz_to_ps_resources, {PhaseShift: 1, qp.GlobalPhase: 1}, {mod.resource_rep(PhaseShift): 1, mod.resource_rep(qp.GlobalPhase): 1}), (mod._rz_to_rot, mod._rz_to_rot_resources, {Rot: 1}, {mod.resource_rep(Rot): 1}), (mod._rz_to_ry_rx, mod._rz_to_ry_rx_resources, {RY: 2, RX: 1}, {mod.resource_rep(RY): 2, mod.resource_rep(RX): 1}), (mod._rz_to_ppr, mod._rz_to_ppr_resources, {mod.resource_rep(qp.PauliRot, pauli_word='Z'): 1}, {mod.resource_rep(qp.PauliRot, pauli_word='Z'): 1}), (mod._rz_to_rx_cliff, mod._rz_to_rx_cliff_resources, {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RX, qp.Hadamard): 1}, {mod.change_op_basis_resource_rep(qp.Hadamard, qp.RX, qp.Hadamard): 1})])
def test_rz_rule_resources_s0_43(rule, plain_resources, plain_expected, rep_expected):
    assert plain_resources() == plain_expected
    resources = rule.compute_resources()
    assert resources.gate_counts == rep_expected
    assert resources.num_gates == sum(rep_expected.values())

def test_ry_to_rz_cliff_resources_consistency_s0_44():
    plain = mod._ry_to_rz_cliff_resources()
    assert len(plain) == 1
    assert list(plain.values()) == [1]
    assert mod._ry_to_rz_cliff.compute_resources().gate_counts == plain

def test_rz_to_ry_cliff_resources_consistency_s0_45():
    plain = mod._rz_to_ry_cliff_resources()
    assert len(plain) == 1
    assert list(plain.values()) == [1]
    assert mod._rz_to_ry_cliff.compute_resources().gate_counts == plain
RX_RULES = [mod._rx_to_rot, mod._rx_to_rz_ry, mod._rx_to_ry_cliff, mod._rx_to_rz_cliff, mod._rx_to_ppr]
RY_RULES = [mod._ry_to_rot, mod._ry_to_rz_rx, mod._ry_to_rx_cliff, mod._ry_to_rz_cliff, mod._ry_to_ppr]
RZ_RULES = [mod._rz_to_ps, mod._rz_to_rot, mod._rz_to_ry_rx, mod._rz_to_rx_cliff, mod._rz_to_ry_cliff, mod._rz_to_ppr]

@pytest.mark.parametrize('rule', RX_RULES)
def test_rx_decomposition_rule_matrix_s0_46(rule):
    phi = 0.7
    ops = _capture(rule, phi, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(RX(phi, 0)))

@pytest.mark.parametrize('rule', RY_RULES)
def test_ry_decomposition_rule_matrix_s0_47(rule):
    phi = 0.7
    ops = _capture(rule, phi, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(RY(phi, 0)))

@pytest.mark.parametrize('rule', RZ_RULES)
def test_rz_decomposition_rule_matrix_s0_48(rule):
    phi = 0.7
    ops = _capture(rule, phi, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(RZ(phi, 0)))

def test_rot_decomposition_rule_matrix_s0_49():
    ops = _capture(mod._rot_to_rz_ry_rz, 0.1, 0.2, 0.3, wires=0)
    assert [type(op) for op in ops] == [RZ, RY, RZ]
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(Rot(0.1, 0.2, 0.3, 0)))

@pytest.mark.parametrize('rule', [mod._adjoint_rot, mod._adjoint_u2, mod._adjoint_u3])
def test_adjoint_decomposition_rules_s0_50(rule):
    params = {mod._adjoint_rot: (0.1, 0.2, 0.3), mod._adjoint_u2: (0.3, 0.4), mod._adjoint_u3: (0.2, 0.3, 0.4)}[rule]
    base = {mod._adjoint_rot: Rot, mod._adjoint_u2: U2, mod._adjoint_u3: U3}[rule]
    ops = _capture(rule, *params, wires=0)
    expected = qp.matrix(base(*params, wires=0)).conj().T
    _assert_close(_tape_matrix(ops, [0]), expected)

@pytest.mark.parametrize('rule,base,params,expected', [(mod._u1_phaseshift, U1, (0.7,), {mod.resource_rep(PhaseShift): 1}), (mod._u2_phaseshift_rot, U2, (0.7, 0.4), {mod.resource_rep(PhaseShift): 2, mod.resource_rep(Rot): 1}), (mod._u3_phaseshift_rot, U3, (0.2, 0.7, 0.4), {mod.resource_rep(PhaseShift): 2, mod.resource_rep(Rot): 1}), (mod._phaseshift_to_rz_gp, PhaseShift, (0.7,), {mod.resource_rep(RZ): 1, mod.resource_rep(qp.GlobalPhase): 1})])
def test_u_and_phaseshift_decomposition_rules_s0_51(rule, base, params, expected):
    assert rule.compute_resources().gate_counts == expected
    ops = _capture(rule, *params, wires=0)
    _assert_close(_tape_matrix(ops, [0]), qp.matrix(base(*params, wires=0)))

@pytest.mark.parametrize('resource_fn,controlled_cls', [(mod._controlled_rx_resource, qp.CRX), (mod._controlled_ry_resource, qp.CRY), (mod._controlled_rz_resource, qp.CRZ), (mod._controlled_rot_resource, qp.CRot)])
def test_controlled_resource_single_control_s0_52(resource_fn, controlled_cls):
    resources = resource_fn(0.7, num_control_wires=1, num_work_wires=0, work_wire_type=None)
    assert resources == {controlled_cls: 1}

def _mcr(num_control_wires, num_work_wires, work_wire_type):
    return mod.resource_rep(qp.MultiControlledX, num_control_wires=num_control_wires, num_zero_control_values=0, num_work_wires=num_work_wires, work_wire_type=work_wire_type)

def test_controlled_rx_resource_multi_control_s0_53():
    resources = mod._controlled_rx_resource(0.7, num_control_wires=3, num_work_wires=2, work_wire_type='zeroed')
    assert resources == {qp.H: 2, qp.RZ: 2, _mcr(3, 2, 'zeroed'): 2}

@pytest.mark.parametrize('resource_fn,rotation_cls', [(mod._controlled_ry_resource, qp.RY), (mod._controlled_rz_resource, qp.RZ)])
def test_controlled_rotation_resource_multi_control_s0_54(resource_fn, rotation_cls):
    resources = resource_fn(0.7, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
    assert resources == {rotation_cls: 2, _mcr(2, 1, 'borrowed'): 2}

def test_controlled_rot_resource_multi_control_s0_55():
    resources = mod._controlled_rot_resource(0.1, 0.2, 0.3, num_control_wires=2, num_work_wires=0, work_wire_type=None)
    assert resources == {qp.RZ: 3, qp.RY: 2, _mcr(2, 0, None): 2}

@pytest.mark.parametrize('rule,base,params,expected', [(mod._controlled_rx_decomp, RX, (0.7,), {mod.resource_rep(qp.CRX): 1}), (mod._controlled_ry_decomp, RY, (0.7,), {mod.resource_rep(qp.CRY): 1}), (mod._controlled_rz_decomp, RZ, (0.7,), {mod.resource_rep(qp.CRZ): 1}), (mod._controlled_rot_decomp, Rot, (0.1, 0.2, 0.3), {mod.resource_rep(qp.CRot): 1})])
def test_controlled_decomposition_single_control_s0_56(rule, base, params, expected):
    assert rule.compute_resources(num_control_wires=1, num_work_wires=0, work_wire_type=None).gate_counts == expected
    ops = _capture(rule, *params, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    expected_matrix = qp.matrix(qp.ctrl(base(*params, wires=1), control=Wires([0])))
    _assert_close(_tape_matrix(ops, [0, 1]), expected_matrix)

@pytest.mark.parametrize('rule,base,params', [(mod._controlled_rx_decomp, RX, (0.7,)), (mod._controlled_ry_decomp, RY, (0.7,)), (mod._controlled_rz_decomp, RZ, (0.7,)), (mod._controlled_rot_decomp, Rot, (0.1, 0.2, 0.3))])
def test_controlled_decomposition_multi_control_s0_57(rule, base, params):
    ops = _capture(rule, *params, wires=[0, 1, 2], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    expected_matrix = qp.matrix(qp.ctrl(base(*params, wires=2), control=Wires([0, 1])))
    _assert_close(_tape_matrix(ops, [0, 1, 2]), expected_matrix)

def test_cphase_to_ppr_resource_s0_58():
    resources = mod._cphase_to_ppr_resource(2)
    assert resources == {mod.resource_rep(qp.PauliRot, pauli_word='Z'): 3, mod.resource_rep(qp.PauliRot, pauli_word='ZZ'): 3, mod.resource_rep(qp.PauliRot, pauli_word='ZZZ'): 1, mod.resource_rep(qp.GlobalPhase): 1}
    assert mod._cphase_to_ppr.compute_resources(num_control_wires=2).gate_counts == resources

@pytest.mark.parametrize('num_control', [1, 2, 3])
def test_cphase_to_ppr_matrix_s0_59(num_control):
    theta = 0.7
    wires = list(range(num_control + 1))
    ops = _capture(mod._cphase_to_ppr, theta, wires=wires)
    expected = qp.matrix(qp.ctrl(PhaseShift(theta, wires=wires[-1]), control=Wires(wires[:-1])))
    _assert_close(_tape_matrix(ops, wires), expected)

def test_simplify_rx_s0_60():
    op = RX(4 * np.pi, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    simplified = RX(0.3 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RX)
    _assert_close(simplified.data[0], 0.3)
    unchanged = RX(0.3, wires=0).simplify()
    assert isinstance(unchanged, RX)
    _assert_close(qp.matrix(unchanged), qp.matrix(RX(0.3, 0)))

def test_simplify_ry_s0_61():
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    simplified = RY(-0.3, wires=0).simplify()
    assert isinstance(simplified, RY)
    _assert_close(simplified.data[0], -0.3 % (4 * np.pi))
    _assert_close(qp.matrix(simplified), qp.matrix(RY(-0.3, 0)))

def test_simplify_rz_s0_62():
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    simplified = RZ(0.3 + 8 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RZ)
    _assert_close(simplified.data[0], 0.3)

def test_simplify_phaseshift_and_u1_s0_63():
    for cls in (PhaseShift, U1):
        assert isinstance(cls(2 * np.pi, wires=0).simplify(), qp.Identity)
        simplified = cls(0.3 + 2 * np.pi, wires=0).simplify()
        assert isinstance(simplified, cls)
        _assert_close(simplified.data[0], 0.3)

def test_simplify_rot_branches_s0_64():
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

def test_simplify_rot_matches_original_matrix_s0_65():
    for op in [Rot(0.0, 0.0, 0.0, wires=0), Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0), Rot(0.0, 0.5, 0.0, wires=0), Rot(0.3, 0.0, 0.4, wires=0), Rot(np.pi, np.pi / 2, 0.0, wires=0), Rot(0.13, 0.57, 0.99, wires=0)]:
        _assert_global_phase_close(qp.matrix(op.simplify()), qp.matrix(op))

def test_simplify_u2_branches_s0_66():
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

def test_simplify_u3_branches_s0_67():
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

def test_can_replace_s0_68():
    assert mod._can_replace(0.0, 0.0)
    assert mod._can_replace(1e-12, 0.0)
    assert not mod._can_replace(0.1, 0.0)
    assert mod._can_replace(np.array([0.0, 1e-12]), np.array([0.0, 0.0]))

def test_can_replace_rejects_requires_grad_s0_69():
    value = pnp.array(0.0, requires_grad=True)
    assert not mod._can_replace(value, 0.0)

def test_stack_last_s0_70():
    result = mod.stack_last([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
    assert result.shape == (2, 2)
    _assert_close(result, np.array([[1.0, 3.0], [2.0, 4.0]]))

def test_stack_last_batches_last_axis_s0_71():
    result = mod.stack_last([np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])])
    assert result.shape == (3, 2)
    _assert_close(result, np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]))
ALL_RULES = RX_RULES + RY_RULES + RZ_RULES + [mod._rot_to_rz_ry_rz, mod._adjoint_rot, mod._adjoint_u2, mod._adjoint_u3, mod._u1_phaseshift, mod._u2_phaseshift_rot, mod._u3_phaseshift_rot, mod._phaseshift_to_rz_gp, mod._controlled_rx_decomp, mod._controlled_ry_decomp, mod._controlled_rz_decomp, mod._controlled_rot_decomp, mod._cphase_to_ppr]

@pytest.mark.parametrize('rule', ALL_RULES)
def test_decomposition_rule_metadata_s0_72(rule):
    assert isinstance(rule.name, str) and rule.name
    assert rule.exact_resources is True
    assert callable(rule.is_applicable)
    assert callable(rule.compute_resources)
    assert callable(rule)

def test_rot_matches_ry_and_rz_at_special_angles_s0_73():
    _assert_close(qp.matrix(Rot(0.0, 0.7, 0.0, 0)), qp.matrix(RY(0.7, 0)))
    _assert_close(qp.matrix(Rot(0.3, 0.0, 0.4, 0)), qp.matrix(RZ(0.7, 0)))

def test_u2_is_u3_at_pi_over_two_s0_74():
    _assert_close(qp.matrix(U2(0.2, 0.4, 0)), qp.matrix(U3(np.pi / 2, 0.2, 0.4, 0)))

def test_u1_equals_phaseshift_s0_75():
    _assert_close(qp.matrix(U1(0.5, 0)), qp.matrix(PhaseShift(0.5, 0)))

@pytest.mark.parametrize('base,params', [(PhaseShift, (1.234,)), (Rot, (1.2, 2.3, 3.4)), (U1, (1.234,)), (U2, (1.23, 2.34)), (U3, (1.23, 2.34, 3.45))])
def test_op_level_decomposition_matches_static_s0_76(base, params):
    op = base(*params, wires=0)
    ops = op.decomposition()
    static = base.compute_decomposition(*params, wires=0)
    assert [type(o) for o in ops] == [type(o) for o in static]
    _assert_close(_tape_matrix(ops, [0]), _tape_matrix(static, [0]))

@pytest.mark.parametrize('cls,expected_grad', [(RX, lambda t: -math.sin(t)), (RY, lambda t: -math.sin(t)), (RZ, lambda t: 0.0)])
def test_gradient_of_expectation_value_s0_77(cls, expected_grad):
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit(x):
        cls(x, wires=0)
        return qp.expval(qp.PauliZ(0))
    theta = 0.42
    grad = qp.grad(circuit)(pnp.array(theta, requires_grad=True))
    _assert_close(float(grad), expected_grad(theta), atol=1e-07)

@pytest.mark.parametrize('cls', [RX, RY, RZ, PhaseShift, Rot])
def test_controlled_operator_matches_ctrl_s0_78(cls):
    params = {RX: (0.3,), RY: (0.3,), RZ: (0.3,), PhaseShift: (0.3,), Rot: (0.1, 0.2, 0.3)}[cls]
    op = cls(*params, wires=1)
    controlled = op._controlled(Wires([0]))
    _assert_close(qp.matrix(controlled), qp.matrix(qp.ctrl(op, control=Wires([0]))))

def test_stack_last_with_matrix_blocks_s0_79():
    a = np.arange(4, dtype=float).reshape(2, 2)
    b = a + 10
    result = mod.stack_last([a, b])
    assert result.shape == (2, 2, 2)
    _assert_close(result[..., 0], a)
    _assert_close(result[..., 1], b)

@pytest.mark.parametrize('op', [Rot(0.1, 0.2, 0.3, wires=0), U2(0.1, 0.2, wires=0), U3(0.1, 0.2, 0.3, wires=0)])
def test_integer_power_multi_param_gates_s0_80(op):
    powered = op.pow(2)
    assert len(powered) == 2
    assert all((isinstance(p, type(op)) for p in powered))
    product = qp.matrix(qp.tape.QuantumScript(powered), wire_order=[0])
    _assert_close(product, np.linalg.matrix_power(qp.matrix(op), 2))
    assert op.pow(0) == []
    _assert_close(qp.matrix(qp.tape.QuantumScript(op.pow(0)), wire_order=[0]), np.eye(2))

@pytest.mark.parametrize('cls,params', [(RX, (np.array([0.1, 0.2, 0.3]),)), (RY, (np.array([0.1, 0.2, 0.3]),)), (RZ, (np.array([0.1, 0.2, 0.3]),)), (PhaseShift, (np.array([0.1, 0.2, 0.3]),)), (Rot, (np.array([0.1, 0.2]), np.array([0.3, 0.4]), np.array([0.5, 0.6])))])
def test_batched_adjoint_s0_81(cls, params):
    op = cls(*params, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, cls)
    _assert_close(qp.matrix(adj), np.conjugate(np.transpose(qp.matrix(op), axes=(0, 2, 1))))

@pytest.mark.parametrize('num_control', [1, 2, 3, 4])
def test_cphase_to_ppr_resource_formula_s0_82(num_control):
    expected = {mod.resource_rep(qp.PauliRot, pauli_word='Z' * i): math.comb(num_control + 1, i) for i in range(1, num_control + 2)}
    expected[mod.resource_rep(qp.GlobalPhase)] = 1
    assert mod._cphase_to_ppr_resource(num_control) == expected
    resources = mod._cphase_to_ppr.compute_resources(num_control_wires=num_control)
    assert resources.gate_counts == expected
    assert resources.num_gates == sum(expected.values())

def test_can_replace_accepts_sequences_s0_83():
    assert mod._can_replace([0.0, 1e-12], [0.0, 0.0])
    assert not mod._can_replace([0.0, 0.1], [0.0, 0.0])

def test_stack_last_is_stack_along_last_axis_s0_84():
    assert mod.stack_last.func is qp.math.stack
    assert mod.stack_last.keywords == {'axis': -1}

# === Segment 1 ===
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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.wires import Wires

def test_qsc_r1_rz_compute_matrix_exact_complex_entries_s1_1():
    """RZ.compute_matrix must produce exact complex diagonal entries with nonzero imaginary parts."""
    theta = 0.37
    M = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 0])) > 0.001
    assert abs(np.imag(M[1, 1])) > 0.001
    assert M[0, 1] == 0
    assert M[1, 0] == 0

def test_qsc_r1_rz_compute_eigvals_exact_complex_entries_s1_2():
    """RZ.compute_eigvals must produce exact complex eigenvalues (conjugate pair)."""
    theta = 0.73
    ev = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=complex)
    np.testing.assert_allclose(np.asarray(ev), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(ev[0])) > 0.001
    assert abs(np.imag(ev[1])) > 0.001

def test_qsc_r1_phaseshift_compute_matrix_exact_complex_entries_s1_3():
    """PhaseShift.compute_matrix must produce exact complex diagonal entries."""
    phi = 0.41
    M = PhaseShift.compute_matrix(phi)
    expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[1, 1])) > 0.001
    assert M[0, 0] == 1.0
    assert M[0, 1] == 0
    assert M[1, 0] == 0

def test_qsc_r1_phaseshift_compute_eigvals_exact_complex_entries_s1_4():
    """PhaseShift.compute_eigvals must produce exact complex eigenvalues [1, exp(i phi)]."""
    phi = 0.29
    ev = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(np.asarray(ev), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(ev[1])) > 0.001
    assert ev[0] == 1.0

def test_qsc_r1_rx_compute_matrix_exact_complex_entries_s1_5():
    """RX.compute_matrix must produce exact complex entries with nonzero imaginary off-diagonals."""
    theta = 0.61
    M = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 1])) > 0.001
    assert abs(np.imag(M[1, 0])) > 0.001
    assert np.imag(M[0, 0]) == 0.0

def test_qsc_r1_ry_compute_matrix_exact_complex_entries_s1_6():
    """RY.compute_matrix must produce exact real entries (no imaginary part)."""
    theta = 0.53
    M = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.imag(M), 0.0, atol=1e-12)

def test_qsc_r1_rot_compute_matrix_exact_complex_entries_s1_7():
    """Rot.compute_matrix must produce exact complex entries with nontrivial phases."""
    phi, theta, omega = (0.37, 0.73, 0.19)
    M = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert np.all(np.abs(np.imag(M)) > 0.001)

def test_qsc_r1_u1_compute_matrix_exact_complex_entries_s1_8():
    """U1.compute_matrix must produce exact complex diagonal entries."""
    phi = 0.47
    M = U1.compute_matrix(phi)
    expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[1, 1])) > 0.001

def test_qsc_r1_u2_compute_matrix_exact_complex_entries_s1_9():
    """U2.compute_matrix must produce exact complex entries."""
    phi, delta = (0.37, 0.73)
    M = U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 1])) > 0.001
    assert abs(np.imag(M[1, 0])) > 0.001

def test_qsc_r1_u3_compute_matrix_exact_complex_entries_s1_10():
    """U3.compute_matrix must produce exact complex entries."""
    theta, phi, delta = (0.37, 0.73, 0.19)
    M = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 1])) > 0.001
    assert abs(np.imag(M[1, 0])) > 0.001

def test_qsc_r1_rz_compute_matrix_batched_complex_phases_s1_11():
    """RZ.compute_matrix with batched theta must produce correct batched complex diagonals."""
    thetas = np.array([0.37, 0.73, 1.11])
    M = np.asarray(RZ.compute_matrix(thetas))
    assert M.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        expected = np.array([[np.exp(-0.5j * t), 0.0], [0.0, np.exp(0.5j * t)]], dtype=complex)
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_batched_complex_phases_s1_12():
    """RZ.compute_eigvals with batched theta must produce correct batched complex eigenvalues."""
    thetas = np.array([0.37, 0.73, 1.11])
    ev = np.asarray(RZ.compute_eigvals(thetas))
    assert ev.shape == (3, 2)
    for i, t in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * t), np.exp(0.5j * t)], dtype=complex)
        np.testing.assert_allclose(ev[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_batched_complex_phases_s1_13():
    """PhaseShift.compute_matrix with batched phi must produce correct batched complex diagonals."""
    phis = np.array([0.29, 0.41, 0.97])
    M = np.asarray(PhaseShift.compute_matrix(phis))
    assert M.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * p)]], dtype=complex)
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_compute_eigvals_batched_complex_phases_s1_14():
    """PhaseShift.compute_eigvals with batched phi must produce correct batched complex eigenvalues."""
    phis = np.array([0.29, 0.41, 0.97])
    ev = np.asarray(PhaseShift.compute_eigvals(phis))
    assert ev.shape == (3, 2)
    for i, p in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * p)], dtype=complex)
        np.testing.assert_allclose(ev[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_generator_and_adjoint_and_pow_s1_15():
    op = RX(0.37, wires=0)
    gen = op.generator()
    expected = -0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), expected, rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -0.37, rtol=1e-12, atol=1e-12)
    pw = op.pow(2.5)
    assert len(pw) == 1 and isinstance(pw[0], RX)
    np.testing.assert_allclose(pw[0].data[0], 0.37 * 2.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_generator_and_adjoint_and_pow_s1_16():
    op = RY(0.53, wires=0)
    gen = op.generator()
    expected = -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), expected, rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -0.53, rtol=1e-12, atol=1e-12)
    pw = op.pow(3)
    np.testing.assert_allclose(pw[0].data[0], 0.53 * 3, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_generator_and_adjoint_and_pow_s1_17():
    op = RZ(0.61, wires=0)
    gen = op.generator()
    expected = -0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), expected, rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -0.61, rtol=1e-12, atol=1e-12)
    pw = op.pow(0.5)
    np.testing.assert_allclose(pw[0].data[0], 0.61 * 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_generator_and_adjoint_and_pow_s1_18():
    op = PhaseShift(0.47, wires=0)
    gen = op.generator()
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), expected, rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -0.47, rtol=1e-12, atol=1e-12)
    pw = op.pow(2)
    np.testing.assert_allclose(pw[0].data[0], 0.47 * 2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_generator_and_adjoint_and_pow_s1_19():
    op = U1(0.31, wires=0)
    gen = op.generator()
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), expected, rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -0.31, rtol=1e-12, atol=1e-12)
    pw = op.pow(3)
    np.testing.assert_allclose(pw[0].data[0], 0.31 * 3, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_adjoint_and_single_qubit_rot_angles_s1_20():
    op = Rot(0.37, 0.73, 0.19, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data, [-0.19, -0.73, -0.37], rtol=1e-12, atol=1e-12)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.37, 0.73, 0.19], rtol=1e-12, atol=1e-12)

def test_qsc_r1_u2_adjoint_exact_s1_21():
    op = U2(0.37, 0.73, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    new_delta = (np.pi - 0.37) % (2 * np.pi)
    new_phi = (np.pi - 0.73) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], new_phi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], new_delta, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_adjoint_exact_s1_22():
    op = U3(0.37, 0.73, 0.19, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    new_delta = (np.pi - 0.73) % (2 * np.pi)
    new_phi = (np.pi - 0.19) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], new_phi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(adj.data[2], new_delta, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_sparse_matrix_matches_dense_s1_23():
    theta = 0.61
    dense = np.asarray(RX.compute_matrix(theta))
    sp = RX.compute_sparse_matrix(theta, format='csr')
    np.testing.assert_allclose(sp.toarray(), dense, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_sparse_matrix_matches_dense_s1_24():
    theta = 0.53
    dense = np.asarray(RY.compute_matrix(theta))
    sp = RY.compute_sparse_matrix(theta, format='csr')
    np.testing.assert_allclose(sp.toarray(), dense, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_sparse_matrix_matches_dense_s1_25():
    theta = 0.37
    dense = np.asarray(RZ.compute_matrix(theta))
    sp = RZ.compute_sparse_matrix(theta, format='csr')
    np.testing.assert_allclose(sp.toarray(), dense, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_decomposition_raises_s1_26():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=0)

def test_qsc_r1_ry_decomposition_raises_s1_27():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.53, wires=0)

def test_qsc_r1_rz_decomposition_raises_s1_28():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.61, wires=0)

def test_qsc_r1_phaseshift_decomposition_exact_s1_29():
    phi = 0.47
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], -phi / 2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_decomposition_exact_s1_30():
    phi = 0.31
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u2_decomposition_exact_s1_31():
    phi, delta = (0.37, 0.73)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)
    np.testing.assert_allclose(decomp[0].data, [delta, np.pi / 2, -delta], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], delta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[2].data[0], phi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_decomposition_exact_s1_32():
    theta, phi, delta = (0.37, 0.73, 0.19)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)
    np.testing.assert_allclose(decomp[0].data, [delta, theta, -delta], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], delta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[2].data[0], phi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_decomposition_exact_s1_33():
    phi, theta, omega = (0.37, 0.73, 0.19)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], theta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(decomp[2].data[0], omega, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_single_qubit_rot_angles_exact_s1_34():
    op = RX(0.37, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(angles[1], 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_single_qubit_rot_angles_exact_s1_35():
    op = RY(0.53, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, 0.53, 0.0], rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_single_qubit_rot_angles_exact_s1_36():
    op = RZ(0.61, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.61, 0.0, 0.0], rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_single_qubit_rot_angles_exact_s1_37():
    op = PhaseShift(0.47, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.47, 0.0, 0.0], rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_label_s1_38():
    op = PhaseShift(0.47, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_qsc_r1_rx_simplify_identity_and_nonzero_s1_39():
    op0 = RX(0.0, wires=0)
    s0 = op0.simplify()
    assert isinstance(s0, qp.Identity)
    op1 = RX(0.37, wires=0)
    s1 = op1.simplify()
    assert isinstance(s1, RX)
    np.testing.assert_allclose(s1.data[0], 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_simplify_identity_and_nonzero_s1_40():
    op0 = RY(0.0, wires=0)
    assert isinstance(op0.simplify(), qp.Identity)
    op1 = RY(0.53, wires=0)
    s1 = op1.simplify()
    assert isinstance(s1, RY)
    np.testing.assert_allclose(s1.data[0], 0.53, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_simplify_identity_and_nonzero_s1_41():
    op0 = RZ(0.0, wires=0)
    assert isinstance(op0.simplify(), qp.Identity)
    op1 = RZ(0.61, wires=0)
    s1 = op1.simplify()
    assert isinstance(s1, RZ)
    np.testing.assert_allclose(s1.data[0], 0.61, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_simplify_identity_and_nonzero_s1_42():
    op0 = PhaseShift(0.0, wires=0)
    assert isinstance(op0.simplify(), qp.Identity)
    op1 = PhaseShift(0.47, wires=0)
    s1 = op1.simplify()
    assert isinstance(s1, PhaseShift)
    np.testing.assert_allclose(s1.data[0], 0.47, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_simplify_identity_and_nonzero_s1_43():
    op0 = U1(0.0, wires=0)
    assert isinstance(op0.simplify(), qp.Identity)
    op1 = U1(0.31, wires=0)
    s1 = op1.simplify()
    assert isinstance(s1, U1)
    np.testing.assert_allclose(s1.data[0], 0.31, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_simplify_identity_s1_44():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_qsc_r1_rot_simplify_to_rx_s1_45():
    op = Rot(np.pi / 2, 0.37, 7 * np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_simplify_to_ry_s1_46():
    op = Rot(0.0, 0.37, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_simplify_to_rz_s1_47():
    op = Rot(0.37, 0.0, 0.19, wires=0)
    s = op.simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], (0.37 + 0.19) % (4 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_simplify_to_hadamard_s1_48():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Hadamard)

def test_qsc_r1_u2_simplify_to_ry_s1_49():
    op = U2(0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u2_simplify_to_rx_s1_50():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_simplify_identity_s1_51():
    op = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_qsc_r1_u3_simplify_to_phaseshift_s1_52():
    op = U3(0.0, 0.37, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_simplify_to_rx_s1_53():
    op = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_simplify_to_ry_s1_54():
    op = U3(0.37, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('mat', [RX.compute_matrix(0.37), RY.compute_matrix(0.53), RZ.compute_matrix(0.61), PhaseShift.compute_matrix(0.47), Rot.compute_matrix(0.37, 0.73, 0.19), U1.compute_matrix(0.31), U2.compute_matrix(0.37, 0.73), U3.compute_matrix(0.37, 0.73, 0.19)])
def test_qsc_r1_all_gates_unitary_s1_55(mat):
    M = np.asarray(mat)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r1_rz_adjoint_matrix_equals_conj_transpose_s1_56():
    theta = 0.61
    M = np.asarray(RZ.compute_matrix(theta))
    M_adj = np.asarray(RZ.compute_matrix(-theta))
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_adjoint_matrix_equals_conj_transpose_s1_57():
    phi = 0.47
    M = np.asarray(PhaseShift.compute_matrix(phi))
    M_adj = np.asarray(PhaseShift.compute_matrix(-phi))
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_adjoint_matrix_equals_conj_transpose_s1_58():
    phi, theta, omega = (0.37, 0.73, 0.19)
    M = np.asarray(Rot.compute_matrix(phi, theta, omega))
    M_adj = np.asarray(Rot.compute_matrix(-omega, -theta, -phi))
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_adjoint_matrix_equals_conj_transpose_s1_59():
    theta, phi, delta = (0.37, 0.73, 0.19)
    M = np.asarray(U3.compute_matrix(theta, phi, delta))
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    M_adj = np.asarray(U3.compute_matrix(theta, new_phi, new_delta))
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u2_adjoint_matrix_equals_conj_transpose_s1_60():
    phi, delta = (0.37, 0.73)
    M = np.asarray(U2.compute_matrix(phi, delta))
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    M_adj = np.asarray(U2.compute_matrix(new_phi, new_delta))
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u1_decomposition_matrix_matches_s1_61():
    phi = 0.31
    decomp = U1.compute_decomposition(phi, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = np.asarray(qp.matrix(op)) @ U
    expected = np.asarray(U1.compute_matrix(phi))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u2_decomposition_matrix_matches_s1_62():
    phi, delta = (0.37, 0.73)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = np.asarray(qp.matrix(op)) @ U
    expected = np.asarray(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u3_decomposition_matrix_matches_s1_63():
    theta, phi, delta = (0.37, 0.73, 0.19)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = np.asarray(qp.matrix(op)) @ U
    expected = np.asarray(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_rot_decomposition_matrix_matches_s1_64():
    phi, theta, omega = (0.37, 0.73, 0.19)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = np.asarray(qp.matrix(op)) @ U
    expected = np.asarray(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_controlled_dispatch_types_s1_65():
    assert isinstance(RX(0.37, wires=0)._controlled(Wires(1)), qp.CRX)
    assert isinstance(RY(0.53, wires=0)._controlled(Wires(1)), qp.CRY)
    assert isinstance(RZ(0.61, wires=0)._controlled(Wires(1)), qp.CRZ)
    assert isinstance(PhaseShift(0.47, wires=0)._controlled(Wires(1)), qp.ControlledPhaseShift)
    assert isinstance(Rot(0.37, 0.73, 0.19, wires=0)._controlled(Wires(1)), qp.CRot)

def test_qsc_r1_resource_params_empty_s1_66():
    assert RX(0.37, wires=0).resource_params == {}
    assert RY(0.53, wires=0).resource_params == {}
    assert RZ(0.61, wires=0).resource_params == {}
    assert PhaseShift(0.47, wires=0).resource_params == {}
    assert Rot(0.37, 0.73, 0.19, wires=0).resource_params == {}
    assert U1(0.31, wires=0).resource_params == {}
    assert U2(0.37, 0.73, wires=0).resource_params == {}
    assert U3(0.37, 0.73, 0.19, wires=0).resource_params == {}

def test_qsc_r1_can_replace_helper_s1_67():
    assert mod._can_replace(0.0, 0.0) is True
    assert mod._can_replace(0.0, 1.0) is False
    assert mod._can_replace(np.pi, np.pi) is True

# === Segment 2 ===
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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.wires import Wires

def test_qsc_r1_phaseshift_decomposition_matrix_matches_s2_1():
    phi = 0.47
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        m = np.asarray(qp.matrix(op))
        if m.shape == (2, 2):
            U = m @ U
        elif m.shape == (1, 1):
            U = m[0, 0] * np.eye(2, dtype=complex) @ U
        else:
            raise AssertionError(f'Unexpected matrix shape {m.shape}')
    expected = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

# === Segment 3 ===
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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.wires import Wires

def test_qsc_r2_rz_compute_matrix_complex_phase_exact_s3_1():
    """RZ.compute_matrix must produce exact complex phases (L554/L557 path)."""
    theta = 0.73
    mat = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0.0 + 0j], [0.0 + 0j, np.exp(0.5j * theta)]], dtype=complex)
    np.testing.assert_allclose(np.asarray(mat), expected, rtol=1e-09, atol=1e-12)
    assert abs(np.imag(mat[0, 0])) > 0.001
    assert abs(np.imag(mat[1, 1])) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_complex_phase_exact_s3_2():
    """RZ.compute_eigvals must produce exact conjugate phase pair (L604/L605 path)."""
    theta = 1.37
    ev = np.asarray(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-09, atol=1e-12)
    assert abs(np.imag(ev[0])) > 0.001
    mat = np.asarray(RZ.compute_matrix(theta))
    np.testing.assert_allclose(np.diag(mat), ev, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_complex_phase_exact_s3_3():
    """PhaseShift.compute_matrix must produce exact complex phase (L827 path)."""
    phi = 0.91
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    expected = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)
    assert abs(np.imag(mat[1, 1])) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_complex_phase_exact_s3_4():
    """PhaseShift.compute_eigvals must produce [1, exp(i phi)] (L872 path)."""
    phi = 1.23
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0 + 0j, np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)
    assert abs(np.imag(ev[1])) > 0.001
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(np.diag(mat), ev, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_batched_s3_5():
    """PhaseShift.compute_matrix batched path (L833-L840)."""
    phis = np.array([0.0, 0.5, 1.0, 1.5])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, np.exp(1j * phi)]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_batched_s3_6():
    """PhaseShift.compute_eigvals batched path (L875-L880)."""
    phis = np.array([0.0, 0.5, 1.0, 1.5])
    evs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert evs.shape == (4, 2)
    for i, phi in enumerate(phis):
        np.testing.assert_allclose(evs[i], np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_exact_complex_s3_7():
    """Rot.compute_matrix exact complex entries (L1057-L1087)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)
    assert abs(np.imag(mat[0, 1])) > 0.001
    assert abs(np.imag(mat[1, 0])) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_batched_s3_8():
    """Rot.compute_matrix batched path (L1072-L1087)."""
    phis = np.array([0.1, 0.2])
    thetas = np.array([0.3, 0.4])
    omegas = np.array([0.5, 0.6])
    mats = np.asarray(Rot.compute_matrix(phis, thetas, omegas))
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        expected = np.asarray(Rot.compute_matrix(phis[i], thetas[i], omegas[i]))
        np.testing.assert_allclose(mats[i], expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_exact_complex_s3_9():
    """U3.compute_matrix exact complex entries (L1620-L1644)."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)
    assert abs(np.imag(mat[0, 1])) > 0.001
    assert abs(np.imag(mat[1, 0])) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_batched_s3_10():
    """U3.compute_matrix batched path (L1635-L1644)."""
    thetas = np.array([0.1, 0.2])
    phis = np.array([0.3, 0.4])
    deltas = np.array([0.5, 0.6])
    mats = np.asarray(U3.compute_matrix(thetas, phis, deltas))
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        expected = np.asarray(U3.compute_matrix(thetas[i], phis[i], deltas[i]))
        np.testing.assert_allclose(mats[i], expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_matrix_eigvals_consistency_s3_11():
    """RZ matrix diagonal must equal eigvals for several angles."""
    for theta in [0.0, 0.37, 0.73, 1.11, 2.5, -1.3]:
        mat = np.asarray(RZ.compute_matrix(theta))
        ev = np.asarray(RZ.compute_eigvals(theta))
        np.testing.assert_allclose(np.diag(mat), ev, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_matrix_eigvals_consistency_s3_12():
    """PhaseShift matrix diagonal must equal eigvals for several angles."""
    for phi in [0.0, 0.37, 0.73, 1.11, 2.5, -1.3]:
        mat = np.asarray(PhaseShift.compute_matrix(phi))
        ev = np.asarray(PhaseShift.compute_eigvals(phi))
        np.testing.assert_allclose(np.diag(mat), ev, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_phaseshift_relation_s3_13():
    """RZ(theta) == PhaseShift(theta) * GlobalPhase(-theta/2) up to global phase."""
    theta = 0.73
    rz = np.asarray(RZ.compute_matrix(theta))
    ps = np.asarray(PhaseShift.compute_matrix(theta))
    expected = np.exp(-0.5j * theta) * ps
    np.testing.assert_allclose(rz, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u1_equals_phaseshift_s3_14():
    """U1(phi) matrix must equal PhaseShift(phi) matrix."""
    phi = 0.91
    u1 = np.asarray(U1.compute_matrix(phi))
    ps = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(u1, ps, rtol=1e-09, atol=1e-12)

def test_qsc_r2_adjoint_roundtrip_matrices_s3_15():
    """Adjoint of each gate must invert its matrix."""
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,)), (PhaseShift, (0.73,)), (U1, (0.73,)), (U2, (0.73, 1.11)), (U3, (0.37, 0.73, 1.11)), (Rot, (0.37, 0.73, 1.11))]:
        mat = np.asarray(op.compute_matrix(*params))
        adj = op(*params, wires=0).adjoint()
        adj_mat = np.asarray(adj.matrix())
        np.testing.assert_allclose(adj_mat @ mat, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pow_matches_matrix_power_s3_16():
    """pow(z) matrix must equal matrix**z for integer z."""
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,)), (PhaseShift, (0.73,)), (U1, (0.73,))]:
        mat = np.asarray(op.compute_matrix(*params))
        for z in [2, 3]:
            powed = op(*params, wires=0).pow(z)
            assert len(powed) == 1
            pow_mat = np.asarray(powed[0].matrix())
            np.testing.assert_allclose(pow_mat, np.linalg.matrix_power(mat, z), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_generator_projector_s3_17():
    """PhaseShift generator is |1><1| projector."""
    gen = PhaseShift(0.5, wires=0).generator()
    gen_mat = qp.matrix(gen)
    expected = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    np.testing.assert_allclose(gen_mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_simplify_identity_cases_s3_18():
    """Simplify must return Identity for zero parameters."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r2_simplify_rot_special_cases_s3_19():
    """Rot.simplify special cases: RX, RY, RZ, Hadamard."""
    r = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 0.73, rtol=1e-09, atol=1e-12)
    r = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    r = Rot(0.3, 0.0, 0.4, wires=0).simplify()
    assert isinstance(r, RZ)
    np.testing.assert_allclose(r.data[0], 0.7, rtol=1e-09, atol=1e-12)
    r = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(r, qp.Hadamard)

def test_qsc_r2_simplify_u3_special_cases_s3_20():
    """U3.simplify special cases."""
    r = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, PhaseShift)
    r = U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    r = U3(0.73, 0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)

def test_qsc_r2_simplify_u2_special_cases_s3_21():
    """U2.simplify special cases."""
    r = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    r = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    r = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)

def test_qsc_r2_single_qubit_rot_angles_s3_22():
    """single_qubit_rot_angles must reproduce the matrix via Rot."""
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,)), (PhaseShift, (0.73,))]:
        inst = op(*params, wires=0)
        angles = inst.single_qubit_rot_angles()
        mat = np.asarray(op.compute_matrix(*params))
        rot_mat = np.asarray(Rot.compute_matrix(*angles))
        overlap = np.trace(rot_mat.conj().T @ mat) / 2
        assert abs(abs(overlap) - 1.0) < 1e-09

def test_qsc_r2_controlled_returns_correct_type_s3_23():
    """_controlled must return the correct controlled gate type."""
    assert isinstance(RX(0.5, wires=0)._controlled(Wires([1])), qp.CRX)
    assert isinstance(RY(0.5, wires=0)._controlled(Wires([1])), qp.CRY)
    assert isinstance(RZ(0.5, wires=0)._controlled(Wires([1])), qp.CRZ)
    assert isinstance(PhaseShift(0.5, wires=0)._controlled(Wires([1])), qp.ControlledPhaseShift)
    assert isinstance(Rot(0.1, 0.2, 0.3, wires=0)._controlled(Wires([1])), qp.CRot)

def test_qsc_r2_decomposition_undefined_s3_24():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_r2_sparse_matrix_matches_dense_s3_25():
    """compute_sparse_matrix must match compute_matrix for RX/RY/RZ."""
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,))]:
        dense = np.asarray(op.compute_matrix(*params))
        sp = op.compute_sparse_matrix(*params)
        np.testing.assert_allclose(sp.toarray(), dense, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_label_s3_26():
    """PhaseShift.label must use Rϕ base label."""
    label = PhaseShift(0.5, wires=0).label()
    assert 'Rϕ' in label

def test_qsc_r2_rz_batched_matrix_consistency_s3_27():
    """RZ batched matrix must match per-element matrices."""
    thetas = np.array([0.1, 0.5, 1.0, 2.0])
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (4, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], np.asarray(RZ.compute_matrix(t)), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_batched_eigvals_consistency_s3_28():
    """RZ batched eigvals must match per-element eigvals."""
    thetas = np.array([0.1, 0.5, 1.0, 2.0])
    evs = np.asarray(RZ.compute_eigvals(thetas))
    assert evs.shape == (4, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(evs[i], np.asarray(RZ.compute_eigvals(t)), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u1_batched_matrix_consistency_s3_29():
    """U1 batched matrix must match per-element matrices."""
    phis = np.array([0.1, 0.5, 1.0, 2.0])
    mats = np.asarray(U1.compute_matrix(phis))
    assert mats.shape == (4, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], np.asarray(U1.compute_matrix(p)), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u2_batched_matrix_consistency_s3_30():
    """U2 batched matrix must match per-element matrices."""
    phis = np.array([0.1, 0.5])
    deltas = np.array([0.3, 0.7])
    mats = np.asarray(U2.compute_matrix(phis, deltas))
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(mats[i], np.asarray(U2.compute_matrix(phis[i], deltas[i])), rtol=1e-09, atol=1e-12)

def test_qsc_r2_adjoint_u2_u3_modulo_s3_31():
    """U2/U3 adjoint must use modulo arithmetic correctly."""
    phi, delta = (0.73, 1.11)
    u2 = U2(phi, delta, wires=0)
    adj = u2.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(adj.data[0], (np.pi - delta) % (2 * np.pi), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], (np.pi - phi) % (2 * np.pi), rtol=1e-09, atol=1e-12)
    theta, phi, delta = (0.37, 0.73, 1.11)
    u3 = U3(theta, phi, delta, wires=0)
    adj = u3.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(adj.data[0], theta, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], (np.pi - delta) % (2 * np.pi), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(adj.data[2], (np.pi - phi) % (2 * np.pi), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_adjoint_swaps_params_s3_32():
    """Rot adjoint must swap phi/omega and negate all."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    adj = Rot(phi, theta, omega, wires=0).adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -omega, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], -theta, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(adj.data[2], -phi, rtol=1e-09, atol=1e-12)

def test_qsc_r2_gate_action_on_plus_state_s3_33():
    """Gate action on |+> must match matrix @ |+>."""
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,)), (PhaseShift, (0.73,)), (U1, (0.73,)), (U2, (0.73, 1.11)), (U3, (0.37, 0.73, 1.11)), (Rot, (0.37, 0.73, 1.11))]:
        mat = np.asarray(op.compute_matrix(*params))
        expected = mat @ plus
        inst = op(*params, wires=0)
        actual = np.asarray(qp.matrix(inst)) @ plus
        np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_gate_action_on_plus_i_state_s3_34():
    """Gate action on |+i> must match matrix @ |+i>."""
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,)), (PhaseShift, (0.73,)), (U3, (0.37, 0.73, 1.11))]:
        mat = np.asarray(op.compute_matrix(*params))
        expected = mat @ plus_i
        inst = op(*params, wires=0)
        actual = np.asarray(qp.matrix(inst)) @ plus_i
        np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_noncommuting_rotations_s3_35():
    """RX and RZ must not commute for generic angles."""
    a = 0.37
    b = 0.73
    rx = np.asarray(RX.compute_matrix(a))
    rz = np.asarray(RZ.compute_matrix(b))
    comm = rx @ rz - rz @ rx
    assert np.linalg.norm(comm) > 0.001

def test_qsc_r2_rz_phaseshift_commute_s3_36():
    """RZ and PhaseShift are both diagonal, so they commute."""
    a = 0.37
    b = 0.73
    rz = np.asarray(RZ.compute_matrix(a))
    ps = np.asarray(PhaseShift.compute_matrix(b))
    np.testing.assert_allclose(rz @ ps, ps @ rz, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u2_equals_u3_with_pi_half_s3_37():
    """U2(phi, delta) == U3(pi/2, phi, delta)."""
    phi, delta = (0.73, 1.11)
    u2 = np.asarray(U2.compute_matrix(phi, delta))
    u3 = np.asarray(U3.compute_matrix(np.pi / 2, phi, delta))
    np.testing.assert_allclose(u2, u3, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u1_equals_u3_with_zero_theta_s3_38():
    """U1(phi) == U3(0, phi, 0) up to global phase."""
    phi = 0.91
    u1 = np.asarray(U1.compute_matrix(phi))
    u3 = np.asarray(U3.compute_matrix(0.0, phi, 0.0))
    np.testing.assert_allclose(u1, u3, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_equals_phaseshift_times_global_phase_s3_39():
    """RZ(theta) == exp(-i theta/2) * PhaseShift(theta)."""
    for theta in [0.37, 0.73, 1.11, 2.5]:
        rz = np.asarray(RZ.compute_matrix(theta))
        ps = np.asarray(PhaseShift.compute_matrix(theta))
        np.testing.assert_allclose(rz, np.exp(-0.5j * theta) * ps, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_eigvals_conjugate_pair_s3_40():
    """RZ eigvals must be a conjugate pair."""
    for theta in [0.37, 0.73, 1.11, 2.5]:
        ev = np.asarray(RZ.compute_eigvals(theta))
        np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(np.abs(ev), np.ones(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_eigvals_unit_modulus_s3_41():
    """PhaseShift eigvals must have unit modulus."""
    for phi in [0.37, 0.73, 1.11, 2.5]:
        ev = np.asarray(PhaseShift.compute_eigvals(phi))
        np.testing.assert_allclose(np.abs(ev), np.ones(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_matrix_determinant_s3_42():
    """Rot matrix must have determinant 1."""
    for phi, theta, omega in [(0.37, 0.73, 1.11), (1.0, 2.0, 3.0), (-0.5, 0.5, -0.5)]:
        mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_matrix_determinant_s3_43():
    """U3 matrix must have determinant exp(i(phi+delta))."""
    for theta, phi, delta in [(0.37, 0.73, 1.11), (1.0, 2.0, 3.0)]:
        mat = np.asarray(U3.compute_matrix(theta, phi, delta))
        expected_det = np.exp(1j * (phi + delta))
        np.testing.assert_allclose(np.linalg.det(mat), expected_det, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_ry_rz_orthogonality_s3_44():
    """RX, RY, RZ matrices must be unitary."""
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,))]:
        mat = np.asarray(op.compute_matrix(*params))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_u1_u2_u3_unitary_s3_45():
    """PhaseShift, U1, U2, U3 matrices must be unitary."""
    for op, params in [(PhaseShift, (0.73,)), (U1, (0.73,)), (U2, (0.73, 1.11)), (U3, (0.37, 0.73, 1.11))]:
        mat = np.asarray(op.compute_matrix(*params))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_negative_angle_s3_46():
    """RZ with negative angle must produce conjugate phases."""
    theta = -0.73
    mat = np.asarray(RZ.compute_matrix(theta))
    expected = np.array([[np.exp(-0.5j * theta), 0.0 + 0j], [0.0 + 0j, np.exp(0.5j * theta)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_negative_angle_s3_47():
    """PhaseShift with negative angle must produce conjugate phase."""
    phi = -0.91
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    expected = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_negative_angle_s3_48():
    """RZ eigvals with negative angle must be conjugate pair."""
    theta = -1.37
    ev = np.asarray(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_negative_angle_s3_49():
    """PhaseShift eigvals with negative angle."""
    phi = -1.23
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0 + 0j, np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_zero_s3_50():
    """RZ(0) must be identity."""
    mat = np.asarray(RZ.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_zero_s3_51():
    """PhaseShift(0) must be identity."""
    mat = np.asarray(PhaseShift.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_pi_s3_52():
    """RZ(pi) must be -i Z."""
    mat = np.asarray(RZ.compute_matrix(np.pi))
    expected = np.array([[-1j, 0.0], [0.0, 1j]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_pi_s3_53():
    """PhaseShift(pi) must be Z."""
    mat = np.asarray(PhaseShift.compute_matrix(np.pi))
    expected = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_pi_s3_54():
    """RX(pi) must be -i X."""
    mat = np.asarray(RX.compute_matrix(np.pi))
    expected = np.array([[0.0, -1j], [-1j, 0.0]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_pi_s3_55():
    """RY(pi) must be -i Y."""
    mat = np.asarray(RY.compute_matrix(np.pi))
    expected = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_2pi_s3_56():
    """RZ(2pi) must be -I."""
    mat = np.asarray(RZ.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, -np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_2pi_s3_57():
    """PhaseShift(2pi) must be I."""
    mat = np.asarray(PhaseShift.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_2pi_s3_58():
    """RZ(2pi) eigvals must be [-1, -1]."""
    ev = np.asarray(RZ.compute_eigvals(2 * np.pi))
    np.testing.assert_allclose(ev, np.array([-1.0, -1.0]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_2pi_s3_59():
    """PhaseShift(2pi) eigvals must be [1, 1]."""
    ev = np.asarray(PhaseShift.compute_eigvals(2 * np.pi))
    np.testing.assert_allclose(ev, np.array([1.0, 1.0]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_4pi_s3_60():
    """RZ(4pi) must be I."""
    mat = np.asarray(RZ.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_4pi_s3_61():
    """PhaseShift(4pi) must be I."""
    mat = np.asarray(PhaseShift.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_4pi_s3_62():
    """RZ(4pi) eigvals must be [1, 1]."""
    ev = np.asarray(RZ.compute_eigvals(4 * np.pi))
    np.testing.assert_allclose(ev, np.array([1.0, 1.0]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_4pi_s3_63():
    """PhaseShift(4pi) eigvals must be [1, 1]."""
    ev = np.asarray(PhaseShift.compute_eigvals(4 * np.pi))
    np.testing.assert_allclose(ev, np.array([1.0, 1.0]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_3pi_s3_64():
    """RZ(3pi) must be i Z."""
    mat = np.asarray(RZ.compute_matrix(3 * np.pi))
    expected = np.array([[1j, 0.0], [0.0, -1j]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_3pi_s3_65():
    """RZ(3pi) eigvals must be [i, -i]."""
    ev = np.asarray(RZ.compute_eigvals(3 * np.pi))
    np.testing.assert_allclose(ev, np.array([1j, -1j]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_3pi_s3_66():
    """PhaseShift(3pi) eigvals must be [1, -1]."""
    ev = np.asarray(PhaseShift.compute_eigvals(3 * np.pi))
    np.testing.assert_allclose(ev, np.array([1.0, -1.0]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_pi_half_s3_67():
    """RZ(pi/2) must be diag(exp(-i pi/4), exp(i pi/4))."""
    mat = np.asarray(RZ.compute_matrix(np.pi / 2))
    expected = np.array([[np.exp(-1j * np.pi / 4), 0.0], [0.0, np.exp(1j * np.pi / 4)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_pi_half_s3_68():
    """PhaseShift(pi/2) must be diag(1, i)."""
    mat = np.asarray(PhaseShift.compute_matrix(np.pi / 2))
    expected = np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_pi_half_s3_69():
    """RZ(pi/2) eigvals must be [exp(-i pi/4), exp(i pi/4)]."""
    ev = np.asarray(RZ.compute_eigvals(np.pi / 2))
    expected = np.array([np.exp(-1j * np.pi / 4), np.exp(1j * np.pi / 4)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_pi_half_s3_70():
    """PhaseShift(pi/2) eigvals must be [1, i]."""
    ev = np.asarray(PhaseShift.compute_eigvals(np.pi / 2))
    np.testing.assert_allclose(ev, np.array([1.0, 1j]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_pi_quarter_s3_71():
    """RZ(pi/4) must be diag(exp(-i pi/8), exp(i pi/8))."""
    mat = np.asarray(RZ.compute_matrix(np.pi / 4))
    expected = np.array([[np.exp(-1j * np.pi / 8), 0.0], [0.0, np.exp(1j * np.pi / 8)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_pi_quarter_s3_72():
    """PhaseShift(pi/4) must be diag(1, exp(i pi/4))."""
    mat = np.asarray(PhaseShift.compute_matrix(np.pi / 4))
    expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * np.pi / 4)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_pi_quarter_s3_73():
    """RZ(pi/4) eigvals must be [exp(-i pi/8), exp(i pi/8)]."""
    ev = np.asarray(RZ.compute_eigvals(np.pi / 4))
    expected = np.array([np.exp(-1j * np.pi / 8), np.exp(1j * np.pi / 8)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_pi_quarter_s3_74():
    """PhaseShift(pi/4) eigvals must be [1, exp(i pi/4)]."""
    ev = np.asarray(PhaseShift.compute_eigvals(np.pi / 4))
    np.testing.assert_allclose(ev, np.array([1.0, np.exp(1j * np.pi / 4)]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_3pi_quarter_s3_75():
    """RZ(3pi/4) must be diag(exp(-3i pi/8), exp(3i pi/8))."""
    mat = np.asarray(RZ.compute_matrix(3 * np.pi / 4))
    expected = np.array([[np.exp(-3j * np.pi / 8), 0.0], [0.0, np.exp(3j * np.pi / 8)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_3pi_quarter_s3_76():
    """PhaseShift(3pi/4) must be diag(1, exp(3i pi/4))."""
    mat = np.asarray(PhaseShift.compute_matrix(3 * np.pi / 4))
    expected = np.array([[1.0, 0.0], [0.0, np.exp(3j * np.pi / 4)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_3pi_quarter_s3_77():
    """RZ(3pi/4) eigvals must be [exp(-3i pi/8), exp(3i pi/8)]."""
    ev = np.asarray(RZ.compute_eigvals(3 * np.pi / 4))
    expected = np.array([np.exp(-3j * np.pi / 8), np.exp(3j * np.pi / 8)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_3pi_quarter_s3_78():
    """PhaseShift(3pi/4) eigvals must be [1, exp(3i pi/4)]."""
    ev = np.asarray(PhaseShift.compute_eigvals(3 * np.pi / 4))
    np.testing.assert_allclose(ev, np.array([1.0, np.exp(3j * np.pi / 4)]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_5pi_quarter_s3_79():
    """RZ(5pi/4) must be diag(exp(-5i pi/8), exp(5i pi/8))."""
    mat = np.asarray(RZ.compute_matrix(5 * np.pi / 4))
    expected = np.array([[np.exp(-5j * np.pi / 8), 0.0], [0.0, np.exp(5j * np.pi / 8)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_5pi_quarter_s3_80():
    """PhaseShift(5pi/4) must be diag(1, exp(5i pi/4))."""
    mat = np.asarray(PhaseShift.compute_matrix(5 * np.pi / 4))
    expected = np.array([[1.0, 0.0], [0.0, np.exp(5j * np.pi / 4)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_5pi_quarter_s3_81():
    """RZ(5pi/4) eigvals must be [exp(-5i pi/8), exp(5i pi/8)]."""
    ev = np.asarray(RZ.compute_eigvals(5 * np.pi / 4))
    expected = np.array([np.exp(-5j * np.pi / 8), np.exp(5j * np.pi / 8)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_5pi_quarter_s3_82():
    """PhaseShift(5pi/4) eigvals must be [1, exp(5i pi/4)]."""
    ev = np.asarray(PhaseShift.compute_eigvals(5 * np.pi / 4))
    np.testing.assert_allclose(ev, np.array([1.0, np.exp(5j * np.pi / 4)]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_7pi_quarter_s3_83():
    """RZ(7pi/4) must be diag(exp(-7i pi/8), exp(7i pi/8))."""
    mat = np.asarray(RZ.compute_matrix(7 * np.pi / 4))
    expected = np.array([[np.exp(-7j * np.pi / 8), 0.0], [0.0, np.exp(7j * np.pi / 8)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_7pi_quarter_s3_84():
    """PhaseShift(7pi/4) must be diag(1, exp(7i pi/4))."""
    mat = np.asarray(PhaseShift.compute_matrix(7 * np.pi / 4))
    expected = np.array([[1.0, 0.0], [0.0, np.exp(7j * np.pi / 4)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_7pi_quarter_s3_85():
    """RZ(7pi/4) eigvals must be [exp(-7i pi/8), exp(7i pi/8)]."""
    ev = np.asarray(RZ.compute_eigvals(7 * np.pi / 4))
    expected = np.array([np.exp(-7j * np.pi / 8), np.exp(7j * np.pi / 8)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_7pi_quarter_s3_86():
    """PhaseShift(7pi/4) eigvals must be [1, exp(7i pi/4)]."""
    ev = np.asarray(PhaseShift.compute_eigvals(7 * np.pi / 4))
    np.testing.assert_allclose(ev, np.array([1.0, np.exp(7j * np.pi / 4)]), rtol=1e-09, atol=1e-12)

# === Segment 4 ===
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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.wires import Wires

def test_qsc_r2_rot_decomposition_matches_matrix_s4_1():
    """Rot matrix must equal RZ(omega) RY(theta) RZ(phi) product (PennyLane convention)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    rot = np.asarray(Rot.compute_matrix(phi, theta, omega))
    rz1 = np.asarray(RZ.compute_matrix(omega))
    ry = np.asarray(RY.compute_matrix(theta))
    rz2 = np.asarray(RZ.compute_matrix(phi))
    np.testing.assert_allclose(rot, rz1 @ ry @ rz2, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_decomposition_matches_matrix_s4_2():
    """U3 matrix must equal PhaseShift(phi+delta) Rot(delta, theta, -delta) (PennyLane convention)."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    u3 = np.asarray(U3.compute_matrix(theta, phi, delta))
    rot = np.asarray(Rot.compute_matrix(delta, theta, -delta))
    ps = np.asarray(PhaseShift.compute_matrix(phi + delta))
    np.testing.assert_allclose(u3, ps @ rot, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u2_decomposition_matches_matrix_s4_3():
    """U2 matrix must equal PhaseShift(phi+delta) Rot(delta, pi/2, -delta) (PennyLane convention)."""
    phi, delta = (0.73, 1.11)
    u2 = np.asarray(U2.compute_matrix(phi, delta))
    rot = np.asarray(Rot.compute_matrix(delta, np.pi / 2, -delta))
    ps = np.asarray(PhaseShift.compute_matrix(phi + delta))
    np.testing.assert_allclose(u2, ps @ rot, rtol=1e-09, atol=1e-12)

def test_qsc_r2_generator_hermitian_and_anticommute_s4_4():
    """Generators must be Hermitian and satisfy exp(i theta G) relation (PennyLane convention)."""
    for op, params in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,))]:
        gen = op(*params, wires=0).generator()
        gen_mat = qp.matrix(gen)
        np.testing.assert_allclose(gen_mat, gen_mat.conj().T, rtol=1e-09, atol=1e-12)
        theta = params[0]
        expected = expm(1j * theta * gen_mat)
        actual = np.asarray(op.compute_matrix(theta))
        np.testing.assert_allclose(actual, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_equals_rot_phaseshift_product_s4_5():
    """U3(theta, phi, delta) == PhaseShift(phi+delta) @ Rot(delta, theta, -delta)."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    u3 = np.asarray(U3.compute_matrix(theta, phi, delta))
    rot = np.asarray(Rot.compute_matrix(delta, theta, -delta))
    ps = np.asarray(PhaseShift.compute_matrix(phi + delta))
    np.testing.assert_allclose(u3, ps @ rot, rtol=1e-09, atol=1e-12)
