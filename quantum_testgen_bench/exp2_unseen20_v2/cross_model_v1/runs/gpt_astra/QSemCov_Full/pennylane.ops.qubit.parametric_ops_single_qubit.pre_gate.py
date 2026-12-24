# === Segment 0 ===
"""Compact, deterministic tests for parametric single-qubit operations."""
from collections import Counter
from itertools import combinations
from math import comb
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import issparse
import pennylane.ops.qubit.parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, U1, U2, U3, DecompositionUndefinedError, PhaseShift, Rot, _can_replace, qp, resource_rep, stack_last
PI = np.pi
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
GENERATORS = {RX: -X / 2, RY: -Y / 2, RZ: -Z / 2, PhaseShift: np.diag([0, 1]), U1: np.diag([0, 1])}
PARAMS = {RX: (-0.731,), RY: (1.119,), RZ: (-1.287,), PhaseShift: (0.817,), Rot: (0.371, -1.183, 2.219), U1: (-1.217,), U2: (4.511, -0.721), U3: (-1.313, 4.083, -0.913)}
GATES = tuple(PARAMS)
AXES = (RX, RY, RZ)
DECOMPOSABLE = (PhaseShift, Rot, U1, U2, U3)
CONTROLLED = {RX: qp.CRX, RY: qp.CRY, RZ: qp.CRZ, PhaseShift: qp.ControlledPhaseShift, Rot: qp.CRot}
PERIODS = {gate: 4 * PI if gate in AXES else 2 * PI for gate in GENERATORS}

def _close(actual, expected, atol=1e-12, rtol=1e-12):
    actual, expected = (np.asarray(actual), np.asarray(expected))
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)

def _state(n):
    rng = np.random.default_rng(42)
    vector = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return vector / np.linalg.norm(vector)

def _phase(phi):
    return np.diag([1.0, np.exp(1j * phi)])

def _reference(gate, *params):
    """Independent scalar oracle; never calls a PennyLane gate."""
    if gate in GENERATORS:
        return expm(1j * params[0] * GENERATORS[gate])
    if gate is Rot:
        phi, theta, omega = params
        return expm(-0.5j * omega * Z) @ expm(-0.5j * theta * Y) @ expm(-0.5j * phi * Z)
    if gate is U2:
        phi, delta = params
        return _phase(phi) @ expm(-0.25j * PI * Y) @ _phase(delta)
    if gate is U3:
        theta, phi, delta = params
        return _phase(phi) @ expm(-0.5j * theta * Y) @ _phase(delta)
    raise AssertionError(f'Missing oracle for {gate}')

def _batch_params(params):
    return tuple((np.array([0.0, p, -1.5 * p, PI, -2 * PI, 4 * PI + p]) for p in params))

def _batch_reference(gate, params):
    return np.stack([_reference(gate, *row) for row in zip(*np.broadcast_arrays(*params))])

def _check_op(op, gate, params, wires=('target',)):
    assert type(op) is gate
    assert tuple(op.wires) == tuple(wires)
    assert len(op.data) == len(params)
    for actual, expected in zip(op.data, params):
        _close(actual, expected)

def _circuit_matrix(operations, wires=('target',)):
    result = np.eye(2 ** len(wires), dtype=complex)
    for op in operations:
        if isinstance(op, qp.GlobalPhase):
            result = np.exp(-1j * np.asarray(op.data[0]))[..., None, None] * result
        else:
            result = np.asarray(qp.matrix(op, wire_order=wires)) @ result
    return result

def _capture(rule, params, wires=('target',), **kwargs):
    with qp.queuing.AnnotatedQueue() as queue:
        rule(*params, wires=qp.wires.Wires(wires), **kwargs)
    return qp.tape.QuantumScript.from_queue(queue).operations

def _check_resources(operations, declared):
    expected = Counter()
    for key, count in declared.items():
        expected[resource_rep(key) if isinstance(key, type) else key] += count
    actual = Counter((resource_rep(type(op), **op.resource_params) for op in operations))
    assert actual == expected
    assert sum(expected.values()) == len(operations)

def _adjoint_params(gate, params):
    if gate in GENERATORS:
        return (-params[0],)
    if gate is Rot:
        return (-params[2], -params[1], -params[0])
    if gate is U2:
        return ((PI - params[1]) % (2 * PI), (PI - params[0]) % (2 * PI))
    theta, phi, delta = params
    return (theta, (PI - delta) % (2 * PI), (PI - phi) % (2 * PI))

def _decomposition_spec(gate, params):
    if gate is PhaseShift:
        return [(RZ, params, ('target',)), (qp.GlobalPhase, (-params[0] / 2,), ())]
    if gate is U1:
        return [(PhaseShift, params, ('target',))]
    if gate is Rot:
        return [(g, (p,), ('target',)) for g, p in zip((RZ, RY, RZ), params)]
    if gate is U2:
        phi, delta = params
        theta = np.ones_like(delta) * (PI / 2)
    else:
        theta, phi, delta = params
    return [(Rot, (delta, theta, -delta), ('target',)), (PhaseShift, (delta,), ('target',)), (PhaseShift, (phi,), ('target',))]

def _controlled_reference(gate, params, ncontrols):
    result = np.eye(2 ** (ncontrols + 1), dtype=complex)
    result[-2:, -2:] = _reference(gate, *params)
    return result

@pytest.mark.parametrize('gate', GATES)
def test_metadata_and_scalar_matrix_s0_1(gate):
    params = PARAMS[gate]
    op = gate(*params, wires='target')
    _check_op(op, gate, params)
    assert op.num_wires == 1
    assert op.num_params == len(params)
    assert op.ndim_params == (0,) * len(params)
    assert op.batch_size is None
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,)] * len(params)
    assert op.resource_keys == set()
    assert op.resource_params == {}
    for actual, expected in zip(op.parameters, params):
        _close(actual, expected)
    expected = _reference(gate, *params)
    matrix = np.asarray(op.matrix())
    _close(gate.compute_matrix(*params), expected)
    _close(matrix, expected)
    _close(matrix.conj().T @ matrix, I2)
    _close(matrix @ matrix.conj().T, I2)
    determinant = 1.0
    if gate in (PhaseShift, U1):
        determinant = np.exp(1j * params[0])
    elif gate is U2:
        determinant = np.exp(1j * sum(params))
    elif gate is U3:
        determinant = np.exp(1j * sum(params[1:]))
    _close(np.linalg.det(matrix), determinant)
    output = matrix @ _state(1)
    _close(output, expected @ _state(1))
    _close(np.vdot(output, output), 1.0)

@pytest.mark.parametrize(('gate', 'basis'), [(RX, 'X'), (RY, 'Y'), (RZ, 'Z'), (PhaseShift, 'Z')])
def test_basis_s0_2(gate, basis):
    assert gate(*PARAMS[gate], wires='target').basis == basis
BROADCAST_CASES = [(gate, indices) for gate in GATES for size in range(1, len(PARAMS[gate]) + 1) for indices in combinations(range(len(PARAMS[gate])), size)]

@pytest.mark.parametrize(('gate', 'indices'), BROADCAST_CASES)
def test_all_parameter_broadcast_subsets_s0_3(gate, indices):
    batches = _batch_params(PARAMS[gate])
    params = tuple((batches[i] if i in indices else p for i, p in enumerate(PARAMS[gate])))
    op = gate(*params, wires='target')
    expected = _batch_reference(gate, params)
    matrix = np.asarray(op.matrix())
    assert op.batch_size == 6
    _close(matrix, expected)
    _close(gate.compute_matrix(*params), expected)
    _close(np.swapaxes(matrix.conj(), -1, -2) @ matrix, np.broadcast_to(I2, matrix.shape))
    states = matrix @ _state(1)
    _close(states, expected @ _state(1))
    _close(np.sum(np.abs(states) ** 2, axis=-1), np.ones(6))

@pytest.mark.parametrize('gate', GATES)
@pytest.mark.parametrize('target_index', [0, 1, 2])
def test_embedding_and_spectator_density_matrix_s0_4(gate, target_index):
    wires = ('left', 'middle', 'right')
    factors = [I2, I2, I2]
    factors[target_index] = _reference(gate, *PARAMS[gate])
    expected = np.kron(np.kron(factors[0], factors[1]), factors[2])
    matrix = gate(*PARAMS[gate], wires=wires[target_index]).matrix(wire_order=wires)
    _close(matrix, expected)
    state = _state(3)
    output = matrix @ state
    _close(output, expected @ state)
    _close(np.vdot(output, output), 1.0)
    axes = [target_index] + [i for i in range(3) if i != target_index]
    before = state.reshape(2, 2, 2).transpose(axes).reshape(2, 4)
    after = output.reshape(2, 2, 2).transpose(axes).reshape(2, 4)
    _close(after.T @ after.conj(), before.T @ before.conj())

@pytest.mark.parametrize('gate', AXES)
def test_special_angles_preserve_spinor_global_phase_s0_5(gate):
    pauli = {RX: X, RY: Y, RZ: Z}[gate]
    for theta, expected in [(0.0, I2), (PI, -1j * pauli), (2 * PI, -I2), (4 * PI, I2)]:
        _close(gate.compute_matrix(theta), expected)
    _close(gate.compute_matrix(0.37 + 2 * PI), -gate.compute_matrix(0.37))

@pytest.mark.parametrize('gate', tuple(GENERATORS))
def test_group_law_and_periodicity_s0_6(gate):
    a, b = (-0.617, 1.281)
    _close(gate.compute_matrix(a) @ gate.compute_matrix(b), _reference(gate, a + b))
    _close(gate.compute_matrix(a + PERIODS[gate]), _reference(gate, a))

def test_u_gate_and_phase_shift_relationships_s0_7():
    theta, phi, delta = (-0.719, 0.381, 1.213)
    _close(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))
    _close(U2.compute_matrix(phi, delta), U3.compute_matrix(PI / 2, phi, delta))
    _close(U3.compute_matrix(theta, phi, delta), np.exp(0.5j * (phi + delta)) * Rot.compute_matrix(delta, theta, phi))
    _close(PhaseShift.compute_matrix(phi), np.exp(0.5j * phi) * RZ.compute_matrix(phi))

@pytest.mark.parametrize('gate', AXES)
@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo', 'lil'])
def test_sparse_representations_s0_8(gate, fmt):
    theta = -1.137
    expected = _reference(gate, theta)
    for matrix in [gate.compute_sparse_matrix(theta, format=fmt), gate(theta, wires='target').sparse_matrix(format=fmt)]:
        assert issparse(matrix)
        assert matrix.format == fmt
        _close(matrix.toarray(), expected)
        _close(matrix @ _state(1), expected @ _state(1))
    default = gate.compute_sparse_matrix(theta)
    assert default.format == 'csr'
    _close(default.toarray(), expected)

@pytest.mark.parametrize('gate', AXES)
def test_invalid_sparse_format_s0_9(gate):
    with pytest.raises(ValueError):
        gate.compute_sparse_matrix(0.37, format='invalid-format')

@pytest.mark.parametrize('gate', [RZ, PhaseShift])
@pytest.mark.parametrize('batched', [False, True])
def test_diagonal_eigenvalues_s0_10(gate, batched):
    theta = np.array([-1.23, 0.0, 0.61, PI, 2 * PI]) if batched else -1.23
    if gate is RZ:
        expected = np.stack([np.exp(-0.5j * theta), np.exp(0.5j * theta)], axis=-1)
    else:
        expected = np.stack([np.ones_like(theta), np.exp(1j * theta)], axis=-1)
    op = gate(theta, wires='target')
    _close(gate.compute_eigvals(theta), expected)
    _close(op.eigvals(), expected)
    _close(np.diagonal(op.matrix(), axis1=-2, axis2=-1), expected)
    _close(np.abs(expected), np.ones_like(np.abs(expected)))
    _close(np.prod(expected, axis=-1), np.linalg.det(op.matrix()))

@pytest.mark.parametrize('gate', tuple(GENERATORS))
def test_generator_and_matrix_derivative_s0_11(gate):
    theta, step = (0.731, 1e-06)
    op = gate(theta, wires='target')
    generator = op.generator()
    assert tuple(generator.wires) == ('target',)
    matrix = qp.matrix(generator, wire_order=['target'])
    _close(matrix, GENERATORS[gate])
    _close(matrix, np.asarray(matrix).conj().T)
    _close(expm(1j * theta * matrix), op.matrix())
    derivative = (gate.compute_matrix(theta + step) - gate.compute_matrix(theta - step)) / (2 * step)
    _close(derivative, 1j * GENERATORS[gate] @ _reference(gate, theta), 2e-09, 2e-08)

@pytest.mark.parametrize('gate', GATES)
@pytest.mark.parametrize('batched', [False, True])
def test_adjoint_parameters_and_inverse_s0_12(gate, batched):
    params = _batch_params(PARAMS[gate]) if batched else PARAMS[gate]
    op = gate(*params, wires='target')
    adjoint = op.adjoint()
    _check_op(adjoint, gate, _adjoint_params(gate, params))
    expected = _batch_reference(gate, params) if batched else _reference(gate, *params)
    _close(adjoint.matrix(), np.swapaxes(expected.conj(), -1, -2))
    _close(adjoint.adjoint().matrix(), expected)
    _close(np.asarray(adjoint.matrix()) @ op.matrix(), np.broadcast_to(I2, expected.shape))

@pytest.mark.parametrize('gate', tuple(GENERATORS))
@pytest.mark.parametrize('power', [-2, -0.5, 0, 0.5, 2])
def test_power_parameter_scaling_s0_13(gate, power):
    theta = -0.817
    result = gate(theta, wires='target').pow(power)
    assert len(result) == 1
    _check_op(result[0], gate, (theta * power,))
    _close(result[0].matrix(), _reference(gate, theta * power))
    if isinstance(power, int):
        _close(result[0].matrix(), np.linalg.matrix_power(_reference(gate, theta), power))

@pytest.mark.parametrize('gate', tuple(GENERATORS))
def test_broadcasted_power_s0_14(gate):
    theta = np.array([-0.71, 0.0, 1.83])
    result = gate(theta, wires='target').pow(-0.25)
    assert len(result) == 1
    _check_op(result[0], gate, (-0.25 * theta,))
    assert result[0].batch_size == 3
    _close(result[0].matrix(), _batch_reference(gate, (-0.25 * theta,)))

@pytest.mark.parametrize('gate', AXES)
def test_undefined_standard_decomposition_s0_15(gate):
    op = gate(0.73, wires='target')
    assert op.has_decomposition is False
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.73, wires='target')
    with pytest.raises(DecompositionUndefinedError):
        op.decomposition()

@pytest.mark.parametrize('gate', DECOMPOSABLE)
@pytest.mark.parametrize('batched', [False, True])
def test_public_decomposition_structure_and_exact_matrix_s0_16(gate, batched):
    params = _batch_params(PARAMS[gate]) if batched else PARAMS[gate]
    op = gate(*params, wires='target')
    assert op.has_decomposition is True
    spec = _decomposition_spec(gate, params)
    expected = _batch_reference(gate, params) if batched else _reference(gate, *params)
    for operations in [op.decomposition(), gate.compute_decomposition(*params, wires=['target'])]:
        assert len(operations) == len(spec)
        for subop, (kind, data, wires) in zip(operations, spec):
            _check_op(subop, kind, data, wires)
        _close(_circuit_matrix(operations), expected)

@pytest.mark.parametrize('gate', [RX, RY, RZ, PhaseShift, Rot])
@pytest.mark.parametrize('batched', [False, True])
def test_euler_angles_and_global_phase_convention_s0_17(gate, batched):
    params = _batch_params(PARAMS[gate]) if batched else PARAMS[gate]
    angles = gate(*params, wires='target').single_qubit_rot_angles()
    if gate is RX:
        half_pi = np.ones_like(params[0]) * PI / 2
        expected_angles = (half_pi, params[0], -half_pi)
    elif gate is RY:
        expected_angles = (0.0, params[0], 0.0)
    elif gate in (RZ, PhaseShift):
        expected_angles = (params[0], 0.0, 0.0)
    else:
        expected_angles = params
    assert len(angles) == 3
    for actual, expected in zip(angles, expected_angles):
        _close(actual, expected)
    reconstructed = _batch_reference(Rot, angles) if batched else _reference(Rot, *angles)
    if gate is PhaseShift:
        reconstructed = np.exp(0.5j * np.asarray(params[0]))[..., None, None] * reconstructed
    expected = _batch_reference(gate, params) if batched else _reference(gate, *params)
    _close(reconstructed, expected)

@pytest.mark.parametrize('gate', tuple(CONTROLLED))
def test_controlled_operation_s0_18(gate):
    params = PARAMS[gate]
    controlled = gate(*params, wires='target')._controlled(qp.wires.Wires(['control']))
    _check_op(controlled, CONTROLLED[gate], params, ('control', 'target'))
    expected = _controlled_reference(gate, params, 1)
    _close(controlled.matrix(), expected)
    _close(controlled.matrix() @ _state(2), expected @ _state(2))

@pytest.mark.parametrize('gate', tuple(GENERATORS))
def test_one_parameter_simplification_branches_s0_19(gate):
    period = PERIODS[gate]
    for multiple in [-1, 0, 1, 2]:
        op = gate(multiple * period, wires='target').simplify()
        _check_op(op, qp.Identity, ())
        _close(op.matrix(), _reference(gate, multiple * period))
    for theta in [-0.413, np.array([0.0, -0.413, period + 0.731])]:
        op = gate(theta, wires='target').simplify()
        _check_op(op, gate, (theta % period,))
        expected = _batch_reference(gate, (theta,)) if np.ndim(theta) else _reference(gate, theta)
        _close(op.matrix(), expected)
    if gate in AXES:
        op = gate(2 * PI, wires='target').simplify()
        _check_op(op, gate, (2 * PI,))
        _close(op.matrix(), -I2)
SIMPLIFICATIONS = [(Rot, (0.0, 4 * PI, -4 * PI), qp.Identity, (), 1), (Rot, (PI / 2, -0.47, -PI / 2), RX, (4 * PI - 0.47,), 1), (Rot, (4 * PI, 0.73, 0.0), RY, (0.73,), 1), (Rot, (0.8, 0.0, -0.3), RZ, (0.5,), 1), (Rot, (PI, PI / 2, 0.0), qp.Hadamard, (), -1j), (Rot, (-0.21, 4 * PI + 0.91, -0.73), Rot, (4 * PI - 0.21, 0.91, 4 * PI - 0.73), 1), (U2, (0.0, 2 * PI), RY, (PI / 2,), 1), (U2, (3 * PI / 2, PI / 2), RX, (PI / 2,), 1), (U2, (PI / 2, 3 * PI / 2), RX, (3 * PI / 2,), -1), (U2, (-0.41, 2 * PI + 0.83), U2, (2 * PI - 0.41, 0.83), 1), (U3, (4 * PI, 2 * PI, -2 * PI), qp.Identity, (), 1), (U3, (0.0, 0.71, 0.0), PhaseShift, (0.71,), 1), (U3, (-0.71, 3 * PI / 2, PI / 2), RX, (4 * PI - 0.71,), 1), (U3, (4 * PI + 0.81, 0.0, 0.0), RY, (0.81,), 1), (U3, (-0.41, -0.72, 2 * PI + 0.63), U3, (4 * PI - 0.41, 2 * PI - 0.72, 0.63), 1), (U3, (0.0, 0.0, 0.63), U3, (0.0, 0.0, 0.63), 1), (U3, (0.0, 0.71, 0.63), U3, (0.0, 0.71, 0.63), 1), (U3, (0.0, 3 * PI / 2, PI / 2), U3, (0.0, 3 * PI / 2, PI / 2), 1)]

@pytest.mark.parametrize(('gate', 'params', 'kind', 'data', 'phase'), SIMPLIFICATIONS)
def test_multi_parameter_simplification_branches_s0_20(gate, params, kind, data, phase):
    simplified = gate(*params, wires='target').simplify()
    _check_op(simplified, kind, data)
    original = _reference(gate, *params)
    _close(original, phase * simplified.matrix())
    before, after = (original @ _state(1), simplified.matrix() @ _state(1))
    _close(np.outer(before, before.conj()), np.outer(after, after.conj()))

@pytest.mark.parametrize('gate', GATES)
def test_simplification_preserves_trainable_special_parameters_s0_21(gate):
    params = tuple((qp.numpy.array(0.0, requires_grad=True) for _ in PARAMS[gate]))
    simplified = gate(*params, wires='target').simplify()
    _check_op(simplified, gate, params)
    assert all((qp.math.requires_grad(p) for p in simplified.data))
    _close(simplified.matrix(), _reference(gate, *[0.0] * len(params)))

def test_can_replace_and_stack_last_s0_22():
    assert bool(_can_replace(0.0, 0.0))
    assert bool(_can_replace(np.zeros(2), 0.0))
    assert not bool(_can_replace(np.array([0.0, 0.2]), 0.0))
    assert bool(_can_replace(qp.numpy.array(0.0, requires_grad=False), 0.0))
    assert not bool(_can_replace(qp.numpy.array(0.0, requires_grad=True), 0.0))
    _close(stack_last([np.array([1, 2]), np.array([3, 4])]), np.array([[1, 3], [2, 4]]))

def test_can_replace_short_circuits_abstract_values_s0_23(monkeypatch):

    def unexpected(*args, **kwargs):
        pytest.fail('Abstract values must not be compared or inspected')
    monkeypatch.setattr(qp.math, 'is_abstract', lambda value: True)
    monkeypatch.setattr(qp.math, 'requires_grad', unexpected)
    monkeypatch.setattr(qp.math, 'allclose', unexpected)
    assert _can_replace(object(), 0.0) is False

@pytest.mark.parametrize('gate', GATES)
def test_autograd_matrix_jacobian_and_expectation_parameter_shift_s0_24(gate):
    values = np.asarray(PARAMS[gate])
    trainable = qp.numpy.array(values, requires_grad=True)
    real_jac = qp.jacobian(lambda p: qp.math.real(gate.compute_matrix(*p)))(trainable)
    imag_jac = qp.jacobian(lambda p: qp.math.imag(gate.compute_matrix(*p)))(trainable)
    step = 1e-06
    directions = np.eye(len(values))
    derivatives = [(_reference(gate, *values + step * d) - _reference(gate, *values - step * d)) / (2 * step) for d in directions]
    _close(real_jac + 1j * imag_jac, np.stack(derivatives, axis=-1), 3e-09, 3e-08)
    state = _state(1)
    observable = (2 * X - 3 * Y + 5 * Z) / np.sqrt(38)

    def expectation(params):
        output = qp.math.dot(gate.compute_matrix(*params), state)
        return qp.math.real(qp.math.sum(qp.math.conj(output) * qp.math.dot(observable, output)))
    output = _reference(gate, *values) @ state
    _close(expectation(values), np.real(np.vdot(output, observable @ output)))
    expected_gradient = np.array([2 * np.real(np.vdot(derivative @ state, observable @ output)) for derivative in derivatives])
    gradient = qp.grad(expectation)(trainable)
    shift_gradient = np.array([(expectation(values + PI / 2 * d) - expectation(values - PI / 2 * d)) / 2 for d in directions])
    _close(gradient, expected_gradient, 3e-09, 3e-08)
    _close(gradient, shift_gradient, 3e-12, 3e-12)
RULES = [('rx_to_rot', RX), ('rx_to_rz_ry', RX), ('rx_to_ry_cliff', RX), ('rx_to_rz_cliff', RX), ('rx_to_ppr', RX), ('ry_to_rot', RY), ('ry_to_rz_rx', RY), ('ry_to_rx_cliff', RY), ('ry_to_rz_cliff', RY), ('ry_to_ppr', RY), ('rz_to_ps', RZ), ('rz_to_rot', RZ), ('rz_to_ry_rx', RZ), ('rz_to_rx_cliff', RZ), ('rz_to_ry_cliff', RZ), ('rz_to_ppr', RZ), ('phaseshift_to_rz_gp', PhaseShift), ('rot_to_rz_ry_rz', Rot), ('u1_phaseshift', U1), ('u2_phaseshift_rot', U2), ('u3_phaseshift_rot', U3)]

@pytest.mark.parametrize(('name', 'gate'), RULES)
def test_registered_decompositions_and_resource_declarations_s0_25(name, gate):
    operations = _capture(getattr(single, f'_{name}'), PARAMS[gate])
    _close(_circuit_matrix(operations), _reference(gate, *PARAMS[gate]))
    _check_resources(operations, getattr(single, f'_{name}_resources')())
    assert all((set(op.wires).issubset({'target'}) for op in operations))

@pytest.mark.parametrize('gate', [Rot, U2, U3])
@pytest.mark.parametrize('batched', [False, True])
def test_registered_adjoint_decompositions_s0_26(gate, batched):
    params = _batch_params(PARAMS[gate]) if batched else PARAMS[gate]
    operations = _capture(getattr(single, f'_adjoint_{gate.__name__.lower()}'), params)
    assert len(operations) == 1
    _check_op(operations[0], gate, _adjoint_params(gate, params))
    expected = _batch_reference(gate, params) if batched else _reference(gate, *params)
    _close(_circuit_matrix(operations), np.swapaxes(expected.conj(), -1, -2))

@pytest.mark.parametrize('gate', [RX, RY, RZ, Rot])
@pytest.mark.parametrize('ncontrols', [1, 2])
@pytest.mark.parametrize('work_type', ['borrowed', 'zeroed'])
def test_controlled_decomposition_branches_and_resources_s0_27(gate, ncontrols, work_type):
    name = gate.__name__.lower()
    controls = tuple((f'control-{i}' for i in range(ncontrols)))
    wires = controls + ('target',)
    operations = _capture(getattr(single, f'_controlled_{name}_decomp'), PARAMS[gate], wires=wires, control_wires=qp.wires.Wires(controls), work_wires=qp.wires.Wires([]), work_wire_type=work_type)
    declared = getattr(single, f'_controlled_{name}_resource')(num_control_wires=ncontrols, num_work_wires=0, work_wire_type=work_type)
    if ncontrols == 1:
        expected_resources = {CONTROLLED[gate]: 1}
        assert len(operations) == 1
        _check_op(operations[0], CONTROLLED[gate], PARAMS[gate], wires)
    else:
        mcx = resource_rep(qp.MultiControlledX, num_control_wires=2, num_zero_control_values=0, num_work_wires=0, work_wire_type=work_type)
        expected_resources = {RX: {qp.Hadamard: 2, RZ: 2, mcx: 2}, RY: {RY: 2, mcx: 2}, RZ: {RZ: 2, mcx: 2}, Rot: {RZ: 3, RY: 2, mcx: 2}}[gate]
    assert declared == expected_resources
    _check_resources(operations, declared)
    matrix = _circuit_matrix(operations, wires)
    expected = _controlled_reference(gate, PARAMS[gate], ncontrols)
    _close(matrix, expected)
    output = matrix @ _state(ncontrols + 1)
    _close(output, expected @ _state(ncontrols + 1))
    _close(np.vdot(output, output), 1.0)

@pytest.mark.parametrize('n', [1, 2, 3])
def test_controlled_phase_pauli_expansion_and_resources_s0_28(n):
    theta = -0.917
    wires = tuple((f'q{i}' for i in range(n)))
    operations = _capture(single._cphase_to_ppr, (theta,), wires=wires)
    assert len(operations) == 2 ** n
    expected_resources = {resource_rep(qp.PauliRot, pauli_word='Z' * size): comb(n, size) for size in range(1, n + 1)}
    expected_resources[resource_rep(qp.GlobalPhase)] = 1
    declared = single._cphase_to_ppr_resource(num_control_wires=n - 1)
    assert declared == expected_resources
    _check_resources(operations, declared)
    index = 0
    for size in range(1, n + 1):
        for subset in combinations(wires, size):
            angle = -theta * (-1) ** size / 2 ** (n - 1)
            _check_op(operations[index], qp.PauliRot, (angle,), subset)
            assert operations[index].hyperparameters['pauli_word'] == 'Z' * size
            index += 1
    _check_op(operations[-1], qp.GlobalPhase, (-theta / 2 ** n,), ())
    expected = np.eye(2 ** n, dtype=complex)
    expected[-1, -1] = np.exp(1j * theta)
    matrix = _circuit_matrix(operations, wires)
    _close(matrix, expected)
    _close(matrix @ _state(n), expected @ _state(n))

@pytest.mark.parametrize('gate', GATES)
@pytest.mark.parametrize('wires', [[], [0, 1]])
def test_wrong_wire_count_is_rejected_s0_29(gate, wires):
    with pytest.raises(ValueError):
        gate(*PARAMS[gate], wires=wires)

@pytest.mark.parametrize('gate', GATES)
def test_missing_parameter_is_rejected_s0_30(gate):
    with pytest.raises(TypeError):
        gate(*PARAMS[gate][:-1], wires='target')

@pytest.mark.parametrize('gate', GATES)
def test_parameter_rank_greater_than_one_is_rejected_s0_31(gate):
    params = list(PARAMS[gate])
    params[0] = np.ones((2, 3))
    with pytest.raises(ValueError):
        op = gate(*params, wires='target')
        _ = op.batch_size

@pytest.mark.parametrize('gate', [Rot, U2, U3])
def test_inconsistent_parameter_batch_sizes_are_rejected_s0_32(gate):
    params = list(PARAMS[gate])
    params[0], params[1] = (np.array([0.1, 0.2]), np.array([0.3, 0.4, 0.5]))
    with pytest.raises(ValueError):
        op = gate(*params, wires='target')
        _ = op.batch_size

def test_phase_shift_labels_s0_33():
    op = PhaseShift(0.1234, wires='target')
    assert op.label() == 'Rϕ'
    assert op.label(decimals=2) == 'Rϕ\n(0.12)'
    assert op.label(base_label='phase') == 'phase'
    assert op.label(decimals=3, base_label='phase') == 'phase\n(0.123)'
    cache = {'matrices': []}
    assert op.label(cache=cache) == 'Rϕ'
    assert cache == {'matrices': []}

# === Segment 1 ===
import numpy as np
import pytest
from scipy.linalg import expm
import pennylane as qml
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, U3
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0])
_P1 = np.diag([0.0, 1.0])
_GATE_CASES = [(PhaseShift, (0.731,)), (Rot, (0.371, -1.183, 2.219)), (U3, (-1.313, 0.817, -0.913))]

@pytest.mark.parametrize('gate,angles,broadcast_arg', [(gate, angles, broadcast_arg) for gate, angles in _GATE_CASES for broadcast_arg in [None, *range(len(angles)), 'all']])
def test_tensorflow_matrix_branch_with_numpy_dispatch_adapter_s1_1(monkeypatch, gate, angles, broadcast_arg):
    """Exercise deprecated TF construction even without an installed TF runtime.

    Only backend selection and conversion are adapted; matrix construction,
    trigonometry, exponentiation, and stacking remain under test.
    """
    conversions = []
    casts = []

    def asarray(value, like=None):
        assert like == 'tensorflow'
        conversions.append(np.asarray(value))
        return conversions[-1]

    def cast_like(value, reference):
        casts.append(reference)
        return np.asarray(value, dtype=np.asarray(reference).dtype)
    monkeypatch.setattr(qml.math, 'get_interface', lambda *args: 'tensorflow')
    monkeypatch.setattr(qml.math, 'asarray', asarray)
    monkeypatch.setattr(qml.math, 'cast_like', cast_like)
    offsets = np.array([-0.49, 0.0, 0.62])
    parameters = [np.float64(angle) + offsets if broadcast_arg == 'all' or broadcast_arg == index else np.float64(angle) for index, angle in enumerate(angles)]
    actual = gate.compute_matrix(*parameters)
    assert len(conversions) == (0 if gate is PhaseShift else 4)
    assert len(casts) == (1 if gate is PhaseShift else 4)
    assert all((reference == 1j for reference in casts))
    broadcasted = np.broadcast_arrays(*parameters)
    batch_shape = broadcasted[0].shape
    rows = np.stack(broadcasted, axis=-1).reshape(-1, len(angles))
    expected_matrices = []
    for row in rows:
        if gate is PhaseShift:
            expected = np.diag([1.0, np.exp(1j * row[0])])
        elif gate is Rot:
            phi, theta, omega = row
            expected = expm(-0.5j * omega * _Z) @ expm(-0.5j * theta * _Y) @ expm(-0.5j * phi * _Z)
        else:
            theta, phi, delta = row
            expected = np.diag([1.0, np.exp(1j * phi)]) @ expm(-0.5j * theta * _Y) @ np.diag([1.0, np.exp(1j * delta)])
        expected_matrices.append(expected)
    expected = np.stack(expected_matrices).reshape(batch_shape + (2, 2))
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
    identity = np.broadcast_to(np.eye(2), expected.shape)
    np.testing.assert_allclose(actual.conj().swapaxes(-1, -2) @ actual, identity, rtol=2e-13, atol=2e-13)
    coefficients = np.array([[1.0 + 0.7j, -0.3 + 0.2j], [0.4 - 0.9j, -0.6 - 0.1j]])
    coefficients /= np.linalg.norm(coefficients)
    evolved = coefficients @ actual.swapaxes(-1, -2)
    np.testing.assert_allclose(np.sum(np.abs(evolved) ** 2, axis=(-2, -1)), np.ones(batch_shape), rtol=2e-13, atol=2e-13)
    reduced = evolved @ evolved.conj().swapaxes(-1, -2)
    original_reduced = coefficients @ coefficients.conj().T
    np.testing.assert_allclose(reduced, np.broadcast_to(original_reduced, reduced.shape), rtol=2e-13, atol=2e-13)

@pytest.mark.parametrize('gate,angles,tensor_index', [(gate, angles, index) for gate, angles in _GATE_CASES for index in range(len(angles))])
@pytest.mark.parametrize('broadcast', [False, True])
def test_native_tensorflow_mixed_matrix_values_and_gradients_s1_2(gate, angles, tensor_index, broadcast):
    """Check actual TF dispatch, mixed inputs, broadcasting, and autodiff."""
    tf = pytest.importorskip('tensorflow')
    parameters = [np.float64(angle) for angle in angles]
    if broadcast:
        parameters[tensor_index] += np.array([-0.49, 0.0, 0.62])
    variable = tf.Variable(parameters[tensor_index], dtype=tf.float64)
    mixed_parameters = list(parameters)
    mixed_parameters[tensor_index] = variable
    weights = np.array([[0.23 + 0.17j, -0.41 + 0.29j], [0.37 - 0.53j, -0.19 + 0.43j]])
    with tf.GradientTape() as tape:
        matrix = gate.compute_matrix(*mixed_parameters)
        loss = tf.math.real(tf.reduce_sum(tf.math.conj(tf.constant(weights, dtype=tf.complex128)) * tf.cast(matrix, tf.complex128)))
    gradient = tape.gradient(loss, variable)
    assert qml.math.get_interface(matrix) == 'tensorflow'
    assert matrix.dtype.is_complex
    broadcasted = np.broadcast_arrays(*parameters)
    batch_shape = broadcasted[0].shape
    rows = np.stack(broadcasted, axis=-1).reshape(-1, len(angles))
    expected_matrices = []
    expected_gradients = []
    for row in rows:
        if gate is PhaseShift:
            expected = np.diag([1.0, np.exp(1j * row[0])])
            derivatives = [1j * _P1 @ expected]
        elif gate is Rot:
            phi, theta, omega = row
            right = expm(-0.5j * phi * _Z)
            middle = expm(-0.5j * theta * _Y)
            left = expm(-0.5j * omega * _Z)
            expected = left @ middle @ right
            derivatives = [expected @ (-0.5j * _Z), left @ (-0.5j * _Y) @ middle @ right, -0.5j * _Z @ expected]
        else:
            theta, phi, delta = row
            right = np.diag([1.0, np.exp(1j * delta)])
            middle = expm(-0.5j * theta * _Y)
            left = np.diag([1.0, np.exp(1j * phi)])
            expected = left @ middle @ right
            derivatives = [left @ (-0.5j * _Y) @ middle @ right, 1j * _P1 @ expected, expected @ (1j * _P1)]
        expected_matrices.append(expected)
        expected_gradients.append(np.real(np.sum(weights.conj() * derivatives[tensor_index])))
    expected = np.stack(expected_matrices).reshape(batch_shape + (2, 2))
    expected_gradient = np.asarray(expected_gradients).reshape(batch_shape)
    assert tuple(matrix.shape) == expected.shape
    np.testing.assert_allclose(matrix.numpy(), expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(loss.numpy(), np.real(np.sum(weights.conj() * expected)), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(gradient.numpy(), expected_gradient, rtol=2e-12, atol=2e-12)

# === Segment 2 ===
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.linalg import expm
import pennylane.ops.qubit.parametric_ops_single_qubit as single
ROTATIONS = [pytest.param(single.RX, np.array([[0, 1], [1, 0]], dtype=complex), id='RX'), pytest.param(single.RY, np.array([[0, -1j], [1j, 0]], dtype=complex), id='RY'), pytest.param(single.RZ, np.diag([1, -1]).astype(complex), id='RZ')]
ANGLES = [pytest.param(-0.731, id='scalar'), pytest.param([1.119], id='singleton-batch'), pytest.param([0.0, -0.731, 1.119, 2 * np.pi], id='batch')]

@pytest.mark.parametrize('gate,pauli', ROTATIONS)
@pytest.mark.parametrize('angles', ANGLES)
def test_tensorflow_rotation_branch_algebra_without_optional_backend_s2_1(monkeypatch, gate, pauli, angles):
    """Force only the interface decision, retaining real PennyLane math operations."""
    theta = np.asarray(angles, dtype=np.float64)
    original_math = single.qp.math
    branch_math = SimpleNamespace(**{name: getattr(original_math, name) for name in ('cos', 'sin', 'exp', 'zeros_like', 'conj', 'stack')}, get_interface=Mock(return_value='tensorflow'), cast_like=Mock(wraps=original_math.cast_like))
    monkeypatch.setattr(single, 'qp', SimpleNamespace(math=branch_math))
    actual = np.asarray(gate.compute_matrix(theta))
    expected = np.stack([expm(-0.5j * angle * pauli) for angle in theta.reshape(-1)]).reshape(theta.shape + (2, 2))
    branch_math.get_interface.assert_called_once()
    assert branch_math.get_interface.call_args.args[0] is theta
    assert actual.shape == theta.shape + (2, 2)
    assert actual.dtype.kind == 'c'
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    expected_cast_inputs = [theta] if gate is single.RZ else [np.cos(theta / 2), np.sin(theta / 2)]
    assert branch_math.cast_like.call_count == len(expected_cast_inputs)
    for call, expected_input in zip(branch_math.cast_like.call_args_list, expected_cast_inputs):
        assert len(call.args) == 2
        assert call.args[1] == 1j
        np.testing.assert_allclose(call.args[0], expected_input, rtol=0, atol=0)
    dagger = np.swapaxes(actual.conj(), -1, -2)
    np.testing.assert_allclose(dagger @ actual, np.broadcast_to(np.eye(2), actual.shape), rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(np.linalg.det(actual), np.ones(theta.shape), rtol=2e-14, atol=2e-14)
    state = np.array([1 + 2j, -2 + 0.5j, 0.75 - 1.5j, 3 - 0.25j])
    state /= np.linalg.norm(state)
    for matrix, reference in zip(actual.reshape(-1, 2, 2), expected.reshape(-1, 2, 2)):
        evolved = np.kron(matrix, np.eye(2)) @ state
        np.testing.assert_allclose(evolved, np.kron(reference, np.eye(2)) @ state, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(np.vdot(evolved, evolved), 1.0, rtol=2e-14, atol=2e-14)

@pytest.mark.parametrize('gate,pauli', ROTATIONS)
@pytest.mark.parametrize('angles', ANGLES)
@pytest.mark.parametrize('dtype_name', ['float32', 'float64'])
def test_tensorflow_rotation_matrix_and_backpropagation_s2_2(gate, pauli, angles, dtype_name):
    """Verify actual TensorFlow casting, broadcasting, and differentiability."""
    tf = pytest.importorskip('tensorflow')
    values = np.asarray(angles, dtype=np.dtype(dtype_name))
    theta = tf.Variable(values, dtype=getattr(tf, dtype_name))
    weights = np.array([[0.37 - 0.19j, -0.61 + 0.47j], [0.83 + 0.73j, 1.29 - 1.13j]], dtype=complex)
    with tf.GradientTape() as tape:
        matrix = gate.compute_matrix(theta)
        tensor_weights = tf.constant(weights, dtype=matrix.dtype)
        loss = tf.reduce_sum(tf.math.real(tf.math.conj(tensor_weights) * matrix))
    gradient = tape.gradient(loss, theta)
    expected = np.stack([expm(-0.5j * float(angle) * pauli) for angle in values.reshape(-1)]).reshape(values.shape + (2, 2))
    expected_derivative = -0.5j * (pauli @ expected)
    expected_gradient = np.real(np.sum(weights.conj() * expected_derivative, axis=(-2, -1)))
    expected_loss = np.real(np.sum(weights.conj() * expected))
    tolerance = 5e-07 if dtype_name == 'float32' else 2e-13
    assert matrix.dtype.is_complex
    assert tuple(matrix.shape) == values.shape + (2, 2)
    assert gradient.dtype == theta.dtype
    assert tuple(gradient.shape) == values.shape
    np.testing.assert_allclose(matrix.numpy(), expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(loss.numpy(), expected_loss, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(gradient.numpy(), expected_gradient, rtol=tolerance, atol=tolerance)
    actual = matrix.numpy()
    np.testing.assert_allclose(np.swapaxes(actual.conj(), -1, -2) @ actual, np.broadcast_to(np.eye(2), actual.shape), rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(np.linalg.det(actual), np.ones(values.shape), rtol=tolerance, atol=tolerance)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane.ops.qubit.parametric_ops_single_qubit as single
ANGLE_CASES = (-0.731, [-2.173, 0.0, 0.619, 2 * np.pi + 0.413])

@pytest.mark.parametrize('values', ANGLE_CASES, ids=['scalar', 'broadcast'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rz_eigvals_legacy_tensorflow_branch_s3_1(monkeypatch, values, dtype):
    """Exercise the legacy branch with NumPy arithmetic, without requiring TensorFlow."""
    theta = np.array(values, dtype=dtype)
    original_get_interface = single.qp.math.get_interface
    monkeypatch.setattr(single.qp.math, 'get_interface', lambda *args: 'tensorflow' if len(args) == 1 and args[0] is theta else original_get_interface(*args))
    actual = np.asarray(single.RZ.compute_eigvals(theta))
    half_angles = theta.astype(np.float64) / 2
    expected = np.stack([np.cos(half_angles) - 1j * np.sin(half_angles), np.cos(half_angles) + 1j * np.sin(half_angles)], axis=-1)
    assert actual.shape == theta.shape + (2,)
    assert actual.dtype == np.dtype(np.complex128)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.abs(actual), np.ones(actual.shape), rtol=0, atol=1e-13)
    np.testing.assert_allclose(actual[..., 0] * actual[..., 1], np.ones(theta.shape), rtol=0, atol=1e-13)

@pytest.mark.parametrize('values', ANGLE_CASES, ids=['scalar', 'broadcast'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_phase_shift_eigvals_legacy_tensorflow_branch_s3_2(monkeypatch, values, dtype):
    """Force only the interface guard; leave casting, exponentiation and stacking real."""
    phi = np.array(values, dtype=dtype)
    original_get_interface = single.qp.math.get_interface
    monkeypatch.setattr(single.qp.math, 'get_interface', lambda *args: 'tensorflow' if len(args) == 1 and args[0] is phi else original_get_interface(*args))
    actual = np.asarray(single.PhaseShift.compute_eigvals(phi))
    angles = phi.astype(np.float64)
    expected_phase = np.cos(angles) + 1j * np.sin(angles)
    expected = np.stack([np.ones(phi.shape), expected_phase], axis=-1)
    assert actual.shape == phi.shape + (2,)
    assert actual.dtype == np.dtype(np.complex128)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(actual[..., 0], np.ones(phi.shape))
    np.testing.assert_allclose(np.abs(actual), np.ones(actual.shape), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.prod(actual, axis=-1), expected_phase, rtol=1e-13, atol=1e-13)

@pytest.mark.parametrize('values', ANGLE_CASES, ids=['scalar', 'broadcast'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_u1_matrix_legacy_tensorflow_branch_s3_3(monkeypatch, values, dtype):
    """Cover complex promotion and both scalar and broadcast matrix construction."""
    phi = np.array(values, dtype=dtype)
    original_get_interface = single.qp.math.get_interface
    monkeypatch.setattr(single.qp.math, 'get_interface', lambda *args: 'tensorflow' if len(args) == 1 and args[0] is phi else original_get_interface(*args))
    actual = np.asarray(single.U1.compute_matrix(phi))
    angles = phi.astype(np.float64)
    expected = np.zeros(phi.shape + (2, 2), dtype=np.complex128)
    expected[..., 0, 0] = 1
    expected[..., 1, 1] = np.cos(angles) + 1j * np.sin(angles)
    assert actual.shape == phi.shape + (2, 2)
    assert actual.dtype == np.dtype(np.complex128)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(actual[..., 0, 1], np.zeros(phi.shape))
    np.testing.assert_array_equal(actual[..., 1, 0], np.zeros(phi.shape))
    identity = np.broadcast_to(np.eye(2), actual.shape)
    np.testing.assert_allclose(actual.conj().swapaxes(-1, -2) @ actual, identity, rtol=0, atol=1e-13)
    state = np.array([1 + 2j, -2 + 0.5j], dtype=np.complex128)
    state /= np.linalg.norm(state)
    evolved = actual @ state
    expected_evolved = np.stack([np.full(phi.shape, state[0]), (np.cos(angles) + 1j * np.sin(angles)) * state[1]], axis=-1)
    np.testing.assert_allclose(evolved, expected_evolved, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.abs(evolved) ** 2, np.broadcast_to(np.abs(state) ** 2, evolved.shape), rtol=0, atol=1e-13)

@pytest.mark.parametrize('gate', [single.RZ, single.PhaseShift, single.U1])
@pytest.mark.parametrize('values', ANGLE_CASES, ids=['scalar', 'broadcast'])
def test_native_tensorflow_outputs_and_gradients_s3_4(gate, values):
    """Validate actual TensorFlow dispatch and differentiability when installed."""
    tf = pytest.importorskip('tensorflow')
    angles = np.array(values, dtype=np.float64)
    parameter = tf.Variable(angles, dtype=tf.float64)
    imaginary_weights = np.array([0.37, -1.13], dtype=np.float64)
    with tf.GradientTape() as tape:
        if gate is single.U1:
            output = gate.compute_matrix(parameter)
            eigenvalues = tf.linalg.diag_part(output)
        else:
            output = gate.compute_eigvals(parameter)
            eigenvalues = output
        loss = tf.reduce_sum(tf.math.real(eigenvalues) + tf.constant(imaginary_weights, dtype=tf.float64) * tf.math.imag(eigenvalues))
    gradient = tape.gradient(loss, parameter)
    frequencies = np.array([-0.5, 0.5]) if gate is single.RZ else np.array([0.0, 1.0])
    phases = angles[..., np.newaxis] * frequencies
    expected_eigenvalues = np.cos(phases) + 1j * np.sin(phases)
    expected_output = expected_eigenvalues[..., :, np.newaxis] * np.eye(2) if gate is single.U1 else expected_eigenvalues
    expected_gradient = np.sum(-frequencies * np.sin(phases) + imaginary_weights * frequencies * np.cos(phases), axis=-1)
    assert tf.is_tensor(output)
    assert output.dtype == tf.complex128
    assert tuple(output.shape) == expected_output.shape
    np.testing.assert_allclose(output.numpy(), expected_output, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gradient.numpy(), expected_gradient, rtol=1e-12, atol=1e-12)

# === Segment 4 ===
from collections import Counter
from itertools import combinations
from math import comb
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import issparse
from pennylane import numpy as pnp
import pennylane.ops.qubit.parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, U1, U2, U3, DecompositionUndefinedError, PhaseShift, Rot, _can_replace, qp, resource_rep, stack_last
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0]).astype(complex)
_P1 = np.diag([0.0, 1.0]).astype(complex)
_PAULIS = (_I, _X, _Y, _Z)
_GENERATORS = ((RX, -0.5 * _X), (RY, -0.5 * _Y), (RZ, -0.5 * _Z), (PhaseShift, _P1), (U1, _P1))
_GENERATOR_MAP = dict(_GENERATORS)
_GATE_CASES = ((RX, (0.73,), expm(-0.365j * _X)), (RY, (0.73,), expm(-0.365j * _Y)), (RZ, (0.73,), expm(-0.365j * _Z)), (PhaseShift, (0.73,), np.diag([1, np.exp(0.73j)])), (U1, (0.73,), np.diag([1, np.exp(0.73j)])), (Rot, (0.37, 0.91, -1.13), expm(0.565j * _Z) @ expm(-0.455j * _Y) @ expm(-0.185j * _Z)), (U2, (0.37, -1.13), np.diag([1, np.exp(0.37j)]) @ expm(-0.25j * np.pi * _Y) @ np.diag([1, np.exp(-1.13j)])), (U3, (0.91, 0.37, -1.13), np.diag([1, np.exp(0.37j)]) @ expm(-0.455j * _Y) @ np.diag([1, np.exp(-1.13j)])))
_GATE_REFERENCE = {gate: (params, reference) for gate, params, reference in _GATE_CASES}

@pytest.mark.parametrize('gate,params,reference', _GATE_CASES)
def test_qsc_r1_canonical_matrices_adjoint_and_complex_state_action_s4_1(gate, params, reference):
    op = gate(*params, wires='target', id='phase-sensitive')
    actual = np.asarray(op.matrix())
    np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(gate.compute_matrix(*params), reference, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, _I, atol=1e-12)
    assert list(op.wires) == ['target']
    assert op.id == 'phase-sensitive'
    assert op.resource_params == {}
    assert op.resource_keys == set()
    assert op.parameter_frequencies == [(1,)] * len(params)
    assert np.linalg.norm(reference - reference.conj().T) > 0.1
    assert np.linalg.norm(reference @ reference - _I) > 0.1
    if gate in (Rot, U2, U3):
        assert np.linalg.norm(reference - reference.T) > 0.1
        assert np.linalg.norm(reference - reference.conj()) > 0.1
    adjoint = op.adjoint()
    assert type(adjoint) is gate
    assert adjoint.wires == op.wires
    np.testing.assert_allclose(adjoint.matrix(), reference.conj().T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(adjoint.matrix() @ actual, _I, atol=1e-12)
    np.testing.assert_allclose(adjoint.adjoint().matrix(), reference, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    evolved = actual @ psi
    expected_state = reference @ psi
    np.testing.assert_allclose(np.outer(evolved, evolved.conj()), np.outer(expected_state, expected_state.conj()), atol=1e-12)
    np.testing.assert_allclose(np.vdot(evolved, _Y @ evolved), np.vdot(expected_state, _Y @ expected_state), atol=1e-12)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    evolved_rho = actual @ rho @ actual.conj().T
    np.testing.assert_allclose(evolved_rho, reference @ rho @ reference.conj().T, atol=1e-12)
    np.testing.assert_allclose(adjoint.matrix() @ evolved_rho @ adjoint.matrix().conj().T, rho, atol=1e-12)

@pytest.mark.parametrize('gate,generator', _GENERATORS)
def test_qsc_r1_generators_have_correct_sign_scale_and_derivative_s4_2(gate, generator):
    theta = 0.73
    op = gate(theta, wires='target')
    actual_generator = op.generator()
    assert list(actual_generator.wires) == ['target']
    np.testing.assert_allclose(qp.matrix(actual_generator, wire_order=['target']), generator, atol=1e-12)
    np.testing.assert_allclose(generator.conj().T, generator, atol=1e-12)
    reference = expm(1j * theta * generator)
    np.testing.assert_allclose(op.matrix(), reference, atol=1e-12)
    h = 1e-06
    finite_difference = (gate.compute_matrix(theta + h) - gate.compute_matrix(theta - h)) / (2 * h)
    np.testing.assert_allclose(finite_difference, 1j * generator @ reference, rtol=1e-07, atol=1e-09)

@pytest.mark.parametrize('gate,generator', _GENERATORS)
def test_qsc_r1_single_parameter_broadcasting_preserves_complex_entries_s4_3(gate, generator):
    angles = np.array([-0.83, 0.37, 1.19])
    reference = np.stack([expm(1j * angle * generator) for angle in angles])
    op = gate(angles, wires='target')
    assert op.batch_size == 3
    np.testing.assert_allclose(op.matrix(), reference, atol=1e-12)
    np.testing.assert_allclose(gate.compute_matrix(angles), reference, atol=1e-12)
    np.testing.assert_allclose(op.adjoint().matrix(), reference.conj().swapaxes(-1, -2), atol=1e-12)
    np.testing.assert_allclose(op.adjoint().matrix() @ op.matrix(), np.broadcast_to(_I, (3, 2, 2)), atol=1e-12)

@pytest.mark.parametrize('gate', (Rot, U2, U3))
def test_qsc_r1_all_scalar_vector_broadcast_combinations_s4_4(gate):
    base_params, _ = _GATE_REFERENCE[gate]
    for mask in range(1 << len(base_params)):
        params = [np.array([value, value + 0.23 * (index + 1), value - 0.41 * (index + 1)]) if mask & 1 << index else value for index, value in enumerate(base_params)]
        broadcast_params = np.broadcast_arrays(*params)
        samples = zip(*(value.reshape(-1) for value in broadcast_params))
        references = []
        for values in samples:
            if gate is Rot:
                phi, theta, omega = values
                reference = expm(-0.5j * omega * _Z) @ expm(-0.5j * theta * _Y) @ expm(-0.5j * phi * _Z)
            elif gate is U2:
                phi, delta = values
                reference = np.diag([1, np.exp(1j * phi)]) @ expm(-0.25j * np.pi * _Y) @ np.diag([1, np.exp(1j * delta)])
            else:
                theta, phi, delta = values
                reference = np.diag([1, np.exp(1j * phi)]) @ expm(-0.5j * theta * _Y) @ np.diag([1, np.exp(1j * delta)])
            references.append(reference)
        expected = np.stack(references) if mask else references[0]
        op = gate(*params, wires='target')
        assert op.batch_size == (3 if mask else None)
        np.testing.assert_allclose(op.matrix(), expected, atol=1e-12)
        np.testing.assert_allclose(gate.compute_matrix(*params), expected, atol=1e-12)
        np.testing.assert_allclose(op.adjoint().matrix(), expected.conj().swapaxes(-1, -2), atol=1e-12)
        decomposed = _I.copy()
        for part in op.decomposition():
            decomposed = qp.matrix(part, wire_order=['target']) @ decomposed
        overlap = np.abs(np.trace(expected.conj().swapaxes(-1, -2) @ decomposed, axis1=-2, axis2=-1)) / 2
        np.testing.assert_allclose(overlap, np.ones_like(overlap), atol=1e-12)
        for pauli in (_X, _Y, _Z):
            np.testing.assert_allclose(decomposed.conj().swapaxes(-1, -2) @ pauli @ decomposed, expected.conj().swapaxes(-1, -2) @ pauli @ expected, atol=1e-12)

@pytest.mark.parametrize('gate', (RZ, PhaseShift))
@pytest.mark.parametrize('angles', (0.73, np.float64(-0.83), np.array([-0.83, 0.37, 1.19])))
def test_qsc_r1_diagonal_eigenvalues_are_ordered_phase_sensitive_s4_5(gate, angles):
    angles = np.asarray(angles)
    if gate is RZ:
        expected = np.stack([np.exp(-0.5j * angles), np.exp(0.5j * angles)], axis=-1)
    else:
        expected = np.stack([np.ones_like(angles, dtype=complex), np.exp(1j * angles)], axis=-1)
    op = gate(angles, wires='target')
    np.testing.assert_allclose(gate.compute_eigvals(angles), expected, atol=1e-12)
    np.testing.assert_allclose(op.eigvals(), expected, atol=1e-12)
    np.testing.assert_allclose(np.diagonal(op.matrix(), axis1=-2, axis2=-1), expected, atol=1e-12)
    assert np.max(np.abs(expected.imag)) > 0.1

@pytest.mark.parametrize('gate,generator', _GENERATORS[:3])
@pytest.mark.parametrize('sparse_format', ('csr', 'csc', 'coo', 'lil', 'dok', 'dia', 'bsr'))
def test_qsc_r1_every_supported_sparse_format_has_exact_gate_semantics_s4_6(gate, generator, sparse_format):
    theta = -0.83
    expected = expm(1j * theta * generator)
    for actual in (gate.compute_sparse_matrix(theta, format=sparse_format), gate(theta, wires='target').sparse_matrix(format=sparse_format)):
        assert issparse(actual)
        assert actual.format == sparse_format
        np.testing.assert_allclose(actual.toarray(), expected, atol=1e-12)
        np.testing.assert_allclose(actual @ np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]), expected @ np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]), atol=1e-12)

@pytest.mark.parametrize('gate', (RX, RY, RZ))
def test_qsc_r1_sparse_invalid_format_and_undefined_decomposition_s4_7(gate):
    with pytest.raises(ValueError, match='(?i)format|unknown'):
        gate.compute_sparse_matrix(0.73, format='not-a-sparse-format')
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.73, wires='target')
    op = gate(0.73, wires='target')
    assert op.has_decomposition is False
    with pytest.raises(DecompositionUndefinedError):
        op.decomposition()

@pytest.mark.parametrize('gate,generator', _GENERATORS)
@pytest.mark.parametrize('power', (0, -1, 0.5, -1.7, 2))
def test_qsc_r1_fractional_negative_and_zero_powers_s4_8(gate, generator, power):
    for theta in (0.73, np.array([-0.83, 0.37, 1.19])):
        op = gate(theta, wires='target')
        result = op.pow(power)
        assert len(result) == 1
        assert type(result[0]) is gate
        assert result[0].wires == op.wires
        np.testing.assert_allclose(result[0].data[0], theta * power, atol=1e-12)
        expected = np.stack([expm(1j * value * power * generator) for value in np.atleast_1d(theta)])
        if np.ndim(theta) == 0:
            expected = expected[0]
        np.testing.assert_allclose(result[0].matrix(), expected, atol=1e-12)

@pytest.mark.parametrize('gate,params,reference', [case for case in _GATE_CASES if case[0] in (PhaseShift, U1, Rot, U2, U3)])
def test_qsc_r1_public_decomposition_structure_and_physical_action_s4_9(gate, params, reference):
    if gate is PhaseShift:
        expected_parts = ((RZ, (params[0],)), (qp.GlobalPhase, (-params[0] / 2,)))
    elif gate is U1:
        expected_parts = ((PhaseShift, params),)
    elif gate is Rot:
        expected_parts = ((RZ, (params[0],)), (RY, (params[1],)), (RZ, (params[2],)))
    elif gate is U2:
        phi, delta = params
        expected_parts = ((Rot, (delta, np.pi / 2, -delta)), (PhaseShift, (delta,)), (PhaseShift, (phi,)))
    else:
        theta, phi, delta = params
        expected_parts = ((Rot, (delta, theta, -delta)), (PhaseShift, (delta,)), (PhaseShift, (phi,)))
    decompositions = (gate.compute_decomposition(*params, wires='target'), gate(*params, wires='target').decomposition())
    for parts in decompositions:
        assert len(parts) == len(expected_parts)
        actual = _I.copy()
        for part, (expected_type, expected_params) in zip(parts, expected_parts):
            assert type(part) is expected_type
            np.testing.assert_allclose(part.data, expected_params, atol=1e-12)
            if expected_type is not qp.GlobalPhase:
                assert list(part.wires) == ['target']
            actual = qp.matrix(part, wire_order=['target']) @ actual
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1, atol=1e-12)
        actual_transfer = [[np.trace(actual.conj().T @ p @ actual @ q).real / 2 for q in _PAULIS] for p in _PAULIS]
        expected_transfer = [[np.trace(reference.conj().T @ p @ reference @ q).real / 2 for q in _PAULIS] for p in _PAULIS]
        np.testing.assert_allclose(actual_transfer, expected_transfer, atol=1e-12)
        if gate is PhaseShift:
            np.testing.assert_allclose(actual, reference, atol=1e-12)

@pytest.mark.parametrize('gate,params,reference', [case for case in _GATE_CASES if case[0] in (RX, RY, RZ, PhaseShift, Rot)])
def test_qsc_r1_single_qubit_rotation_angles_reconstruct_pauli_transfer_s4_10(gate, params, reference):
    angles = gate(*params, wires='target').single_qubit_rot_angles()
    assert len(angles) == 3
    phi, theta, omega = angles
    reconstructed = expm(-0.5j * omega * _Z) @ expm(-0.5j * theta * _Y) @ expm(-0.5j * phi * _Z)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ reconstructed)) / 2, 1, atol=1e-12)
    for p in _PAULIS:
        for q in _PAULIS:
            np.testing.assert_allclose(np.trace(reconstructed.conj().T @ p @ reconstructed @ q).real / 2, np.trace(reference.conj().T @ p @ reference @ q).real / 2, atol=1e-12)

def test_qsc_r1_rx_broadcast_rotation_angles_do_not_drop_batch_entries_s4_11():
    angles = np.array([-0.83, 0.37, 1.19])
    phi, theta, omega = RX(angles, wires='target').single_qubit_rot_angles()
    phi, theta, omega = np.broadcast_arrays(phi, theta, omega)
    assert phi.shape == theta.shape == omega.shape == (3,)
    for index, angle in enumerate(angles):
        reconstructed = expm(-0.5j * omega[index] * _Z) @ expm(-0.5j * theta[index] * _Y) @ expm(-0.5j * phi[index] * _Z)
        expected = expm(-0.5j * angle * _X)
        np.testing.assert_allclose(abs(np.trace(expected.conj().T @ reconstructed)) / 2, 1, atol=1e-12)
        np.testing.assert_allclose(reconstructed.conj().T @ _Y @ reconstructed, expected.conj().T @ _Y @ expected, atol=1e-12)

@pytest.mark.parametrize('gate,generator', _GENERATORS)
def test_qsc_r1_single_parameter_simplification_periods_and_broadcasts_s4_12(gate, generator):
    period = 4 * np.pi if gate in (RX, RY, RZ) else 2 * np.pi
    for theta in (0.0, period, -period, -0.73, period + 0.37, 2 * np.pi):
        simplified = gate(theta, wires='target').simplify()
        wrapped = theta % period
        assert list(simplified.wires) == ['target']
        if np.isclose(wrapped, 0):
            assert type(simplified) is qp.Identity
        else:
            assert type(simplified) is gate
            np.testing.assert_allclose(simplified.data[0], wrapped, atol=1e-12)
        np.testing.assert_allclose(simplified.matrix(), expm(1j * theta * generator), atol=1e-12)
    if gate in (RX, RY, RZ):
        two_pi = gate(2 * np.pi, wires='target').simplify()
        assert type(two_pi) is gate
        np.testing.assert_allclose(two_pi.matrix(), -_I, atol=1e-12)
    angles = np.array([period + 0.37, -0.83, 0.0])
    simplified = gate(angles, wires='target').simplify()
    assert type(simplified) is gate
    assert simplified.batch_size == 3
    np.testing.assert_allclose(simplified.data[0], angles % period, atol=1e-12)
    np.testing.assert_allclose(simplified.matrix(), np.stack([expm(1j * angle * generator) for angle in angles]), atol=1e-12)
    all_identity = gate(np.array([0.0, period, -period]), wires='target').simplify()
    assert type(all_identity) is qp.Identity
    np.testing.assert_allclose(all_identity.matrix(), _I, atol=1e-12)

@pytest.mark.parametrize('gate,params,expected_type,expected_params', ((Rot, (0.0, 0.0, 0.0), qp.Identity, ()), (Rot, (np.pi / 2, 0.73, -np.pi / 2), RX, (0.73,)), (Rot, (0.0, 0.73, 4 * np.pi), RY, (0.73,)), (Rot, (0.37, 0.0, 0.83), RZ, (1.2,)), (Rot, (3 * np.pi, 0.0, 3 * np.pi), RZ, (2 * np.pi,)), (Rot, (np.pi, np.pi / 2, 0.0), qp.Hadamard, ()), (Rot, (-0.37, 0.73, 4 * np.pi + 0.91), Rot, (4 * np.pi - 0.37, 0.73, 0.91)), (U2, (0.0, 0.0), RY, (np.pi / 2,)), (U2, (3 * np.pi / 2, np.pi / 2), RX, (np.pi / 2,)), (U2, (np.pi / 2, 3 * np.pi / 2), RX, (3 * np.pi / 2,)), (U2, (2 * np.pi + 0.37, -0.83), U2, (0.37, 2 * np.pi - 0.83)), (U3, (4 * np.pi, 2 * np.pi, -2 * np.pi), qp.Identity, ()), (U3, (0.0, 0.73, 0.0), PhaseShift, (0.73,)), (U3, (0.73, 3 * np.pi / 2, np.pi / 2), RX, (0.73,)), (U3, (0.73, 0.0, 0.0), RY, (0.73,)), (U3, (0.0, 0.0, 0.73), U3, (0.0, 0.0, 0.73)), (U3, (0.0, 3 * np.pi / 2, np.pi / 2), U3, (0.0, 3 * np.pi / 2, np.pi / 2)), (U3, (-0.73, 2 * np.pi + 0.37, -0.83), U3, (4 * np.pi - 0.73, 0.37, 2 * np.pi - 0.83))))
def test_qsc_r1_every_multi_parameter_simplification_branch_s4_13(gate, params, expected_type, expected_params):
    if gate is Rot:
        phi, theta, omega = params
        reference = expm(-0.5j * omega * _Z) @ expm(-0.5j * theta * _Y) @ expm(-0.5j * phi * _Z)
    else:
        theta, phi, delta = (np.pi / 2, *params) if gate is U2 else params
        reference = np.diag([1, np.exp(1j * phi)]) @ expm(-0.5j * theta * _Y) @ np.diag([1, np.exp(1j * delta)])
    simplified = gate(*params, wires='target').simplify()
    assert type(simplified) is expected_type
    assert list(simplified.wires) == ['target']
    assert len(simplified.data) == len(expected_params)
    for actual_param, expected_param in zip(simplified.data, expected_params):
        np.testing.assert_allclose(actual_param, expected_param, atol=1e-12)
    actual = simplified.matrix()
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1, atol=1e-12)
    for p in _PAULIS:
        for q in _PAULIS:
            np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ q).real / 2, np.trace(reference.conj().T @ p @ reference @ q).real / 2, atol=1e-12)

@pytest.mark.parametrize('gate', tuple((case[0] for case in _GATE_CASES)))
@pytest.mark.parametrize('at_zero', (False, True))
def test_qsc_r1_trainable_simplification_preserves_analytic_matrix_jacobian_s4_14(gate, at_zero):
    base_params, _ = _GATE_REFERENCE[gate]
    values = np.zeros(len(base_params)) if at_zero else np.asarray(base_params)
    trainable = pnp.array(values, requires_grad=True)
    if gate in _GENERATOR_MAP:
        specifications = [(values[0], _GENERATOR_MAP[gate], 0)]
    elif gate is Rot:
        specifications = [(values[0], -0.5 * _Z, 0), (values[1], -0.5 * _Y, 1), (values[2], -0.5 * _Z, 2)]
    elif gate is U2:
        specifications = [(values[1], _P1, 1), (np.pi / 2, -0.5 * _Y, None), (values[0], _P1, 0)]
    else:
        specifications = [(values[2], _P1, 2), (values[0], -0.5 * _Y, 0), (values[1], _P1, 1)]
    factors = [(expm(1j * angle * generator), generator, parameter_index) for angle, generator, parameter_index in specifications]
    reference = _I.copy()
    for factor, _, _ in factors:
        reference = factor @ reference
    derivative_matrices = []
    for parameter_index in range(len(values)):
        derivative = _I.copy()
        for factor, generator, factor_parameter in factors:
            contribution = 1j * generator @ factor if factor_parameter == parameter_index else factor
            derivative = contribution @ derivative
        derivative_matrices.append(derivative)
    expected_jacobian = np.stack([np.concatenate([derivative.real.ravel(), derivative.imag.ravel()]) for derivative in derivative_matrices], axis=-1)
    simplified = gate(*(trainable[index] for index in range(len(values))), wires='target').simplify()
    assert type(simplified) is gate
    assert all((qp.math.requires_grad(parameter) for parameter in simplified.data))
    np.testing.assert_allclose(simplified.matrix(), reference, atol=1e-12)

    def matrix_components(parameters):
        matrix = gate(*(parameters[index] for index in range(len(values))), wires='target').simplify().matrix()
        return qp.math.concatenate([qp.math.reshape(qp.math.real(matrix), (4,)), qp.math.reshape(qp.math.imag(matrix), (4,))])
    np.testing.assert_allclose(qp.jacobian(matrix_components)(trainable), expected_jacobian, rtol=1e-07, atol=1e-09)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, U2, U3, DecompositionUndefinedError, qp

@pytest.mark.parametrize('gate,pauli', [pytest.param(RX, np.array([[0, 1], [1, 0]], dtype=complex), id='RX'), pytest.param(RY, np.array([[0, -1j], [1j, 0]], dtype=complex), id='RY')])
@pytest.mark.parametrize('angles', [pytest.param(0.37, id='scalar'), pytest.param(np.array([-1.13, 0.0, 0.37, 2 * np.pi, 4 * np.pi]), id='broadcast-with-period-boundaries')])
def test_qsc_r2_rotation_numpy_matrix_sparse_adjoint_and_group_s5_1(gate, pauli, angles):
    angles = np.asarray(angles)
    expected = np.stack([expm(-0.5j * angle * pauli) for angle in angles.reshape(-1)]).reshape(angles.shape + (2, 2))
    actual = np.asarray(gate.compute_matrix(angles))
    operation = gate(angles, wires='target')
    assert actual.shape == expected.shape
    assert operation.batch_size == (None if angles.ndim == 0 else angles.size)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(operation.matrix(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(operation.generator().matrix(), -0.5 * pauli, rtol=1e-06, atol=1e-07)
    dagger = np.swapaxes(expected.conj(), -1, -2)
    np.testing.assert_allclose(operation.adjoint().matrix(), dagger, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dagger @ actual, np.broadcast_to(np.eye(2), expected.shape), rtol=1e-06, atol=1e-07)
    increment = 0.73
    np.testing.assert_allclose(gate.compute_matrix(angles + increment), actual @ expm(-0.5j * increment * pauli), rtol=1e-06, atol=1e-07)
    powered = operation.pow(-0.43)
    expected_power = np.stack([expm(-0.5j * (-0.43 * angle) * pauli) for angle in angles.reshape(-1)]).reshape(expected.shape)
    assert len(powered) == 1
    assert powered[0].wires == operation.wires
    np.testing.assert_allclose(powered[0].matrix(), expected_power, rtol=1e-06, atol=1e-07)
    for angle, reference in zip(angles.reshape(-1), expected.reshape(-1, 2, 2)):
        for sparse_format in ('csr', 'csc', 'coo'):
            sparse = gate.compute_sparse_matrix(float(angle), format=sparse_format)
            assert sparse.format == sparse_format
            np.testing.assert_allclose(sparse.toarray(), reference, rtol=1e-06, atol=1e-07)
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.37, wires='target')

@pytest.mark.parametrize('gate,pauli', [pytest.param(RX, np.array([[0, 1], [1, 0]], dtype=complex), id='RX'), pytest.param(RY, np.array([[0, -1j], [1j, 0]], dtype=complex), id='RY')])
@pytest.mark.parametrize('dtype_name', ['float32', 'float64'])
@pytest.mark.parametrize('angles', [pytest.param(0.37, id='scalar'), pytest.param(np.array([0.37]), id='singleton-batch'), pytest.param(np.array([-1.13, 0.0, 0.37, 2 * np.pi]), id='batch')])
def test_qsc_r2_rotation_tensorflow_cast_and_broadcast_s5_2(gate, pauli, dtype_name, angles):
    tf = pytest.importorskip('tensorflow')
    theta = tf.constant(angles, dtype=getattr(tf, dtype_name))
    actual = gate.compute_matrix(theta)
    represented_angles = np.asarray(theta.numpy(), dtype=np.float64)
    expected = np.stack([expm(-0.5j * angle * pauli) for angle in represented_angles.reshape(-1)]).reshape(represented_angles.shape + (2, 2))
    assert qp.math.get_interface(actual) == 'tensorflow'
    assert actual.dtype.is_complex
    assert tuple(actual.shape) == expected.shape
    actual_numpy = actual.numpy()
    np.testing.assert_allclose(actual_numpy, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_numpy, gate.compute_matrix(represented_angles), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.swapaxes(actual_numpy.conj(), -1, -2) @ actual_numpy, np.broadcast_to(np.eye(2), expected.shape), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('gate,pauli', [pytest.param(RX, np.array([[0, 1], [1, 0]], dtype=complex), id='RX'), pytest.param(RY, np.array([[0, -1j], [1j, 0]], dtype=complex), id='RY')])
@pytest.mark.parametrize('angles', [pytest.param(0.37, id='scalar'), pytest.param(np.array([-1.13, 0.37, 1.79]), id='independent-batch-elements')])
def test_qsc_r2_rotation_tensorflow_full_matrix_jacobian_s5_3(gate, pauli, angles):
    tf = pytest.importorskip('tensorflow')
    angles = np.asarray(angles, dtype=np.float64)
    theta = tf.Variable(angles, dtype=tf.float64)
    with tf.GradientTape(persistent=True) as tape:
        matrix = gate.compute_matrix(theta)
        real_part = tf.math.real(matrix)
        imaginary_part = tf.math.imag(matrix)
    real_jacobian = tape.jacobian(real_part, theta, experimental_use_pfor=False)
    imaginary_jacobian = tape.jacobian(imaginary_part, theta, experimental_use_pfor=False)
    del tape
    matrices = np.stack([expm(-0.5j * angle * pauli) for angle in angles.reshape(-1)])
    derivatives = np.stack([-0.5j * pauli @ matrix for matrix in matrices])
    expected_jacobian = np.zeros(angles.shape + (2, 2) + angles.shape, dtype=complex)
    if angles.ndim == 0:
        expected_jacobian[...] = derivatives[0]
    else:
        for index, derivative in enumerate(derivatives):
            expected_jacobian[index, :, :, index] = derivative
    actual_jacobian = real_jacobian.numpy() + 1j * imaginary_jacobian.numpy()
    assert actual_jacobian.shape == expected_jacobian.shape
    np.testing.assert_allclose(matrix.numpy(), matrices.reshape(angles.shape + (2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_jacobian, expected_jacobian, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('dtype_name', ['float32', 'float64'])
@pytest.mark.parametrize('phi_values,delta_values,tensor_phi,tensor_delta', [pytest.param(0.37, -0.73, True, True, id='two-tensor-scalars'), pytest.param(np.array([0.37]), np.array([-0.73]), True, True, id='singleton-batch'), pytest.param(np.array([-1.17, 0.37, 2.31]), np.array([-0.73, 1.19, -2.03]), True, True, id='two-tensor-batches'), pytest.param(np.array([-1.17, 0.37, 2.31]), -0.73, True, True, id='tensor-phi-batch'), pytest.param(0.37, np.array([-0.73, 1.19, -2.03]), True, True, id='tensor-delta-batch'), pytest.param(0.37, np.array([-0.73, 1.19, -2.03]), False, True, id='python-phi-tensor-delta'), pytest.param(np.array([-1.17, 0.37, 2.31]), -0.73, True, False, id='tensor-phi-python-delta')])
def test_qsc_r2_u2_tensorflow_casts_mixed_inputs_and_broadcast_s5_4(dtype_name, phi_values, delta_values, tensor_phi, tensor_delta):
    tf = pytest.importorskip('tensorflow')
    dtype = getattr(tf, dtype_name)
    phi = tf.constant(phi_values, dtype=dtype) if tensor_phi else phi_values
    delta = tf.constant(delta_values, dtype=dtype) if tensor_delta else delta_values
    actual = U2.compute_matrix(phi, delta)
    p, d = np.broadcast_arrays(phi_values, delta_values)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    quarter_turn = expm(-0.25j * np.pi * pauli_y)
    expected = np.stack([np.diag([1.0, np.exp(1j * phase_phi)]) @ quarter_turn @ np.diag([1.0, np.exp(1j * phase_delta)]) for phase_phi, phase_delta in zip(p.reshape(-1), d.reshape(-1))]).reshape(p.shape + (2, 2))
    assert qp.math.get_interface(actual) == 'tensorflow'
    assert actual.dtype.is_complex
    assert tuple(actual.shape) == expected.shape
    actual_numpy = actual.numpy()
    np.testing.assert_allclose(actual_numpy, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_numpy, U2.compute_matrix(np.asarray(phi_values), np.asarray(delta_values)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.det(actual_numpy), np.exp(1j * (p + d)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.swapaxes(actual_numpy.conj(), -1, -2) @ actual_numpy, np.broadcast_to(np.eye(2), expected.shape), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('phi_values,delta_values', [pytest.param(0.37, -0.73, id='scalars'), pytest.param(np.array([-1.17, 0.37, 2.31]), -0.73, id='shared-delta-gradient'), pytest.param(0.37, np.array([-0.73, 1.19, -2.03]), id='shared-phi-gradient'), pytest.param(np.array([-1.17, 0.37, 2.31]), np.array([-0.73, 1.19, -2.03]), id='independent-batched-gradients')])
def test_qsc_r2_u2_tensorflow_casts_preserve_parameter_gradients_s5_5(phi_values, delta_values):
    tf = pytest.importorskip('tensorflow')
    p, d = np.broadcast_arrays(phi_values, delta_values)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    quarter_turn = expm(-0.25j * np.pi * pauli_y)
    expected = np.stack([np.diag([1.0, np.exp(1j * phase_phi)]) @ quarter_turn @ np.diag([1.0, np.exp(1j * phase_delta)]) for phase_phi, phase_delta in zip(p.reshape(-1), d.reshape(-1))]).reshape(p.shape + (2, 2))
    rng = np.random.default_rng(42)
    weights = rng.normal(size=expected.shape) + 1j * rng.normal(size=expected.shape)
    phi = tf.Variable(phi_values, dtype=tf.float64)
    delta = tf.Variable(delta_values, dtype=tf.float64)
    with tf.GradientTape() as tape:
        matrix = U2.compute_matrix(phi, delta)
        tensor_weights = tf.constant(weights, dtype=matrix.dtype)
        loss = tf.math.real(tf.reduce_sum(tf.math.conj(tensor_weights) * matrix))
    gradients = tape.gradient(loss, [phi, delta])
    projector = np.diag([0.0, 1.0])
    derivative_phi = 1j * (projector @ expected)
    derivative_delta = 1j * (expected @ projector)
    phi_contributions = np.real(np.sum(weights.conj() * derivative_phi, axis=(-2, -1)))
    delta_contributions = np.real(np.sum(weights.conj() * derivative_delta, axis=(-2, -1)))
    expected_phi_gradient = phi_contributions.sum() if np.ndim(phi_values) == 0 else phi_contributions
    expected_delta_gradient = delta_contributions.sum() if np.ndim(delta_values) == 0 else delta_contributions
    np.testing.assert_allclose(matrix.numpy(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(loss.numpy(), np.real(np.sum(weights.conj() * expected)), rtol=1e-06, atol=1e-07)
    for gradient, reference, values in zip(gradients, (expected_phi_gradient, expected_delta_gradient), (phi_values, delta_values)):
        assert tuple(gradient.shape) == np.shape(values)
        np.testing.assert_allclose(gradient.numpy(), reference, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('phi,delta', [pytest.param(0.37, -0.73, id='generic-scalars'), pytest.param(0.0, 0.0, id='zero-phases'), pytest.param(-7.31, 8.23, id='outside-principal-period'), pytest.param(np.array([0.37]), -0.73, id='singleton-batch'), pytest.param(np.array([-1.17, 0.37, 2.31]), -0.73, id='broadcast-phi'), pytest.param(0.37, np.array([-0.73, 1.19, -2.03]), id='broadcast-delta'), pytest.param(np.array([-1.17, 0.37, 2.31]), np.array([-0.73, 1.19, -2.03]), id='paired-broadcast')])
def test_qsc_r2_u2_numpy_decomposition_adjoint_and_phase_rich_state_s5_6(phi, delta):
    p, d = np.broadcast_arrays(phi, delta)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    quarter_turn = expm(-0.25j * np.pi * pauli_y)
    expected = np.stack([np.diag([1.0, np.exp(1j * phase_phi)]) @ quarter_turn @ np.diag([1.0, np.exp(1j * phase_delta)]) for phase_phi, phase_delta in zip(p.reshape(-1), d.reshape(-1))]).reshape(p.shape + (2, 2))
    operation = U2(phi, delta, wires='target')
    actual = np.asarray(U2.compute_matrix(phi, delta))
    assert actual.shape == expected.shape
    assert operation.batch_size == (None if p.ndim == 0 else p.size)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(operation.matrix(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U3.compute_matrix(np.pi / 2, phi, delta), expected, rtol=1e-06, atol=1e-07)
    decomposed = np.eye(2, dtype=complex)
    for factor in U2.compute_decomposition(phi, delta, wires='target'):
        assert tuple(factor.wires) == ('target',)
        decomposed = np.asarray(factor.matrix()) @ decomposed
    np.testing.assert_allclose(decomposed, expected, rtol=1e-06, atol=1e-07)
    adjoint = np.asarray(operation.adjoint().matrix())
    np.testing.assert_allclose(adjoint, np.swapaxes(expected.conj(), -1, -2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adjoint @ actual, np.broadcast_to(np.eye(2), expected.shape), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    evolved = actual @ psi
    reference_state = expected @ psi
    np.testing.assert_allclose(evolved[..., :, None] * evolved.conj()[..., None, :], reference_state[..., :, None] * reference_state.conj()[..., None, :], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.einsum('...i,ij,...j->...', evolved.conj(), pauli_y, evolved), np.einsum('...i,ij,...j->...', reference_state.conj(), pauli_y, reference_state), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(np.abs(evolved) ** 2, axis=-1), 1.0, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    actual_dagger = np.swapaxes(actual.conj(), -1, -2)
    expected_dagger = np.swapaxes(expected.conj(), -1, -2)
    evolved_rho = actual @ rho @ actual_dagger
    np.testing.assert_allclose(evolved_rho, expected @ rho @ expected_dagger, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adjoint @ evolved_rho @ actual, np.broadcast_to(rho, expected.shape), rtol=1e-06, atol=1e-07)
