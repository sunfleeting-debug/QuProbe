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
from math import comb
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import issparse
import pennylane.ops.qubit.parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, U1, U2, U3, DecompositionUndefinedError, PhaseShift, Rot, qp, resource_rep
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0]).astype(complex)
_P1 = np.diag([0.0, 1.0]).astype(complex)
_I2 = np.eye(2, dtype=complex)
_GENERATORS = {RX: -_X / 2, RY: -_Y / 2, RZ: -_Z / 2, U1: _P1, PhaseShift: _P1}
_A = np.array([0.0, 0.37, -0.73, 2 * np.pi])
_B = np.array([-0.41, 0.0, 1.19, -0.83])
_CAST_CASES = [(RX, (_A,)), (RY, (_A,)), (U2, (_A, -0.29)), (U2, (0.61, _B)), (U2, (_A, _B))]

def _qsc_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07, equal_nan=False)

def _qsc_reference(gate, *angles):
    """Independent scalar and broadcast references from matrix exponentials."""
    if any((np.ndim(angle) for angle in angles)):
        return np.stack([_qsc_reference(gate, *row) for row in zip(*np.broadcast_arrays(*angles))])
    if gate in _GENERATORS:
        return expm(1j * angles[0] * _GENERATORS[gate])
    if gate is Rot:
        phi, theta, omega = angles
        return expm(-0.5j * omega * _Z) @ expm(-0.5j * theta * _Y) @ expm(-0.5j * phi * _Z)
    if gate is U2:
        theta, phi, delta = (np.pi / 2, *angles)
    elif gate is U3:
        theta, phi, delta = angles
    else:
        raise ValueError(f'No reference defined for {gate}')
    return np.diag([1.0, np.exp(1j * phi)]) @ expm(-0.5j * theta * _Y) @ np.diag([1.0, np.exp(1j * delta)])

def _qsc_product(operations, wire_order):
    result = np.eye(2 ** len(wire_order), dtype=complex)
    for operation in operations:
        result = qp.matrix(operation, wire_order=wire_order) @ result
    return result

def _qsc_same_action(actual, reference):
    """Compare single-qubit actions without fixing an irrelevant global phase."""
    _qsc_close(actual.conj().T @ actual, _I2)
    _qsc_close(abs(np.trace(reference.conj().T @ actual)) / 2, 1.0)
    for p in (_X, _Y, _Z):
        for q in (_X, _Y, _Z):
            actual_transfer = np.trace(actual.conj().T @ p @ actual @ q).real / 2
            expected_transfer = np.trace(reference.conj().T @ p @ reference @ q).real / 2
            _qsc_close(actual_transfer, expected_transfer)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = actual @ psi
    ref = reference @ psi
    _qsc_close(np.outer(out, out.conj()), np.outer(ref, ref.conj()))
    _qsc_close(np.vdot(out, _Y @ out), np.vdot(ref, _Y @ ref))

@pytest.mark.parametrize('gate, angles', _CAST_CASES)
def test_qsc_noobs_r2_tensorflow_conversion_dispatch_s4_1(monkeypatch, gate, angles):
    backend = Mock(wraps=qp)
    backend.math.get_interface.return_value = 'tensorflow'

    def numpy_asarray(value, *, like):
        assert like == 'tensorflow'
        return np.asarray(value)
    backend.math.asarray.side_effect = numpy_asarray
    monkeypatch.setattr(single, 'qp', backend)
    actual = gate.compute_matrix(*angles)
    expected = _qsc_reference(gate, *angles)
    _qsc_close(actual, expected)
    _qsc_close(actual.conj().swapaxes(-1, -2) @ actual, np.broadcast_to(_I2, expected.shape))
    assert backend.math.cast_like.call_count == 2
    for call in backend.math.cast_like.call_args_list:
        operand, exemplar = call.args
        assert np.iscomplexobj(exemplar)
        _qsc_close(qp.math.cast_like(operand, exemplar), np.asarray(operand, dtype=complex))

@pytest.mark.parametrize('gate, angles', [(RX, (-0.73,)), (RY, (0.37,)), (U2, (0.37, -0.73)), (U2, (0.0, 0.0)), (U2, (-0.83, 0.83))])
def test_qsc_noobs_r2_tensorflow_scalar_conversion_dispatch_s4_2(monkeypatch, gate, angles):
    backend = Mock(wraps=qp)
    backend.math.get_interface.return_value = 'tensorflow'
    backend.math.asarray.side_effect = lambda x, *, like: np.asarray(x)
    monkeypatch.setattr(single, 'qp', backend)
    actual = gate.compute_matrix(*angles)
    expected = _qsc_reference(gate, *angles)
    _qsc_close(actual, expected)
    _qsc_close(actual.conj().T @ actual, _I2)
    _qsc_close(np.linalg.det(actual), np.linalg.det(expected))

@pytest.mark.parametrize('gate', [RX, RY, RZ])
@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
def test_qsc_noobs_r2_dense_sparse_rotation_periodicity_s4_3(gate, fmt):
    for theta in (-0.73, 0.0, np.pi, 2 * np.pi, 4 * np.pi + 0.37):
        reference = _qsc_reference(gate, theta)
        sparse = gate.compute_sparse_matrix(theta, format=fmt)
        assert issparse(sparse)
        assert sparse.format == fmt
        _qsc_close(sparse.toarray(), reference)
        _qsc_close(gate.compute_matrix(theta), reference)
        _qsc_close(gate.compute_matrix(theta + 2 * np.pi), -reference)
        _qsc_close(gate.compute_matrix(theta + 4 * np.pi), reference)
        _qsc_close(gate(theta, wires='q').simplify().matrix(), reference)
    _qsc_close(gate(2 * np.pi, wires='q').simplify().matrix(), -_I2)
    identity = gate(4 * np.pi, wires='q').simplify()
    assert isinstance(identity, qp.Identity)
    _qsc_close(identity.matrix(), _I2)

@pytest.mark.parametrize('gate', list(_GENERATORS))
def test_qsc_noobs_r2_generator_derivative_and_fractional_power_s4_4(gate):
    theta = -0.73
    operation = gate(theta, wires='target')
    generator = qp.matrix(operation.generator(), wire_order=['target'])
    expected_generator = _GENERATORS[gate]
    reference = _qsc_reference(gate, theta)
    _qsc_close(generator, expected_generator)
    _qsc_close(generator.conj().T, generator)
    _qsc_close(operation.matrix(), expm(1j * theta * expected_generator))
    _qsc_close(operation.adjoint().matrix(), reference.conj().T)
    h = 1e-06
    derivative = (gate.compute_matrix(theta + h) - gate.compute_matrix(theta - h)) / (2 * h)
    _qsc_close(derivative, 1j * expected_generator @ reference)
    for exponent in (-1.25, 0.0, 0.5, 2.0):
        powered, = operation.pow(exponent)
        assert powered.wires == operation.wires
        _qsc_close(powered.matrix(), expm(1j * exponent * theta * expected_generator))
    half, = operation.pow(0.5)
    _qsc_close(half.matrix() @ half.matrix(), reference)

@pytest.mark.parametrize('phi, delta', [(0.0, 0.0), (0.0, -0.73), (0.37, 0.0), (0.37, -0.37), (-0.73, 1.19), (2 * np.pi + 0.37, -4 * np.pi - 0.73), (np.pi / 2, 3 * np.pi / 2)])
def test_qsc_noobs_r2_u2_phase_order_and_complex_state_action_s4_5(phi, delta):
    operation = U2(phi, delta, wires='target')
    reference = _qsc_reference(U2, phi, delta)
    actual = operation.matrix()
    _qsc_close(actual, reference)
    _qsc_close(U3.compute_matrix(np.pi / 2, phi, delta), reference)
    _qsc_close(operation.adjoint().matrix(), reference.conj().T)
    _qsc_close(np.linalg.det(actual), np.exp(1j * (phi + delta)))
    _qsc_close(U2.compute_matrix(phi + 2 * np.pi, delta - 2 * np.pi), reference)
    decomposition = _qsc_product(operation.decomposition(), ['target'])
    _qsc_same_action(decomposition, reference)
    for relative_phase in (1.0, 1j):
        psi = np.array([1.0, relative_phase], dtype=complex) / np.sqrt(2)
        out = actual @ psi
        ref = reference @ psi
        _qsc_close(np.outer(out, out.conj()), np.outer(ref, ref.conj()))
        _qsc_close(np.vdot(out, _Y @ out), np.vdot(ref, _Y @ ref))
        _qsc_close(np.vdot(out, out), 1.0)

@pytest.mark.parametrize('gate, angles, reduced_type', [(Rot, (4 * np.pi, 0.0, -4 * np.pi), qp.Identity), (Rot, (np.pi / 2, -0.73, -np.pi / 2), RX), (Rot, (0.0, 0.73, 0.0), RY), (Rot, (0.37, 4 * np.pi, -0.73), RZ), (Rot, (np.pi, np.pi / 2, 0.0), qp.Hadamard), (Rot, (-0.37, 0.73, 1.19), Rot), (U2, (2 * np.pi, -2 * np.pi), RY), (U2, (-np.pi / 2, np.pi / 2), RX), (U2, (np.pi / 2, -np.pi / 2), RX), (U2, (0.0, 0.73), U2), (U2, (0.37, -0.73), U2), (U3, (4 * np.pi, 2 * np.pi, -2 * np.pi), qp.Identity), (U3, (0.0, -0.73, 0.0), PhaseShift), (U3, (0.37, -np.pi / 2, np.pi / 2), RX), (U3, (-0.73, 0.0, 0.0), RY), (U3, (0.0, 0.37, -0.73), U3), (U3, (0.37, -0.73, 1.19), U3)])
def test_qsc_noobs_r2_simplification_and_decomposition_actions_s4_6(gate, angles, reduced_type):
    operation = gate(*angles, wires='target')
    reference = _qsc_reference(gate, *angles)
    simplified = operation.simplify()
    assert isinstance(simplified, reduced_type)
    assert simplified.wires == operation.wires
    _qsc_close(operation.matrix(), reference)
    _qsc_close(operation.adjoint().matrix(), reference.conj().T)
    _qsc_same_action(simplified.matrix(), reference)
    _qsc_same_action(_qsc_product(operation.decomposition(), ['target']), reference)

@pytest.mark.parametrize('gate', [RX, RY, RZ, PhaseShift, U1])
def test_qsc_noobs_r2_trainable_zero_preserves_generator_derivative_s4_7(gate):
    theta = qp.numpy.array(0.0, requires_grad=True)
    generator = _GENERATORS[gate]
    simplified = gate(theta, wires='target').simplify()
    assert isinstance(simplified, gate)
    _qsc_close(simplified.matrix(), _I2)
    weights = np.array([[0.37 + 0.23j, -0.71 + 0.43j], [0.83 - 0.59j, -0.29 + 0.97j]])

    def objective(angle):
        matrix = gate(angle, wires='target').simplify().matrix()
        return qp.math.real(qp.math.sum(matrix * weights))
    expected = np.real(np.sum(1j * generator * weights))
    _qsc_close(qp.grad(objective)(theta), expected)

def test_qsc_noobs_r2_u2_trainable_zero_phase_gradients_s4_8():
    angles = qp.numpy.array([0.0, 0.0], requires_grad=True)

    def objective(params):
        matrix = U2(params[0], params[1], wires='target').simplify().matrix()
        return qp.math.imag(matrix[1, 0] + 2 * matrix[0, 1] + 3 * matrix[1, 1])
    _qsc_close(objective(angles), 0.0)
    _qsc_close(qp.grad(objective)(angles), np.array([4.0, 1.0]) / np.sqrt(2))

@pytest.mark.parametrize('gate, angles', [(RX, (0.37,)), (RX, (2 * np.pi,)), (RY, (-0.73,)), (RZ, (1.19,)), (PhaseShift, (-0.83,)), (Rot, (0.37, -0.73, 1.19))])
def test_qsc_noobs_r2_controlled_gate_wire_asymmetry_and_mixed_state_s4_9(gate, angles):
    operation = gate(*angles, wires='target')
    controlled = operation._controlled(qp.wires.Wires(['control']))
    unitary = _qsc_reference(gate, *angles)
    p0 = _I2 - _P1
    expected = np.kron(p0, _I2) + np.kron(_P1, unitary)
    reversed_expected = np.kron(_I2, p0) + np.kron(unitary, _P1)
    actual = qp.matrix(controlled, wire_order=['control', 'target'])
    reversed_actual = qp.matrix(controlled, wire_order=['target', 'control'])
    _qsc_close(actual, expected)
    _qsc_close(reversed_actual, reversed_expected)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    evolved = reversed_actual @ rho @ reversed_actual.conj().T
    reference = reversed_expected @ rho @ reversed_expected.conj().T
    _qsc_close(evolved, reference)
    _qsc_close(np.trace(evolved), 1.0)
    _qsc_close(evolved.conj().T, evolved)
    _qsc_close(reversed_actual.conj().T @ evolved @ reversed_actual, rho)
    odd_y = np.kron(_X, _Y)
    even_y = np.kron(_Y, _Y)
    for observable in (odd_y, even_y):
        _qsc_close(np.trace(observable @ evolved), np.trace(observable @ reference))

@pytest.mark.parametrize('gate, angles, rule', [(RX, (0.37,), single._controlled_rx_decomp), (RY, (-0.73,), single._controlled_ry_decomp), (RZ, (1.19,), single._controlled_rz_decomp), (Rot, (0.37, -0.73, 1.19), single._controlled_rot_decomp)])
@pytest.mark.parametrize('num_controls', [1, 2])
def test_qsc_noobs_r2_controlled_decomposition_exact_blocks_s4_10(gate, angles, rule, num_controls):
    controls = ['c0', 'c1'][:num_controls]
    wires = controls + ['target']
    with qp.queuing.AnnotatedQueue() as queue:
        rule(*angles, wires=wires, control_wires=controls, work_wires=[], work_wire_type='borrowed')
    unitary = _qsc_reference(gate, *angles)
    dimension = 2 ** len(wires)
    reference = np.eye(dimension, dtype=complex)
    reference[-2:, -2:] = unitary
    actual = _qsc_product(queue.queue, wires)
    _qsc_close(actual, reference)
    _qsc_close(actual.conj().T @ actual, np.eye(dimension))
    active_controls = np.zeros((2 ** num_controls, 2 ** num_controls))
    active_controls[-1, -1] = 1.0
    reversed_reference = np.eye(dimension) + np.kron(unitary - _I2, active_controls)
    _qsc_close(_qsc_product(queue.queue, ['target'] + controls), reversed_reference)

@pytest.mark.parametrize('num_controls', [1, 2])
@pytest.mark.parametrize('theta', [0.0, -0.73])
def test_qsc_noobs_r2_controlled_phase_pauli_subset_resources_s4_11(num_controls, theta):
    wires = ['c0', 'c1', 'target'][-(num_controls + 1):]
    n = len(wires)
    with qp.queuing.AnnotatedQueue() as queue:
        single._cphase_to_ppr(theta, wires=wires)
    reference = np.eye(2 ** n, dtype=complex)
    reference[-1, -1] = np.exp(1j * theta)
    _qsc_close(_qsc_product(queue.queue, wires), reference)
    expected_resources = {resource_rep(qp.PauliRot, pauli_word='Z' * k): comb(n, k) for k in range(1, n + 1)}
    expected_resources[resource_rep(qp.GlobalPhase)] = 1
    assert single._cphase_to_ppr_resource(num_controls) == expected_resources
    observed_resources = Counter((resource_rep(type(op), **op.resource_params) for op in queue.queue))
    assert dict(observed_resources) == expected_resources
    for op in queue.queue:
        if isinstance(op, qp.PauliRot):
            k = len(op.wires)
            _qsc_close(op.data[0], -theta * (-1) ** k / 2 ** (n - 1))
        else:
            assert isinstance(op, qp.GlobalPhase)
            _qsc_close(op.data[0], -theta / 2 ** n)

@pytest.mark.parametrize('gate', [RX, RY, RZ])
def test_qsc_noobs_r2_rotation_undefined_decomposition_and_sparse_format_s4_12(gate):
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.37, wires=['target'])
    with pytest.raises(DecompositionUndefinedError):
        gate(-0.73, wires='target').decomposition()
    with pytest.raises(ValueError):
        gate.compute_sparse_matrix(0.37, format='invalid_sparse_format')

@pytest.mark.parametrize('gate, angles', [(U2, (_A[:2], _B[:3])), (U3, (_A[:2], 0.37, _B[:3])), (Rot, (0.37, _A[:2], _B[:3]))])
def test_qsc_noobs_r2_incompatible_parameter_broadcast_rejected_s4_13(gate, angles):
    with pytest.raises(ValueError, match='[Bb]roadcast'):
        _ = gate(*angles, wires='target').batch_size

@pytest.mark.parametrize('gate, angles', [(RX, (0.37,)), (RY, (-0.73,)), (U2, (0.37, -0.73)), (U3, (0.37, -0.73, 1.19)), (Rot, (0.37, -0.73, 1.19))])
def test_qsc_noobs_r2_single_qubit_wire_count_contract_s4_14(gate, angles):
    with pytest.raises(ValueError, match='wire'):
        gate(*angles, wires=['first', 'second'])

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, U1, U2, U3, PhaseShift, Rot, qp
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1.0, -1.0]).astype(complex)
_P1 = np.diag([0.0, 1.0]).astype(complex)
_I2 = np.eye(2, dtype=complex)
_GENERATORS = {RX: -_X / 2, RY: -_Y / 2, RZ: -_Z / 2, U1: _P1, PhaseShift: _P1}
_A = np.array([0.0, 0.37, -0.73, 2 * np.pi])
_B = np.array([-0.41, 0.0, 1.19, -0.83])
_CAST_CASES = [(RX, (_A,)), (RY, (_A,)), (U2, (_A, -0.29)), (U2, (0.61, _B)), (U2, (_A, _B))]

def _qsc_close_s5(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07, equal_nan=False)

def _qsc_spectrum_close(actual, expected):
    """Compare two eigenvalues per batch without imposing an ordering."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert expected.shape[-1] == 2
    for actual_row, expected_row in zip(actual.reshape(-1, 2), expected.reshape(-1, 2)):
        forward_error = np.max(np.abs(actual_row - expected_row))
        reverse_error = np.max(np.abs(actual_row[::-1] - expected_row))
        matched = actual_row if forward_error <= reverse_error else actual_row[::-1]
        _qsc_close_s5(matched, expected_row)

def _qsc_reference_s5(gate, *angles):
    """Independent scalar and broadcast references from matrix exponentials."""
    if any((np.ndim(angle) for angle in angles)):
        return np.stack([_qsc_reference_s5(gate, *row) for row in zip(*np.broadcast_arrays(*angles))])
    if gate in _GENERATORS:
        return expm(1j * angles[0] * _GENERATORS[gate])
    if gate is Rot:
        phi, theta, omega = angles
        return expm(-0.5j * omega * _Z) @ expm(-0.5j * theta * _Y) @ expm(-0.5j * phi * _Z)
    if gate is U2:
        theta, phi, delta = (np.pi / 2, *angles)
    elif gate is U3:
        theta, phi, delta = angles
    else:
        raise ValueError(f'No reference defined for {gate}')
    return np.diag([1.0, np.exp(1j * phi)]) @ expm(-0.5j * theta * _Y) @ np.diag([1.0, np.exp(1j * delta)])

def _qsc_product_s5(operations, wire_order):
    result = np.eye(2 ** len(wire_order), dtype=complex)
    for operation in operations:
        result = qp.matrix(operation, wire_order=wire_order) @ result
    return result

@pytest.mark.parametrize('gate, angles', _CAST_CASES + [(RZ, (_A,)), (PhaseShift, (_B,)), (U1, (_A,)), (Rot, (_A, 0.53, _B)), (Rot, (-0.37, _A, 0.91)), (U3, (_A, 0.49, _B)), (U3, (0.71, _A, -0.43))])
def test_qsc_noobs_r2_broadcast_canonical_matrices_and_adjoint_s5_1(gate, angles):
    reference = _qsc_reference_s5(gate, *angles)
    actual = gate.compute_matrix(*angles)
    operation = gate(*angles, wires='target')
    adjoint = operation.adjoint()
    assert operation.batch_size == len(reference)
    assert adjoint.wires == operation.wires
    _qsc_close_s5(actual, reference)
    _qsc_close_s5(operation.matrix(), reference)
    _qsc_close_s5(adjoint.matrix(), reference.conj().swapaxes(-1, -2))
    _qsc_close_s5(adjoint.matrix() @ actual, np.broadcast_to(_I2, reference.shape))
    _qsc_close_s5(operation.adjoint().adjoint().matrix(), reference)
    if gate is U2:
        phi, delta = angles
        _qsc_close_s5(U3.compute_matrix(np.pi / 2, phi, delta), reference)
        _qsc_close_s5(np.linalg.det(actual), np.exp(1j * (phi + delta)))
    if gate in (RZ, PhaseShift, U1):
        _qsc_spectrum_close(operation.eigvals(), np.diagonal(reference, axis1=-2, axis2=-1))

@pytest.mark.parametrize('gate', [PhaseShift, U1])
@pytest.mark.parametrize('theta', [0.0, -0.73, 2 * np.pi, 4 * np.pi + 0.37])
def test_qsc_noobs_r2_phase_global_factor_and_eigenvalues_s5_2(gate, theta):
    operation = gate(theta, wires='target')
    reference = np.diag([1.0, np.exp(1j * theta)])
    _qsc_close_s5(operation.matrix(), reference)
    _qsc_spectrum_close(operation.eigvals(), np.diag(reference))
    _qsc_close_s5(operation.simplify().matrix(), reference)
    _qsc_close_s5(operation.adjoint().matrix(), reference.conj().T)
    _qsc_close_s5(_qsc_product_s5(operation.decomposition(), ['target']), reference)
    _qsc_close_s5(reference, np.exp(0.5j * theta) * RZ.compute_matrix(theta))
    if theta in (0.0, 2 * np.pi):
        assert isinstance(operation.simplify(), qp.Identity)
