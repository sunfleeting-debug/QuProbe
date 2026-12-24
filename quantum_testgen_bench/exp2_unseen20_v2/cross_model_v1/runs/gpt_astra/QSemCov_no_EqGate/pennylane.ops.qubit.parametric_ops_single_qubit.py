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
import pennylane.ops.qubit.parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, U1, U2, U3, DecompositionUndefinedError, PhaseShift, Rot, _can_replace, qp, resource_rep, stack_last
_QSC_R1_RTOL = 1e-06
_QSC_R1_ATOL = 1e-07
_QSC_R1_I = np.eye(2, dtype=complex)
_QSC_R1_X = np.array([[0, 1], [1, 0]], dtype=complex)
_QSC_R1_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_QSC_R1_Z = np.diag([1, -1]).astype(complex)
_QSC_R1_PAULIS = np.array([_QSC_R1_I, _QSC_R1_X, _QSC_R1_Y, _QSC_R1_Z])
_QSC_R1_PSI = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
_QSC_R1_OBSERVABLE = 0.37 * _QSC_R1_X + 0.73 * _QSC_R1_Y - 0.41 * _QSC_R1_Z
_QSC_R1_GENERATORS = {RX: -0.5 * _QSC_R1_X, RY: -0.5 * _QSC_R1_Y, RZ: -0.5 * _QSC_R1_Z, PhaseShift: np.diag([0, 1]).astype(complex), U1: np.diag([0, 1]).astype(complex)}
_QSC_R1_CASES = [(RX, (0.37,)), (RY, (0.73,)), (RZ, (-0.91,)), (PhaseShift, (0.61,)), (U1, (-0.47,)), (Rot, (0.37, 0.73, -1.11)), (U2, (0.37, -0.91)), (U3, (0.73, 0.37, -1.11))]
_QSC_R1_SINGLE_CASES = _QSC_R1_CASES[:5]

def _qsc_r1_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=_QSC_R1_RTOL, atol=_QSC_R1_ATOL)

def _qsc_r1_ref(gate, params):
    if gate in _QSC_R1_GENERATORS:
        return expm(1j * params[0] * _QSC_R1_GENERATORS[gate])
    if gate is Rot:
        phi, theta, omega = params
        return expm(-0.5j * omega * _QSC_R1_Z) @ expm(-0.5j * theta * _QSC_R1_Y) @ expm(-0.5j * phi * _QSC_R1_Z)
    if gate is U2:
        phi, delta = params
        theta = np.pi / 2
    elif gate is U3:
        theta, phi, delta = params
    else:
        raise AssertionError(f'Unhandled reference gate: {gate}')
    return np.diag([1, np.exp(1j * phi)]) @ expm(-0.5j * theta * _QSC_R1_Y) @ np.diag([1, np.exp(1j * delta)])

def _qsc_r1_inputs(params, mask):
    offsets = np.array([-0.19, 0.0, 0.43])
    return tuple((value + (index + 1) * offsets if mask & 1 << index else value for index, value in enumerate(params)))

def _qsc_r1_batched_ref(gate, params):
    broadcast = np.broadcast_arrays(*params)
    if broadcast[0].ndim == 0:
        return _qsc_r1_ref(gate, tuple((value.item() for value in broadcast)))
    return np.stack([_qsc_r1_ref(gate, tuple((value[index] for value in broadcast))) for index in range(broadcast[0].size)])

def _qsc_r1_same_action(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    dimension = expected.shape[0]
    overlap = abs(np.trace(expected.conj().T @ actual)) / dimension
    _qsc_r1_close(overlap, 1.0)
    _qsc_r1_close(actual.conj().T @ actual, np.eye(dimension))
    if dimension == 2:
        paulis = _QSC_R1_PAULIS
    else:
        assert dimension == 4
        paulis = np.array([np.kron(p, q) for p in _QSC_R1_PAULIS for q in _QSC_R1_PAULIS])

    def transfer(unitary):
        evolved = unitary.conj().T @ paulis @ unitary
        return np.real(np.einsum('pij,qji->pq', evolved, paulis)) / dimension
    _qsc_r1_close(transfer(actual), transfer(expected))

def _qsc_r1_script_matrix(operations, wires):
    script = qp.tape.QuantumScript(list(operations))
    return np.asarray(qp.matrix(script, wire_order=wires))

def _qsc_r1_queue(rule, params, wires, **kwargs):
    with qp.queuing.AnnotatedQueue() as queue:
        rule(*params, wires=wires, **kwargs)
    return qp.tape.QuantumScript.from_queue(queue).operations

def _qsc_r1_resource_counts(operations):
    return Counter((resource_rep(type(op), **op.resource_params) for op in operations))

def _qsc_r1_normalized_resources(resources):
    return Counter({resource_rep(key) if isinstance(key, type) else key: count for key, count in resources.items()})

def _qsc_r1_controlled_ref(target, control_values):
    dimension = 2 ** (len(control_values) + 1)
    expected = np.eye(dimension, dtype=complex)
    control_index = sum((int(value) << len(control_values) - index - 1 for index, value in enumerate(control_values)))
    start = 2 * control_index
    expected[start:start + 2, start:start + 2] = target
    return expected

@pytest.mark.parametrize('gate,params,mask', [(gate, params, mask) for gate, params in _QSC_R1_CASES for mask in range(1 << len(params))])
def test_qsc_r1_exact_matrices_all_broadcast_parameter_positions_s4_1(gate, params, mask):
    inputs = _qsc_r1_inputs(params, mask)
    expected = _qsc_r1_batched_ref(gate, inputs)
    op = gate(*inputs, wires=['target'], id='qsc-r1')
    _qsc_r1_close(gate.compute_matrix(*inputs), expected)
    _qsc_r1_close(op.matrix(), expected)
    _qsc_r1_close(qp.matrix(op), expected)
    assert op.batch_size == (3 if mask else None)
    assert op.resource_params == {}
    matrices = expected if mask else expected[np.newaxis]
    for matrix in matrices:
        _qsc_r1_close(matrix.conj().T @ matrix, _QSC_R1_I)

@pytest.mark.parametrize('gate,params', _QSC_R1_CASES)
def test_qsc_r1_complex_state_and_mixed_density_action_s4_2(gate, params):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    assert abs(rho[0, 1].imag) > 0.001
    actual = np.asarray(gate(*params, wires='target').matrix())
    expected = _qsc_r1_ref(gate, params)
    actual_state = actual @ _QSC_R1_PSI
    expected_state = expected @ _QSC_R1_PSI
    actual_projector = np.outer(actual_state, actual_state.conj())
    expected_projector = np.outer(expected_state, expected_state.conj())
    _qsc_r1_close(actual_projector, expected_projector)
    assert not np.allclose(expected_projector, np.outer(_QSC_R1_PSI, _QSC_R1_PSI.conj()))
    _qsc_r1_close(np.vdot(actual_state, _QSC_R1_Y @ actual_state), np.vdot(expected_state, _QSC_R1_Y @ expected_state))
    _qsc_r1_close(actual @ rho @ actual.conj().T, expected @ rho @ expected.conj().T)
    recovered = actual.conj().T @ (actual @ rho @ actual.conj().T) @ actual
    _qsc_r1_close(recovered, rho)

@pytest.mark.parametrize('gate,params', _QSC_R1_SINGLE_CASES)
def test_qsc_r1_generator_exact_entries_exponential_and_derivative_s4_3(gate, params):
    theta = params[0]
    generator = gate(theta, wires='target').generator()
    expected_generator = _QSC_R1_GENERATORS[gate]
    _qsc_r1_close(qp.matrix(generator), expected_generator)
    _qsc_r1_close(qp.matrix(generator, wire_order=['spectator', 'target']), np.kron(_QSC_R1_I, expected_generator))
    expected = expm(1j * theta * expected_generator)
    _qsc_r1_close(gate.compute_matrix(theta), expected)
    step = 1e-06
    derivative = (np.asarray(gate.compute_matrix(theta + step)) - np.asarray(gate.compute_matrix(theta - step))) / (2 * step)
    _qsc_r1_close(derivative, 1j * expected_generator @ expected)

@pytest.mark.parametrize('gate', [RZ, PhaseShift])
@pytest.mark.parametrize('broadcast', [False, True])
def test_qsc_r1_diagonal_eigenvalues_have_exact_complex_phases_s4_4(gate, broadcast):
    theta = np.array([-0.83, 0.37, 1.19]) if broadcast else 0.73
    expected_matrix = _qsc_r1_batched_ref(gate, (theta,))
    expected = np.diagonal(expected_matrix, axis1=-2, axis2=-1)
    _qsc_r1_close(gate.compute_eigvals(theta), expected)
    _qsc_r1_close(gate(theta, wires='target').eigvals(), expected)
    assert np.max(np.abs(expected.imag)) > 0.1

@pytest.mark.parametrize('gate', [RX, RY, RZ])
@pytest.mark.parametrize('sparse_format', ['csr', 'csc', 'coo', 'lil', 'dok', 'bsr', 'dia'])
def test_qsc_r1_every_standard_sparse_format_has_exact_entries_s4_5(gate, sparse_format):
    theta = 0.73
    expected = _qsc_r1_ref(gate, (theta,))
    for matrix in (gate.compute_sparse_matrix(theta, format=sparse_format), gate(theta, wires='target').sparse_matrix(format=sparse_format)):
        assert issparse(matrix)
        assert matrix.format == sparse_format
        _qsc_r1_close(matrix.toarray(), expected)

@pytest.mark.parametrize('gate', [RX, RY, RZ])
def test_qsc_r1_sparse_format_and_undefined_decomposition_contracts_s4_6(gate):
    with pytest.raises(ValueError):
        gate.compute_sparse_matrix(0.37, format='qsc_invalid_format')
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.37, wires=['target'])
    with pytest.raises(DecompositionUndefinedError):
        gate(0.37, wires='target').decomposition()

@pytest.mark.parametrize('gate,params', _QSC_R1_CASES)
@pytest.mark.parametrize('broadcast', [False, True])
def test_qsc_r1_adjoint_changes_gate_and_inverts_complex_action_s4_7(gate, params, broadcast):
    inputs = _qsc_r1_inputs(params, (1 << len(params)) - 1 if broadcast else 0)
    op = gate(*inputs, wires='target')
    reference = _qsc_r1_batched_ref(gate, inputs)
    expected = reference.conj().swapaxes(-1, -2)
    adjoint = op.adjoint()
    assert adjoint.wires == op.wires
    assert not np.allclose(reference, expected)
    _qsc_r1_close(adjoint.matrix(), expected)
    _qsc_r1_close(qp.adjoint(op, lazy=True).matrix(), expected)
    _qsc_r1_close(adjoint.adjoint().matrix(), reference)
    _qsc_r1_close(np.asarray(adjoint.matrix()) @ np.asarray(op.matrix()), np.broadcast_to(_QSC_R1_I, reference.shape))
    if gate in (Rot, U2, U3):
        assert not np.allclose(reference, reference.conj())
        assert not np.allclose(reference, reference.swapaxes(-1, -2))
        assert not np.allclose(expected, reference.conj())
        assert not np.allclose(expected, reference.swapaxes(-1, -2))

@pytest.mark.parametrize('gate,params', _QSC_R1_SINGLE_CASES)
@pytest.mark.parametrize('exponent', [-1.7, -1.0, 0.0, 0.5, 2.0])
def test_qsc_r1_fractional_negative_and_zero_powers_s4_8(gate, params, exponent):
    op = gate(*params, wires='target')
    powered = op.pow(exponent)
    assert len(powered) == 1
    assert powered[0].wires == op.wires
    expected = _qsc_r1_ref(gate, (params[0] * exponent,))
    _qsc_r1_close(powered[0].matrix(), expected)
    _qsc_r1_close(qp.pow(op, exponent, lazy=True).matrix(), expected)
    inverse = gate(params[0] * -exponent, wires='target').matrix()
    _qsc_r1_close(np.asarray(inverse) @ np.asarray(powered[0].matrix()), _QSC_R1_I)
_QSC_R1_SIMPLIFICATIONS = []
for _gate, _ in _QSC_R1_SINGLE_CASES:
    _period = 4 * np.pi if _gate in (RX, RY, RZ) else 2 * np.pi
    _QSC_R1_SIMPLIFICATIONS.extend([(_gate, (0.0,), qp.Identity, ()), (_gate, (_period,), qp.Identity, ()), (_gate, (_period / 2,), _gate, (_period / 2,)), (_gate, (-0.37,), _gate, (_period - 0.37,)), (_gate, (_period + 0.37,), _gate, (0.37,))])
_QSC_R1_SIMPLIFICATIONS.extend([(Rot, (0.0, 0.0, 0.0), qp.Identity, ()), (Rot, (np.pi / 2, 0.73, 7 * np.pi / 2), RX, (0.73,)), (Rot, (0.0, 0.73, 0.0), RY, (0.73,)), (Rot, (0.37, 0.0, 0.73), RZ, (1.1,)), (Rot, (np.pi, np.pi / 2, 0.0), qp.Hadamard, ()), (Rot, (0.37, 0.73, -0.91), Rot, (0.37, 0.73, 4 * np.pi - 0.91)), (U2, (0.0, 0.0), RY, (np.pi / 2,)), (U2, (3 * np.pi / 2, np.pi / 2), RX, (np.pi / 2,)), (U2, (np.pi / 2, 3 * np.pi / 2), RX, (3 * np.pi / 2,)), (U2, (-0.37, 2 * np.pi + 0.73), U2, (2 * np.pi - 0.37, 0.73)), (U3, (0.0, 0.0, 0.0), qp.Identity, ()), (U3, (0.0, 0.37, 0.0), PhaseShift, (0.37,)), (U3, (0.73, 3 * np.pi / 2, np.pi / 2), RX, (0.73,)), (U3, (0.73, 0.0, 0.0), RY, (0.73,)), (U3, (2 * np.pi, 0.0, 0.0), RY, (2 * np.pi,)), (U3, (0.0, 0.37, 0.73), U3, (0.0, 0.37, 0.73)), (U3, (-0.73, -0.37, 0.91), U3, (4 * np.pi - 0.73, 2 * np.pi - 0.37, 0.91))])

@pytest.mark.parametrize('gate,params,expected_gate,expected_params', _QSC_R1_SIMPLIFICATIONS)
def test_qsc_r1_simplification_branches_and_periods_s4_9(gate, params, expected_gate, expected_params):
    simplified = gate(*params, wires='target').simplify()
    assert isinstance(simplified, expected_gate)
    assert simplified.wires.tolist() == ['target']
    if expected_gate is qp.Identity:
        expected = _QSC_R1_I
    elif expected_gate is qp.Hadamard:
        expected = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    else:
        expected = _qsc_r1_ref(expected_gate, expected_params)
    _qsc_r1_close(simplified.matrix(), expected)
    _qsc_r1_same_action(simplified.matrix(), _qsc_r1_ref(gate, params))

@pytest.mark.parametrize('gate,params', _QSC_R1_CASES)
@pytest.mark.parametrize('at_zero', [False, True])
def test_qsc_r1_trainable_simplification_preserves_quantitative_gradients_s4_10(gate, params, at_zero):
    values = np.zeros(len(params)) if at_zero else np.array(params)
    trainable = qp.numpy.array(values, requires_grad=True)
    simplified = gate(*trainable, wires='target').simplify()
    assert isinstance(simplified, gate)
    _qsc_r1_close(simplified.matrix(), _qsc_r1_ref(gate, values))

    def expectation(arguments):
        unitary = gate(*arguments, wires='target').simplify().matrix()
        state = qp.math.dot(unitary, _QSC_R1_PSI)
        return qp.math.real(qp.math.dot(qp.math.conj(state), qp.math.dot(_QSC_R1_OBSERVABLE, state)))
    actual_gradient = qp.grad(expectation)(trainable)

    def reference_expectation(arguments):
        state = _qsc_r1_ref(gate, arguments) @ _QSC_R1_PSI
        return np.vdot(state, _QSC_R1_OBSERVABLE @ state).real
    step = 1e-06
    expected_gradient = []
    for index in range(len(values)):
        displacement = np.zeros(len(values))
        displacement[index] = step
        expected_gradient.append((reference_expectation(values + displacement) - reference_expectation(values - displacement)) / (2 * step))
    _qsc_r1_close(actual_gradient, expected_gradient)
    assert np.linalg.norm(expected_gradient) > 0.001

def test_qsc_r1_can_replace_and_complex_stack_last_contracts_s4_11():
    assert _can_replace(0.0, 0.0)
    assert _can_replace(np.array([0.37, 0.37]), 0.37)
    assert not _can_replace(np.array([0.37, 0.73]), 0.37)
    assert _can_replace(qp.numpy.array(0.0, requires_grad=False), 0.0)
    assert not _can_replace(qp.numpy.array(0.0, requires_grad=True), 0.0)
    columns = [np.array([0.37 + 0.73j, -0.91 + 0.19j]), np.array([-0.41 + 0.23j, 0.61 - 0.83j]), np.array([0.29 - 0.53j, -0.17 - 0.47j])]
    _qsc_r1_close(stack_last(columns), np.column_stack(columns))

@pytest.mark.parametrize('gate,params', [case for case in _QSC_R1_CASES if case[0] in (RX, RY, RZ, PhaseShift, Rot)])
@pytest.mark.parametrize('broadcast', [False, True])
def test_qsc_r1_single_qubit_rot_angles_reproduce_physical_action_s4_12(gate, params, broadcast):
    inputs = _qsc_r1_inputs(params, (1 << len(params)) - 1 if broadcast else 0)
    angles = gate(*inputs, wires='target').single_qubit_rot_angles()
    if gate is RX:
        half_pi = np.ones_like(inputs[0]) * np.pi / 2
        expected_angles = (half_pi, inputs[0], -half_pi)
    elif gate is RY:
        expected_angles = (0.0, inputs[0], 0.0)
    elif gate in (RZ, PhaseShift):
        expected_angles = (inputs[0], 0.0, 0.0)
    else:
        expected_angles = inputs
    for actual, expected in zip(angles, expected_angles, strict=True):
        _qsc_r1_close(actual, expected)
    reconstructed = np.asarray(Rot.compute_matrix(*angles))
    reference = _qsc_r1_batched_ref(gate, inputs)
    if broadcast:
        for actual, expected in zip(reconstructed, reference, strict=True):
            _qsc_r1_same_action(actual, expected)
    else:
        _qsc_r1_same_action(reconstructed, reference)
_QSC_R1_CONTROL_VALUES = [(1,), (0,), (1, 1), (0, 1), (1, 0), (0, 0)]

@pytest.mark.parametrize('gate,params', _QSC_R1_CASES)
@pytest.mark.parametrize('control_values', _QSC_R1_CONTROL_VALUES)
def test_qsc_r1_public_control_exact_phase_and_asymmetric_control_values_s4_13(gate, params, control_values):
    controls = [f'control-{index}' for index in range(len(control_values))]
    wires = controls + ['target']
    controlled = qp.ctrl(gate(*params, wires='target'), control=controls, control_values=list(control_values))
    expected = _qsc_r1_controlled_ref(_qsc_r1_ref(gate, params), control_values)
    _qsc_r1_close(qp.matrix(controlled, wire_order=wires), expected)
    _qsc_r1_close(qp.matrix(qp.adjoint(controlled), wire_order=wires), expected.conj().T)

@pytest.mark.parametrize('gate,params', [case for case in _QSC_R1_CASES if case[0] in (PhaseShift, Rot, U1, U2, U3)])
@pytest.mark.parametrize('broadcast', [False, True])
def test_qsc_r1_legacy_decompositions_scalar_and_broadcast_s4_14(gate, params, broadcast):
    inputs = _qsc_r1_inputs(params, (1 << len(params)) - 1 if broadcast else 0)
    reference = _qsc_r1_batched_ref(gate, inputs)
    decompositions = (gate.compute_decomposition(*inputs, wires=['target']), gate(*inputs, wires='target').decomposition())
    for operations in decompositions:
        actual = _qsc_r1_script_matrix(operations, ['target'])
        if gate is PhaseShift:
            _qsc_r1_close(actual, reference)
        elif broadcast:
            for matrix, expected in zip(actual, reference, strict=True):
                _qsc_r1_same_action(matrix, expected)
        else:
            _qsc_r1_same_action(actual, reference)
_QSC_R1_RULES = [('_rx_to_rot', RX, (0.37,)), ('_rx_to_rz_ry', RX, (0.37,)), ('_rx_to_ry_cliff', RX, (0.37,)), ('_rx_to_rz_cliff', RX, (0.37,)), ('_rx_to_ppr', RX, (0.37,)), ('_ry_to_rot', RY, (0.73,)), ('_ry_to_rz_rx', RY, (0.73,)), ('_ry_to_rx_cliff', RY, (0.73,)), ('_ry_to_rz_cliff', RY, (0.73,)), ('_ry_to_ppr', RY, (0.73,)), ('_rz_to_ps', RZ, (-0.91,)), ('_rz_to_rot', RZ, (-0.91,)), ('_rz_to_ry_rx', RZ, (-0.91,)), ('_rz_to_rx_cliff', RZ, (-0.91,)), ('_rz_to_ry_cliff', RZ, (-0.91,)), ('_rz_to_ppr', RZ, (-0.91,)), ('_phaseshift_to_rz_gp', PhaseShift, (0.61,)), ('_rot_to_rz_ry_rz', Rot, (0.37, 0.73, -1.11)), ('_u1_phaseshift', U1, (-0.47,)), ('_u2_phaseshift_rot', U2, (0.37, -0.91)), ('_u3_phaseshift_rot', U3, (0.73, 0.37, -1.11)), ('_adjoint_rot', Rot, (0.37, 0.73, -1.11)), ('_adjoint_u2', U2, (0.37, -0.91)), ('_adjoint_u3', U3, (0.73, 0.37, -1.11))]

@pytest.mark.parametrize('rule_name,gate,params', _QSC_R1_RULES)
def test_qsc_r1_registered_decomposition_semantics_and_resource_counts_s4_15(rule_name, gate, params):
    operations = _qsc_r1_queue(getattr(single, rule_name), params, ['target'])
    actual = _qsc_r1_script_matrix(operations, ['target'])
    expected = _qsc_r1_ref(gate, params)
    if rule_name.startswith('_adjoint_'):
        expected = expected.conj().T
        declared = {gate: 1}
    else:
        declared = getattr(single, rule_name + '_resources')()
    if any((isinstance(op, qp.GlobalPhase) for op in operations)):
        _qsc_r1_close(actual, expected)
    else:
        _qsc_r1_same_action(actual, expected)
    assert _qsc_r1_resource_counts(operations) == _qsc_r1_normalized_resources(declared)

@pytest.mark.parametrize('stem,gate,params', [('rx', RX, (0.37,)), ('ry', RY, (0.73,)), ('rz', RZ, (-0.91,)), ('rot', Rot, (0.37, 0.73, -1.11))])
@pytest.mark.parametrize('num_controls', [1, 2])
@pytest.mark.parametrize('work_wire_type', ['borrowed', 'zeroed'])
def test_qsc_r1_controlled_decomposition_branches_and_resources_s4_16(stem, gate, params, num_controls, work_wire_type):
    controls = [f'control-{index}' for index in range(num_controls)]
    wires = controls + ['target']
    operations = _qsc_r1_queue(getattr(single, f'_controlled_{stem}_decomp'), params, wires, control_wires=controls, work_wires=(), work_wire_type=work_wire_type)
    expected = _qsc_r1_controlled_ref(_qsc_r1_ref(gate, params), [1] * num_controls)
    _qsc_r1_close(_qsc_r1_script_matrix(operations, wires), expected)
    declared = getattr(single, f'_controlled_{stem}_resource')(num_control_wires=num_controls, num_work_wires=0, work_wire_type=work_wire_type)
    assert _qsc_r1_resource_counts(operations) == _qsc_r1_normalized_resources(declared)

@pytest.mark.parametrize('gate,params', [case for case in _QSC_R1_CASES if case[0] in (RX, RY, RZ, Rot, PhaseShift)])
@pytest.mark.parametrize('control_values', _QSC_R1_CONTROL_VALUES)
def test_qsc_r1_public_registered_control_keys_include_zero_controls_s4_17(gate, params, control_values):
    controls = [f'control-{index}' for index in range(len(control_values))]
    wires = controls + ['target']
    rules = qp.decomposition.list_decomps(f'C({gate.__name__})')
    assert rules
    expected = _qsc_r1_controlled_ref(_qsc_r1_ref(gate, params), control_values)
    for rule in rules:
        operations = _qsc_r1_queue(rule, params, wires, control_wires=controls, control_values=[bool(value) for value in control_values], work_wires=(), work_wire_type='borrowed')
        _qsc_r1_close(_qsc_r1_script_matrix(operations, wires), expected)

@pytest.mark.parametrize('num_wires', [1, 2, 3])
def test_qsc_r1_controlled_phase_pauli_expansion_exact_global_phase_s4_18(num_wires):
    theta = 0.73
    wires = [f'wire-{index}' for index in range(num_wires)]
    operations = _qsc_r1_queue(single._cphase_to_ppr, (theta,), wires)
    expected = np.eye(2 ** num_wires, dtype=complex)
    expected[-1, -1] = np.exp(1j * theta)
    _qsc_r1_close(_qsc_r1_script_matrix(operations, wires), expected)
    rotations = [op for op in operations if isinstance(op, qp.PauliRot)]
    expected_subsets = {subset for size in range(1, num_wires + 1) for subset in combinations(wires, size)}
    assert {tuple(op.wires) for op in rotations} == expected_subsets
    assert Counter((len(op.wires) for op in rotations)) == Counter({size: comb(num_wires, size) for size in range(1, num_wires + 1)})
    declared = single._cphase_to_ppr_resource(num_control_wires=num_wires - 1)
    assert _qsc_r1_resource_counts(operations) == _qsc_r1_normalized_resources(declared)

def test_qsc_r1_phase_rich_asymmetric_two_qubit_circuit_s4_19():
    wires = ['left', 'right']
    with qp.queuing.AnnotatedQueue() as queue:
        RX(0.37, wires='left')
        U3(0.73, -0.41, 0.29, wires='right')
        qp.ctrl(Rot(0.19, -0.83, 0.61, wires='right'), control='left')
        PhaseShift(-0.47, wires='left')
        RY(0.53, wires='right')
    operations = qp.tape.QuantumScript.from_queue(queue).operations
    actual = _qsc_r1_script_matrix(operations, wires)
    expected = np.kron(_QSC_R1_I, _qsc_r1_ref(RY, (0.53,))) @ np.kron(_qsc_r1_ref(PhaseShift, (-0.47,)), _QSC_R1_I) @ _qsc_r1_controlled_ref(_qsc_r1_ref(Rot, (0.19, -0.83, 0.61)), (1,)) @ np.kron(_QSC_R1_I, _qsc_r1_ref(U3, (0.73, -0.41, 0.29))) @ np.kron(_qsc_r1_ref(RX, (0.37,)), _QSC_R1_I)
    _qsc_r1_same_action(actual, expected)
    psi = np.array([0.19 + 0.17j, -0.37 + 0.23j, 0.41 - 0.29j, 0.31 + 0.53j])
    psi /= np.linalg.norm(psi)
    result, reference = (actual @ psi, expected @ psi)
    _qsc_r1_close(np.outer(result, result.conj()), np.outer(reference, reference.conj()))
    for observable in (np.kron(_QSC_R1_I, _QSC_R1_Y), np.kron(_QSC_R1_X, _QSC_R1_Y), np.kron(_QSC_R1_Y, _QSC_R1_Y)):
        _qsc_r1_close(np.vdot(result, observable @ result), np.vdot(reference, observable @ reference))
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    _qsc_r1_close(actual @ rho @ actual.conj().T, expected @ rho @ expected.conj().T)

@pytest.mark.parametrize('gate,params', _QSC_R1_CASES)
def test_qsc_r1_invalid_wire_counts_and_parameter_rank_s4_20(gate, params):
    with pytest.raises(ValueError, match='[Ww]ires'):
        gate(*params, wires=['left', 'right'])
    malformed = (np.ones((2, 2)),) + params[1:]
    with pytest.raises(ValueError, match='dimensions|ndim'):
        op = gate(*malformed, wires='target')
        _ = op.batch_size

@pytest.mark.parametrize('gate,params', _QSC_R1_CASES[5:])
def test_qsc_r1_incompatible_broadcast_lengths_s4_21(gate, params):
    malformed = (np.array([0.37, 0.73]), np.array([0.19, 0.41, 0.83])) + params[2:]
    with pytest.raises(ValueError, match='[Bb]roadcast'):
        op = gate(*malformed, wires='target')
        _ = op.batch_size

def test_qsc_r1_phase_shift_label_contract_s4_22():
    op = PhaseShift(0.37, wires='target')
    assert op.label() == 'Rϕ'
    assert op.label(decimals=2) == 'Rϕ\n(0.37)'
    assert op.label(base_label='phase') == 'phase'
    assert op.label(decimals=2, base_label='phase') == 'phase\n(0.37)'
    _qsc_r1_close(op.matrix(), np.diag([1, np.exp(0.37j)]))

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import issparse
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, U2, U3, DecompositionUndefinedError

@pytest.mark.parametrize('gate', [RX, RY], ids=['RX', 'RY'])
def test_qsc_r2_rotation_dense_sparse_broadcast_and_boundaries_s5_1(gate):
    pauli = np.array([[0, 1], [1, 0]], dtype=complex) if gate is RX else np.array([[0, -1j], [1j, 0]], dtype=complex)
    angles = np.array([0.0, 0.37, -0.73, np.pi, 2 * np.pi, 4 * np.pi])
    reference = np.stack([expm(-0.5j * angle * pauli) for angle in angles])
    matrices = gate.compute_matrix(angles)
    assert matrices.shape == (len(angles), 2, 2)
    np.testing.assert_allclose(matrices, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(matrices[0], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(matrices[4], -np.eye(2), atol=1e-12)
    np.testing.assert_allclose(matrices[5], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(matrices.conj().swapaxes(-1, -2) @ matrices, np.broadcast_to(np.eye(2), matrices.shape), rtol=1e-12, atol=1e-12)
    generator = qp.matrix(gate(0.37, wires='target').generator())
    np.testing.assert_allclose(generator, -0.5 * pauli, rtol=0, atol=1e-14)
    for angle, expected in zip(angles, reference):
        np.testing.assert_allclose(gate.compute_matrix(angle), expected, rtol=1e-12, atol=1e-12)
        adjoint = qp.matrix(gate(angle, wires='target').adjoint())
        np.testing.assert_allclose(adjoint, expected.conj().T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(adjoint @ expected, np.eye(2), rtol=1e-12, atol=1e-12)
        for sparse_format in ('csr', 'csc', 'coo'):
            sparse = gate.compute_sparse_matrix(angle, format=sparse_format)
            assert issparse(sparse)
            assert sparse.format == sparse_format
            np.testing.assert_allclose(sparse.toarray(), expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.37, wires='target')

@pytest.mark.parametrize('gate', [RX, RY], ids=['RX', 'RY'])
@pytest.mark.parametrize('dtype_name', ['float32', 'float64'])
@pytest.mark.parametrize('theta_value', [pytest.param(0.37, id='scalar'), pytest.param(np.array([-0.73]), id='singleton-batch'), pytest.param(np.array([0.37, -0.73, 2 * np.pi + 0.19]), id='batch')])
def test_qsc_r2_rotation_tensorflow_matrix_and_gradient_s5_2(gate, dtype_name, theta_value):
    tf = pytest.importorskip('tensorflow')
    values = np.asarray(theta_value, dtype=np.dtype(dtype_name))
    theta = tf.Variable(values, dtype=tf.as_dtype(dtype_name))
    pauli = np.array([[0, 1], [1, 0]], dtype=complex) if gate is RX else np.array([[0, -1j], [1j, 0]], dtype=complex)
    weights = np.array([[0.27 + 0.31j, -0.43 + 0.59j], [0.67 - 0.23j, -0.71 - 0.47j]])
    with tf.GradientTape() as tape:
        matrix = gate.compute_matrix(theta)
        coefficients = tf.constant(weights, dtype=matrix.dtype)
        loss = tf.math.real(tf.reduce_sum(tf.math.conj(coefficients) * matrix))
    gradient = tape.gradient(loss, theta)
    reference = np.stack([expm(-0.5j * float(angle) * pauli) for angle in values.ravel()]).reshape(values.shape + (2, 2))
    derivative = -0.5j * (pauli @ reference)
    expected_gradient = np.real(np.sum(np.conj(weights) * derivative, axis=(-2, -1)))
    assert qp.math.get_interface(matrix) == 'tensorflow'
    assert matrix.dtype.is_complex
    assert tuple(matrix.shape) == reference.shape
    np.testing.assert_allclose(matrix.numpy(), reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(matrix.numpy(), gate.compute_matrix(values), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(loss.numpy(), np.real(np.sum(np.conj(weights) * reference)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(gradient.numpy(), expected_gradient, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(matrix.numpy().conj().swapaxes(-1, -2) @ matrix.numpy(), np.broadcast_to(np.eye(2), reference.shape), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('phi,delta', [pytest.param(0.0, 0.0, id='zero-phases'), pytest.param(0.37, -0.73, id='scalar'), pytest.param(np.array([0.37, -1.13, 2.19]), -0.73, id='broadcast-phi'), pytest.param(0.37, np.array([-0.73, 0.41, 1.27]), id='broadcast-delta'), pytest.param(np.array([0.37, -1.13, 2.19]), np.array([-0.73, 0.41, 1.27]), id='paired-batch')])
def test_qsc_r2_u2_numpy_analytic_decomposition_adjoint_and_state_action_s5_3(phi, delta):
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    middle = expm(-0.25j * np.pi * pauli_y)
    phi_b, delta_b = np.broadcast_arrays(phi, delta)
    reference = np.stack([np.diag([1, np.exp(1j * p)]) @ middle @ np.diag([1, np.exp(1j * d)]) for p, d in zip(phi_b.ravel(), delta_b.ravel())]).reshape(phi_b.shape + (2, 2))
    op = U2(phi, delta, wires='target')
    matrix = U2.compute_matrix(phi, delta)
    assert matrix.shape == reference.shape
    np.testing.assert_allclose(matrix, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qp.matrix(op), reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U3.compute_matrix(np.pi / 2, phi, delta), reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(matrix), np.exp(1j * (phi_b + delta_b)), rtol=1e-12, atol=1e-12)
    for shifted_phi, shifted_delta in ((np.asarray(phi) + 2 * np.pi, delta), (phi, np.asarray(delta) - 2 * np.pi)):
        np.testing.assert_allclose(U2.compute_matrix(shifted_phi, shifted_delta), reference, rtol=1e-12, atol=1e-12)
    inverse = qp.matrix(op.adjoint())
    np.testing.assert_allclose(inverse, reference.conj().swapaxes(-1, -2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inverse @ matrix, np.broadcast_to(np.eye(2), reference.shape), rtol=1e-12, atol=1e-12)
    decomposed = np.eye(2, dtype=complex)
    for factor in op.decomposition():
        assert tuple(factor.wires) == ('target',)
        decomposed = qp.matrix(factor) @ decomposed
    reference_adjoint = reference.conj().swapaxes(-1, -2)
    overlap = np.abs(np.trace(reference_adjoint @ decomposed, axis1=-2, axis2=-1)) / 2
    np.testing.assert_allclose(overlap, np.ones(phi_b.shape), atol=1e-12)
    for pauli in (np.array([[0, 1], [1, 0]], dtype=complex), pauli_y, np.diag([1, -1])):
        np.testing.assert_allclose(decomposed.conj().swapaxes(-1, -2) @ pauli @ decomposed, reference_adjoint @ pauli @ reference, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    for state in (rho, np.outer(psi, psi.conj())):
        evolved = matrix @ state @ matrix.conj().swapaxes(-1, -2)
        expected = reference @ state @ reference_adjoint
        np.testing.assert_allclose(evolved, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.trace(evolved @ pauli_y, axis1=-2, axis2=-1), np.trace(expected @ pauli_y, axis1=-2, axis2=-1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inverse @ evolved @ inverse.conj().swapaxes(-1, -2), np.broadcast_to(state, reference.shape), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('dtype_name', ['float32', 'float64'])
@pytest.mark.parametrize('phi_value,delta_value,tensor_parameters', [pytest.param(0.37, -0.73, 'both', id='both-tensor-scalars'), pytest.param(np.array([0.37, -1.13, 2.19]), np.array([-0.73, 0.41, 1.27]), 'both', id='both-tensor-batches'), pytest.param(np.array([0.37, -1.13, 2.19]), -0.73, 'both', id='tensor-batch-scalar'), pytest.param(0.37, np.array([-0.73, 0.41, 1.27]), 'both', id='tensor-scalar-batch'), pytest.param(np.array([0.37, -1.13, 2.19]), -0.73, 'phi', id='tensor-phi-python-delta'), pytest.param(0.37, np.array([-0.73, 0.41, 1.27]), 'delta', id='python-phi-tensor-delta'), pytest.param(0.37, np.array([-0.73, 0.41, 1.27]), 'phi', id='tensor-phi-numpy-delta'), pytest.param(np.array([0.37, -1.13, 2.19]), -0.73, 'delta', id='numpy-phi-tensor-delta')])
def test_qsc_r2_u2_tensorflow_casts_mixed_inputs_and_broadcasts_s5_4(dtype_name, phi_value, delta_value, tensor_parameters):
    tf = pytest.importorskip('tensorflow')
    dtype = tf.as_dtype(dtype_name)
    phi_np = np.asarray(phi_value, dtype=np.dtype(dtype_name))
    delta_np = np.asarray(delta_value, dtype=np.dtype(dtype_name))
    phi = tf.convert_to_tensor(phi_np, dtype=dtype) if tensor_parameters in ('both', 'phi') else phi_np.item() if phi_np.ndim == 0 else phi_np
    delta = tf.convert_to_tensor(delta_np, dtype=dtype) if tensor_parameters in ('both', 'delta') else delta_np.item() if delta_np.ndim == 0 else delta_np
    matrix = U2.compute_matrix(phi, delta)
    phi_b, delta_b = np.broadcast_arrays(phi_np.astype(np.float64), delta_np.astype(np.float64))
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    middle = expm(-0.25j * np.pi * pauli_y)
    reference = np.stack([np.diag([1, np.exp(1j * p)]) @ middle @ np.diag([1, np.exp(1j * d)]) for p, d in zip(phi_b.ravel(), delta_b.ravel())]).reshape(phi_b.shape + (2, 2))
    assert qp.math.get_interface(matrix) == 'tensorflow'
    assert matrix.dtype.is_complex
    assert tuple(matrix.shape) == reference.shape
    actual = matrix.numpy()
    np.testing.assert_allclose(actual, reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual, U2.compute_matrix(phi_np, delta_np), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().swapaxes(-1, -2) @ actual, np.broadcast_to(np.eye(2), reference.shape), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.det(actual), np.exp(1j * (phi_b + delta_b)), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('phi_value,delta_value', [pytest.param(0.37, -0.73, id='scalar'), pytest.param(np.array([0.37, -1.13, 2.19]), -0.73, id='broadcast-phi'), pytest.param(0.37, np.array([-0.73, 0.41, 1.27]), id='broadcast-delta'), pytest.param(np.array([0.37, -1.13, 2.19]), np.array([-0.73, 0.41, 1.27]), id='paired-batch')])
def test_qsc_r2_u2_tensorflow_gradients_preserve_cast_and_broadcast_dependencies_s5_5(phi_value, delta_value):
    tf = pytest.importorskip('tensorflow')
    phi = tf.Variable(phi_value, dtype=tf.float64)
    delta = tf.Variable(delta_value, dtype=tf.float64)
    weights = np.array([[0.27 + 0.31j, -0.43 + 0.59j], [0.67 - 0.23j, -0.71 - 0.47j]])
    with tf.GradientTape() as tape:
        matrix = U2.compute_matrix(phi, delta)
        coefficients = tf.constant(weights, dtype=matrix.dtype)
        loss = tf.math.real(tf.reduce_sum(tf.math.conj(coefficients) * matrix))
    gradients = tape.gradient(loss, (phi, delta))
    phi_b, delta_b = np.broadcast_arrays(phi_value, delta_value)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    middle = expm(-0.25j * np.pi * pauli_y)
    reference = np.stack([np.diag([1, np.exp(1j * p)]) @ middle @ np.diag([1, np.exp(1j * d)]) for p, d in zip(phi_b.ravel(), delta_b.ravel())]).reshape(phi_b.shape + (2, 2))
    projector = np.diag([0.0, 1.0])
    derivatives = (1j * (projector @ reference), 1j * (reference @ projector))
    np.testing.assert_allclose(matrix.numpy(), reference, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(loss.numpy(), np.real(np.sum(np.conj(weights) * reference)), rtol=1e-10, atol=1e-11)
    for gradient, derivative, parameter in zip(gradients, derivatives, (phi_value, delta_value)):
        expected_gradient = np.real(np.sum(np.conj(weights) * derivative, axis=(-2, -1)))
        if np.ndim(parameter) == 0:
            expected_gradient = np.sum(expected_gradient)
        assert tuple(gradient.shape) == np.shape(parameter)
        np.testing.assert_allclose(gradient.numpy(), expected_gradient, rtol=1e-10, atol=1e-11)

def test_qsc_r2_u2_tensorflow_graph_dynamic_batch_matches_analytic_matrix_s5_6():
    tf = pytest.importorskip('tensorflow')
    compiled_matrix = tf.function(U2.compute_matrix, input_signature=[tf.TensorSpec(shape=(None,), dtype=tf.float64), tf.TensorSpec(shape=(), dtype=tf.float64)], autograph=False)
    delta = -0.73
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    middle = expm(-0.25j * np.pi * pauli_y)
    right_phase = np.diag([1, np.exp(1j * delta)])
    for phi in (np.array([0.37]), np.array([0.37, -1.13, 2.19])):
        result = compiled_matrix(tf.constant(phi, dtype=tf.float64), tf.constant(delta, dtype=tf.float64))
        reference = np.stack([np.diag([1, np.exp(1j * p)]) @ middle @ right_phase for p in phi])
        assert tuple(result.shape) == (len(phi), 2, 2)
        np.testing.assert_allclose(result.numpy(), reference, rtol=1e-10, atol=1e-11)
