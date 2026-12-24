# === Segment 0 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot, U3
from scipy.linalg import expm

def _exponential_reference(gate, angles):
    """Independent oracle using products of elementary matrix exponentials."""
    angles = np.broadcast_arrays(*(np.asarray(angle, dtype=np.float64) for angle in angles))
    result = np.empty(angles[0].shape + (2, 2), dtype=np.complex128)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    pauli_z = np.diag([1.0, -1.0])
    projector_one = np.diag([0.0, 1.0])
    for index in np.ndindex(angles[0].shape):
        first, second, third = (float(angle[index]) for angle in angles)
        if gate is Rot:
            result[index] = expm(-0.5j * third * pauli_z) @ expm(-0.5j * second * pauli_y) @ expm(-0.5j * first * pauli_z)
        else:
            result[index] = expm(1j * second * projector_one) @ expm(-0.5j * first * pauli_y) @ expm(1j * third * projector_one)
    return result

def _matrix_score(matrix):
    """Real functional sensitive to both real and imaginary matrix entries."""
    return qml.math.real(matrix[..., 0, 0]) + 0.37 * qml.math.imag(matrix[..., 1, 0]) - 0.23 * qml.math.real(matrix[..., 0, 1]) + 0.11 * qml.math.imag(matrix[..., 1, 1])

@pytest.mark.parametrize('gate', [Rot, U3], ids=['Rot', 'U3'])
@pytest.mark.parametrize('angles', [pytest.param((0.0, 0.0, 0.0), id='identity'), pytest.param((0.371, -1.123, 2.047), id='generic'), pytest.param((2 * np.pi, -np.pi, 5 * np.pi / 2), id='nontrivial-global-phase'), pytest.param((np.array([-0.72, 0.21, 2.5]), -0.91, 0.37), id='broadcast-first'), pytest.param((0.31, np.array([-1.23, 0.0, 0.89]), -0.57), id='broadcast-second'), pytest.param((0.31, -0.76, np.array([0.0, 0.52, -2.13])), id='broadcast-third'), pytest.param((np.array([-0.31, 0.52, 1.73]), np.array([0.82, -1.24, 0.0]), np.array([1.19, 0.23, -0.91])), id='all-batched'), pytest.param((np.array([[-0.31], [0.72]]), np.array([[0.12, 1.37, -2.03]]), np.array([[0.44], [-1.21]])), id='multidimensional-broadcast')])
def test_compute_matrix_matches_exponentials_and_quantum_invariants_s0_1(gate, angles):
    actual = np.asarray(gate.compute_matrix(*angles))
    expected = _exponential_reference(gate, angles)
    assert actual.shape == expected.shape
    assert np.iscomplexobj(actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    identity = np.broadcast_to(np.eye(2), actual.shape)
    np.testing.assert_allclose(np.swapaxes(actual.conj(), -1, -2) @ actual, identity, rtol=1e-12, atol=1e-12)
    determinant = 1.0 if gate is Rot else np.exp(1j * (np.asarray(angles[1]) + np.asarray(angles[2])))
    np.testing.assert_allclose(np.linalg.det(actual), np.broadcast_to(determinant, actual.shape[:-2]), rtol=1e-12, atol=1e-12)
    state = np.array([0.37 + 0.19j, -0.28 + 0.79j])
    state /= np.linalg.norm(state)
    transformed = actual @ state
    np.testing.assert_allclose(np.sum(np.abs(transformed) ** 2, axis=-1), np.ones(actual.shape[:-2]), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('gate', [Rot, U3], ids=['Rot', 'U3'])
@pytest.mark.parametrize('angles', [(np.array([0.1, 0.2]), np.array([0.3, 0.4, 0.5]), 0.6), (0.1, np.array([0.2, 0.3]), np.array([0.4, 0.5, 0.6])), (np.array([0.1, 0.2]), 0.3, np.array([0.4, 0.5, 0.6]))], ids=['first-second', 'second-third', 'first-third'])
def test_compute_matrix_rejects_incompatible_broadcast_shapes_s0_2(gate, angles):
    with pytest.raises(ValueError, match='broadcast|shape'):
        gate.compute_matrix(*angles)

@pytest.mark.parametrize('gate', [Rot, U3], ids=['Rot', 'U3'])
def test_matrix_embedding_preserves_entangled_state_spectator_density_matrix_s0_3(gate):
    angles = (0.43, -0.79, 1.17)
    local_matrix = _exponential_reference(gate, angles)
    operation = gate(*angles, wires='active')
    expanded = np.asarray(operation.matrix(wire_order=['spectator', 'active']))
    np.testing.assert_allclose(expanded, np.kron(np.eye(2), local_matrix), rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    amplitudes = state.reshape(2, 2)
    assert np.linalg.matrix_rank(amplitudes) == 2
    transformed = expanded @ state
    np.testing.assert_allclose(transformed, (amplitudes @ local_matrix.T).reshape(4), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(transformed, transformed), 1.0, atol=1e-12)
    transformed_amplitudes = transformed.reshape(2, 2)
    np.testing.assert_allclose(transformed_amplitudes @ transformed_amplitudes.conj().T, amplitudes @ amplitudes.conj().T, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('gate', [Rot, U3], ids=['Rot', 'U3'])
@pytest.mark.parametrize('trainable_index', [0, 1, 2])
def test_compute_matrix_mixed_autograd_inputs_preserve_values_and_gradients_s0_4(gate, trainable_index):
    angles = [0.37, -0.82, 1.19]
    variable = pnp.array(angles[trainable_index], requires_grad=True)
    arguments = angles.copy()
    arguments[trainable_index] = variable
    matrix = gate.compute_matrix(*arguments)
    assert qml.math.get_interface(matrix) == 'autograd'
    np.testing.assert_allclose(matrix, _exponential_reference(gate, angles), rtol=1e-12, atol=1e-12)

    def cost(value):
        parameters = angles.copy()
        parameters[trainable_index] = value
        return _matrix_score(gate.compute_matrix(*parameters))
    step = 1e-06
    plus, minus = (angles.copy(), angles.copy())
    plus[trainable_index] += step
    minus[trainable_index] -= step
    expected_gradient = (_matrix_score(_exponential_reference(gate, plus)) - _matrix_score(_exponential_reference(gate, minus))) / (2 * step)
    np.testing.assert_allclose(qml.grad(cost)(variable), expected_gradient, rtol=1e-07, atol=2e-09)

@pytest.mark.parametrize('gate', [Rot, U3], ids=['Rot', 'U3'])
@pytest.mark.parametrize('tensor_index', [0, 1, 2])
def test_compute_matrix_tensorflow_casting_broadcasting_and_gradients_s0_5(gate, tensor_index):
    tf = pytest.importorskip('tensorflow')
    angles = list(np.array([0.37, -0.82, 1.19], dtype=np.float64))
    values = np.array([angles[tensor_index] - 0.2, angles[tensor_index], angles[tensor_index] + 0.4])
    variable = tf.Variable(values, dtype=tf.float64)
    arguments = angles.copy()
    arguments[tensor_index] = variable
    with tf.GradientTape() as tape:
        matrix = gate.compute_matrix(*arguments)
        loss = tf.reduce_sum(_matrix_score(matrix))
    gradient = tape.gradient(loss, variable)
    reference_arguments = angles.copy()
    reference_arguments[tensor_index] = values
    expected = _exponential_reference(gate, reference_arguments)
    assert qml.math.get_interface(matrix) == 'tensorflow'
    assert matrix.dtype == tf.complex128
    assert tuple(matrix.shape) == expected.shape
    np.testing.assert_allclose(matrix.numpy(), expected, rtol=1e-12, atol=1e-12)
    step = 1e-06
    plus, minus = (reference_arguments.copy(), reference_arguments.copy())
    plus[tensor_index] = values + step
    minus[tensor_index] = values - step
    expected_gradient = (_matrix_score(_exponential_reference(gate, plus)) - _matrix_score(_exponential_reference(gate, minus))) / (2 * step)
    np.testing.assert_allclose(gradient.numpy(), expected_gradient, rtol=1e-07, atol=2e-09)

@pytest.mark.parametrize('angles, expected_type, expected_parameters', [pytest.param((0.0, 0.0, 0.0), qml.Identity, (), id='identity'), pytest.param((4 * np.pi, -2 * np.pi, 2 * np.pi), qml.Identity, (), id='identity-after-wrapping'), pytest.param((0.0, 0.43, 0.0), qml.PhaseShift, (0.43,), id='phase-shift'), pytest.param((-4 * np.pi, 0.43 - 2 * np.pi, 2 * np.pi), qml.PhaseShift, (0.43,), id='wrapped-phase-shift'), pytest.param((0.73, 3 * np.pi / 2, np.pi / 2), qml.RX, (0.73,), id='rx'), pytest.param((0.73 + 4 * np.pi, -np.pi / 2, 5 * np.pi / 2), qml.RX, (0.73,), id='wrapped-rx'), pytest.param((0.73, 0.0, 0.0), qml.RY, (0.73,), id='ry'), pytest.param((-0.73, 2 * np.pi, -2 * np.pi), qml.RY, (4 * np.pi - 0.73,), id='wrapped-ry'), pytest.param((2 * np.pi, 0.0, 0.0), qml.RY, (2 * np.pi,), id='retain-minus-identity-global-phase'), pytest.param((0.0, 0.0, 0.47), U3, (0.0, 0.0, 0.47), id='delta-only'), pytest.param((0.0, 0.37, 0.47), U3, (0.0, 0.37, 0.47), id='zero-theta-two-phases'), pytest.param((0.0, 3 * np.pi / 2, np.pi / 2), U3, (0.0, 3 * np.pi / 2, np.pi / 2), id='rx-pattern-excludes-zero-theta'), pytest.param((0.73, 0.0, np.pi / 2), U3, (0.73, 0.0, np.pi / 2), id='rx-pattern-wrong-phi'), pytest.param((0.73, 0.37, 0.0), U3, (0.73, 0.37, 0.0), id='ry-pattern-nonzero-phi'), pytest.param((-0.73, -0.37, 4 * np.pi + 0.47), U3, (4 * np.pi - 0.73, 2 * np.pi - 0.37, 0.47), id='generic-wrapped-parameters')])
def test_u3_simplify_selects_exact_gate_and_preserves_full_matrix_s0_6(angles, expected_type, expected_parameters):
    original = U3(*angles, wires='logical', id='source')
    simplified = original.simplify()
    assert type(simplified) is expected_type
    assert simplified.wires == original.wires
    assert len(simplified.parameters) == len(expected_parameters)
    if expected_parameters:
        np.testing.assert_allclose(simplified.parameters, expected_parameters, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(simplified.matrix(), _exponential_reference(U3, angles), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(original.parameters, angles, rtol=0, atol=0)
    assert original.id == 'source'

def test_u3_simplify_wraps_batched_parameters_elementwise_without_mutation_s0_7():
    angles = (np.array([0.41, -0.72, 4 * np.pi + 0.93]), np.array([0.0, -0.33, 2 * np.pi + 0.2]), np.array([0.8, 0.27, -0.55]))
    saved = tuple((angle.copy() for angle in angles))
    operation = U3(*angles, wires='batched')
    simplified = operation.simplify()
    assert type(simplified) is U3
    assert simplified.wires == operation.wires
    assert simplified.batch_size == 3
    for parameter, original, snapshot, period in zip(simplified.parameters, angles, saved, (4 * np.pi, 2 * np.pi, 2 * np.pi)):
        np.testing.assert_allclose(parameter, np.mod(snapshot, period), atol=1e-12)
        assert np.all(parameter >= 0)
        assert np.all(parameter < period)
        np.testing.assert_array_equal(original, snapshot)
    np.testing.assert_allclose(simplified.matrix(), _exponential_reference(U3, saved), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('angles', [(0.0, 0.0, 0.0), (0.0, 0.43, 0.0), (0.73, 0.0, 0.0), (0.73, 3 * np.pi / 2, np.pi / 2)], ids=['identity-pattern', 'phase-pattern', 'ry-pattern', 'rx-pattern'])
def test_u3_simplify_retains_trainable_parameters_and_their_gradients_s0_8(angles):
    variables = pnp.array(angles, requires_grad=True)
    simplified = U3(*variables, wires='trainable').simplify()
    assert type(simplified) is U3
    assert list(simplified.wires) == ['trainable']
    assert len(simplified.parameters) == 3
    assert all((qml.math.requires_grad(parameter) for parameter in simplified.parameters))
    np.testing.assert_allclose(np.asarray(simplified.parameters, dtype=float), np.mod(np.asarray(angles), [4 * np.pi, 2 * np.pi, 2 * np.pi]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(simplified.matrix(), _exponential_reference(U3, angles), rtol=1e-12, atol=1e-12)

    def cost(parameters):
        operation = U3(parameters[0], parameters[1], parameters[2], wires='trainable')
        return _matrix_score(operation.simplify().matrix())
    step = 1e-06
    expected_gradient = np.empty(3)
    for index in range(3):
        plus = np.array(angles, dtype=float)
        minus = np.array(angles, dtype=float)
        plus[index] += step
        minus[index] -= step
        expected_gradient[index] = (_matrix_score(_exponential_reference(U3, plus)) - _matrix_score(_exponential_reference(U3, minus))) / (2 * step)
    np.testing.assert_allclose(qml.grad(cost)(variables), expected_gradient, rtol=1e-07, atol=2e-09)

# === Segment 1 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot, RZ, U1

@pytest.mark.parametrize('angles, expected_type, expected_parameters', [((0.0, 0.0, 0.0), qml.Identity, ()), ((4 * np.pi, -8 * np.pi, 12 * np.pi), qml.Identity, ()), ((np.pi / 2, 0.731, -np.pi / 2), qml.RX, (0.731,)), ((np.pi / 2, -0.731, 7 * np.pi / 2), qml.RX, (4 * np.pi - 0.731,)), ((0.0, 0.913, 0.0), qml.RY, (0.913,)), ((4 * np.pi, -0.913, -4 * np.pi), qml.RY, (4 * np.pi - 0.913,)), ((0.37, 0.0, 0.81), qml.RZ, (1.18,)), ((3 * np.pi, 4 * np.pi, 3 * np.pi), qml.RZ, (2 * np.pi,)), ((np.pi, np.pi / 2, 0.0), qml.Hadamard, ()), ((5 * np.pi, 9 * np.pi / 2, -4 * np.pi), qml.Hadamard, ()), ((-0.37, 0.82, 13.1), Rot, tuple(np.mod([-0.37, 0.82, 13.1], 4 * np.pi))), ((np.pi / 2, 0.82, 0.43), Rot, (np.pi / 2, 0.82, 0.43)), ((np.pi, 0.82, 0.0), Rot, (np.pi, 0.82, 0.0)), ((np.pi, np.pi / 2, 0.43), Rot, (np.pi, np.pi / 2, 0.43))])
def test_rot_simplify_branch_structure_parameters_and_physical_action_s1_1(angles, expected_type, expected_parameters):
    original = Rot(*angles, wires='logical')
    simplified = original.simplify()
    assert type(simplified) is expected_type
    assert simplified.wires == qml.wires.Wires(['logical'])
    assert len(simplified.data) == len(expected_parameters)
    for actual, expected in zip(simplified.data, expected_parameters):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    original_matrix = np.asarray(original.matrix())
    simplified_matrix = np.asarray(simplified.matrix())
    relative = simplified_matrix.conj().T @ original_matrix
    phase = np.trace(relative) / 2
    np.testing.assert_allclose(abs(phase), 1.0, atol=1e-12)
    np.testing.assert_allclose(relative, phase * np.eye(2), atol=1e-12)
    state = np.array([1 + 2j, -3 + 0.5j])
    state /= np.linalg.norm(state)
    original_state = original_matrix @ state
    simplified_state = simplified_matrix @ state
    np.testing.assert_allclose(np.outer(original_state, original_state.conj()), np.outer(simplified_state, simplified_state.conj()), atol=1e-12)
    np.testing.assert_allclose(original.data, angles, atol=0, rtol=0)

def test_rot_simplify_preserves_trainable_special_angles_and_jacobian_s1_2():
    angles = pnp.array([np.pi, np.pi / 2, 0.0], requires_grad=True)
    simplified = Rot(*angles, wires=0).simplify()
    assert type(simplified) is Rot
    np.testing.assert_allclose(simplified.data, angles, atol=1e-12)

    def simplified_response(parameters):
        matrix = Rot(*parameters, wires=0).simplify().matrix()
        return qml.math.real(matrix[0, 0])
    derivative = qml.grad(simplified_response)(angles)
    phi, theta, omega = np.asarray(angles)
    expected = np.array([-0.5 * np.cos(theta / 2) * np.sin((phi + omega) / 2), -0.5 * np.sin(theta / 2) * np.cos((phi + omega) / 2), -0.5 * np.cos(theta / 2) * np.sin((phi + omega) / 2)])
    np.testing.assert_allclose(derivative, expected, atol=1e-12)

@pytest.mark.parametrize('gate', [RZ, U1])
@pytest.mark.parametrize('batched', [False, True])
def test_diagonal_rotation_autograd_derivative_s1_3(gate, batched):
    values = np.array([-0.73, 0.21, 1.17]) if batched else np.array(0.37)
    angles = pnp.array(values, requires_grad=True)

    def response(parameter):
        matrix = gate.compute_matrix(parameter)
        return qml.math.sum(qml.math.real(matrix[..., 1, 1]))
    derivative = qml.grad(response)(angles)
    expected = -0.5 * np.sin(values / 2) if gate is RZ else -np.sin(values)
    np.testing.assert_allclose(derivative, expected, atol=1e-12, rtol=1e-12)

def test_rz_u1_relative_global_phase_on_entangled_complex_state_s1_4():
    state = np.array([1 + 2j, -0.3j, 0.7 - 0.2j, -1.1 + 0.4j])
    state /= np.linalg.norm(state)
    angle = -0.817
    rz = qml.matrix(RZ(angle, wires='target'), wire_order=['target', 'other'])
    u1 = qml.matrix(U1(angle, wires='target'), wire_order=['target', 'other'])
    rz_state = rz @ state
    u1_state = u1 @ state
    np.testing.assert_allclose(u1_state, np.exp(0.5j * angle) * rz_state, atol=1e-12)
    np.testing.assert_allclose(np.vdot(rz_state, rz_state), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.outer(u1_state, u1_state.conj()), np.outer(rz_state, rz_state.conj()), atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import numpy as pnp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, U2, PhaseShift

def _u2_reference(phi, delta):
    """Textbook U2 matrix, independently evaluated for scalar or batched angles."""
    phi, delta = np.broadcast_arrays(np.asarray(phi, dtype=np.float64), np.asarray(delta, dtype=np.float64))
    return np.stack([np.stack([np.ones_like(phi), -np.exp(1j * delta)], axis=-1), np.stack([np.exp(1j * phi), np.exp(1j * (phi + delta))], axis=-1)], axis=-2) / np.sqrt(2)

def _diagonal_eigenvalue_reference(gate, angles):
    angles = np.asarray(angles, dtype=np.float64)
    if gate is RZ:
        cosine = np.cos(angles / 2)
        sine = np.sin(angles / 2)
        return np.stack([cosine - 1j * sine, cosine + 1j * sine], axis=-1)
    return np.stack([np.ones_like(angles), np.cos(angles) + 1j * np.sin(angles)], axis=-1)

def _eigenvalue_objective_gradient(gate, angles):
    """Derivative of sum(real(lambda_0) + 2 * imag(lambda_1))."""
    angles = np.asarray(angles, dtype=np.float64)
    if gate is RZ:
        return np.cos(angles / 2) - 0.5 * np.sin(angles / 2)
    return 2 * np.cos(angles)

@pytest.mark.parametrize('phi,delta,expected_gate,expected_parameters,global_phase', [(0.0, 0.0, RY, (np.pi / 2,), 1), (3 * np.pi / 2, np.pi / 2, RX, (np.pi / 2,), 1), (np.pi / 2, 3 * np.pi / 2, RX, (3 * np.pi / 2,), -1), (4 * np.pi, -2 * np.pi, RY, (np.pi / 2,), 1), (-np.pi / 2, 9 * np.pi / 2, RX, (np.pi / 2,), 1), (-7 * np.pi / 2, -np.pi / 2, RX, (3 * np.pi / 2,), -1), (0.43, 0.0, U2, (0.43, 0.0), 1), (0.43, np.pi / 2, U2, (0.43, np.pi / 2), 1), (0.43, 3 * np.pi / 2, U2, (0.43, 3 * np.pi / 2), 1), (4 * np.pi + 0.37, -2 * np.pi - 0.61, U2, (0.37, 2 * np.pi - 0.61), 1)])
def test_u2_simplify_reductions_and_modulo_preserve_physical_action_s2_1(phi, delta, expected_gate, expected_parameters, global_phase):
    original = U2(phi, delta, wires='logical')
    simplified = original.simplify()
    assert type(simplified) is expected_gate
    assert tuple(simplified.wires) == ('logical',)
    np.testing.assert_allclose(simplified.data, expected_parameters, rtol=0, atol=1e-12)
    np.testing.assert_allclose(original.data, (phi, delta), rtol=0, atol=0)
    reference = _u2_reference(phi, delta)
    matrix = np.asarray(simplified.matrix())
    np.testing.assert_allclose(matrix, global_phase * reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), rtol=0, atol=1e-12)
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    actual_state = qml.matrix(simplified, wire_order=['spectator', 'logical']) @ state
    expected_state = np.kron(np.eye(2), reference) @ state
    np.testing.assert_allclose(actual_state, global_phase * expected_state, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=0, atol=1e-12)
    assert np.vdot(actual_state, actual_state).real == pytest.approx(1.0, rel=0, abs=1e-12)

def test_u2_simplify_preserves_a_nonuniform_broadcasted_batch_s2_2():
    phi = np.array([4 * np.pi, -np.pi / 2, 5 * np.pi / 2, -0.41])
    delta = np.array([-2 * np.pi, 5 * np.pi / 2, -np.pi / 2, 4 * np.pi + 0.63])
    original_phi = phi.copy()
    original_delta = delta.copy()
    simplified = U2(phi, delta, wires='logical').simplify()
    assert type(simplified) is U2
    assert simplified.batch_size == 4
    assert tuple(simplified.wires) == ('logical',)
    np.testing.assert_allclose(simplified.data[0], [0.0, 3 * np.pi / 2, np.pi / 2, 2 * np.pi - 0.41], rtol=0, atol=1e-12)
    np.testing.assert_allclose(simplified.data[1], [0.0, np.pi / 2, 3 * np.pi / 2, 0.63], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(phi, original_phi)
    np.testing.assert_array_equal(delta, original_delta)
    matrices = np.asarray(simplified.matrix())
    np.testing.assert_allclose(matrices, _u2_reference(original_phi, original_delta), rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrices.conj().swapaxes(-1, -2) @ matrices, np.broadcast_to(np.eye(2), matrices.shape), rtol=0, atol=1e-12)

@pytest.mark.parametrize('gate', [RZ, PhaseShift])
@pytest.mark.parametrize('angles', [0, 0.731, -1.219, np.array(0.381), np.array([-0.713]), np.array([0.0, -1.13, 0.79, 2 * np.pi, -4 * np.pi, 7.3])], ids=['integer-zero', 'positive', 'negative', 'zero-dimensional', 'batch-one', 'batch'])
def test_diagonal_gate_compute_eigvals_numpy_matches_ordered_spectrum_s2_3(gate, angles):
    expected = _diagonal_eigenvalue_reference(gate, angles)
    eigenvalues = np.asarray(gate.compute_eigvals(angles))
    assert eigenvalues.shape == np.shape(angles) + (2,)
    np.testing.assert_allclose(eigenvalues, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.abs(eigenvalues), np.ones_like(eigenvalues.real), rtol=0, atol=1e-12)
    operation = gate(angles, wires='phase')
    np.testing.assert_allclose(operation.eigvals(), expected, rtol=0, atol=1e-12)
    reconstructed = eigenvalues[..., :, None] * np.eye(2, dtype=complex)
    np.testing.assert_allclose(operation.matrix(), reconstructed, rtol=0, atol=1e-12)
    numeric_angles = np.asarray(angles, dtype=np.float64)
    expected_determinant = np.ones_like(numeric_angles, dtype=complex) if gate is RZ else np.cos(numeric_angles) + 1j * np.sin(numeric_angles)
    np.testing.assert_allclose(np.prod(eigenvalues, axis=-1), expected_determinant, rtol=0, atol=1e-12)

@pytest.mark.parametrize('gate,num_parameters', [(RZ, 1), (PhaseShift, 1), (U2, 2)])
def test_single_qubit_gates_reject_parameters_with_two_batch_dimensions_s2_4(gate, num_parameters):
    parameters = [np.zeros((2, 2)) for _ in range(num_parameters)]
    with pytest.raises(ValueError, match='dimensions'):
        operation = gate(*parameters, wires='logical')
        _ = operation.batch_size

# === Segment 3 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp
from pennylane.ops.qubit import parametric_ops_single_qubit as single
from scipy.linalg import expm

@pytest.mark.parametrize('gate,pauli', [(qml.RX, np.array([[0, 1], [1, 0]], dtype=complex)), (qml.RY, np.array([[0, -1j], [1j, 0]], dtype=complex)), (qml.RZ, np.diag([1.0, -1.0]))])
@pytest.mark.parametrize('theta', [0.37, -1.13, 2.41])
def test_qsc_r2_rotation_dense_sparse_generator_and_action_s3_1(gate, pauli, theta):
    expected = expm(-0.5j * theta * pauli)
    actual = np.asarray(gate.compute_matrix(theta))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    for sparse_format in ('csr', 'csc', 'coo'):
        sparse = gate.compute_sparse_matrix(theta, format=sparse_format)
        assert sparse.format == sparse_format
        np.testing.assert_allclose(sparse.toarray(), expected, atol=1e-12)
    op = gate(theta, wires='logical')
    generator = qml.matrix(op.generator(), wire_order=['logical'])
    np.testing.assert_allclose(generator, -0.5 * pauli, atol=1e-12)
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, atol=1e-12)
    np.testing.assert_allclose(qml.matrix(op.pow(-0.375)[0]), expm(0.1875j * theta * pauli), atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(actual @ rho @ actual.conj().T, expected @ rho @ expected.conj().T, atol=1e-12)
    assert np.linalg.norm(expected @ rho @ expected.conj().T - rho) > 0.05

@pytest.mark.parametrize('gate', [qml.RX, qml.RY, qml.RZ, qml.PhaseShift])
def test_qsc_r2_rotation_broadcasting_and_eigenvalue_paths_s3_2(gate):
    angles = pnp.array([0.37, -0.83, 1.71], requires_grad=True)
    actual = np.asarray(gate.compute_matrix(angles))
    expected = np.stack([np.asarray(gate.compute_matrix(float(theta))) for theta in angles])
    assert actual.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual.conj().transpose(0, 2, 1) @ actual, np.broadcast_to(np.eye(2), (3, 2, 2)), atol=1e-12)
    if gate in (qml.RZ, qml.PhaseShift):
        prefactors = np.array([-0.5j, 0.5j]) if gate is qml.RZ else np.array([0, 1j])
        expected_eigvals = np.exp(np.outer(np.asarray(angles), prefactors))
        np.testing.assert_allclose(gate.compute_eigvals(angles), expected_eigvals, atol=1e-12)
        np.testing.assert_allclose(np.diagonal(actual, axis1=-2, axis2=-1), expected_eigvals, atol=1e-12)

@pytest.mark.parametrize('rule_name', ['_ry_to_rx_cliff', '_ry_to_rz_cliff'])
def test_qsc_r2_ry_clifford_basis_changes_s3_3(rule_name):
    theta = 0.731
    with qml.queuing.AnnotatedQueue() as queue:
        getattr(single, rule_name)(theta, wires=qml.wires.Wires(['logical']))
    script = qml.tape.QuantumScript.from_queue(queue)
    assert len(script.operations) >= 1
    actual = np.asarray(qml.matrix(script, wire_order=['logical']))
    y = np.array([[0, -1j], [1j, 0]])
    expected = expm(-0.5j * theta * y)
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, atol=1e-12)
    for observable in (np.array([[0, 1], [1, 0]]), y, np.diag([1, -1])):
        np.testing.assert_allclose(actual.conj().T @ observable @ actual, expected.conj().T @ observable @ expected, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(0.91j)])
    result, reference = (actual @ psi, expected @ psi)
    np.testing.assert_allclose(np.outer(result, result.conj()), np.outer(reference, reference.conj()), atol=1e-12)

@pytest.mark.parametrize('num_controls', [1, 2])
def test_qsc_r2_controlled_rx_decomposition_active_and_inactive_subspaces_s3_4(num_controls):
    theta = 0.937
    wires = qml.wires.Wires(['control_a', 'control_b', 'target'][-num_controls - 1:])
    with qml.queuing.AnnotatedQueue() as queue:
        single._controlled_rx_decomp(theta, wires=wires, control_wires=wires[:-1], work_wires=qml.wires.Wires([]), work_wire_type='borrowed')
    script = qml.tape.QuantumScript.from_queue(queue)
    actual = np.asarray(qml.matrix(script, wire_order=wires))
    dimension = 2 ** len(wires)
    expected = np.eye(dimension, dtype=complex)
    expected[-2:, -2:] = expm(-0.5j * theta * np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual[:-2, :-2], np.eye(dimension - 2), atol=1e-12)
    assert abs(actual[-2, -1].imag) > 0.4
    if num_controls == 2:
        assert sum((op.name == 'Hadamard' for op in script.operations)) == 2
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    result = actual @ psi
    reference = expected @ psi
    np.testing.assert_allclose(np.outer(result, result.conj()), np.outer(reference, reference.conj()), atol=1e-12)

@pytest.mark.parametrize('gate', [qml.Rot, qml.U3])
@pytest.mark.parametrize('broadcast_index', [0, 1, 2])
def test_qsc_r2_three_angle_gates_broadcast_and_decomposition_s3_5(gate, broadcast_index):
    parameters = [0.37, -0.73, 1.19]
    parameters[broadcast_index] = np.array([0.29, -0.61, 1.31])
    actual = np.asarray(gate.compute_matrix(*parameters))
    references = []
    for index in range(3):
        a, b, c = [float(value[index]) if np.ndim(value) else value for value in parameters]
        if gate is qml.Rot:
            rz_first = np.diag(np.exp(np.array([-0.5j, 0.5j]) * a))
            ry = expm(-0.5j * b * np.array([[0, -1j], [1j, 0]]))
            rz_last = np.diag(np.exp(np.array([-0.5j, 0.5j]) * c))
            expected = rz_last @ ry @ rz_first
        else:
            ry = expm(-0.5j * a * np.array([[0, -1j], [1j, 0]]))
            expected = np.diag([1, np.exp(1j * b)]) @ ry @ np.diag([1, np.exp(1j * c)])
        references.append(expected)
    np.testing.assert_allclose(actual, np.stack(references), atol=1e-12)
    ops = gate.compute_decomposition(*parameters, wires=['logical'])
    reconstructed = np.broadcast_to(np.eye(2, dtype=complex), (3, 2, 2)).copy()
    for op in ops:
        reconstructed = np.asarray(qml.matrix(op)) @ reconstructed
    np.testing.assert_allclose(reconstructed, actual, atol=1e-12)

@pytest.mark.parametrize('gate', [qml.RX, qml.RY, qml.RZ])
def test_qsc_r2_elementary_rotation_decomposition_contract_s3_6(gate):
    from pennylane.exceptions import DecompositionUndefinedError
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.731, wires=['logical'])

@pytest.mark.parametrize('gate', [qml.RZ, qml.PhaseShift, qml.Rot, qml.U3])
def test_qsc_r2_tensorflow_phase_and_three_angle_matrix_branches_s3_7(gate):
    tf = pytest.importorskip('tensorflow')
    angles = np.array([0.37, -0.73, 1.19])
    if gate in (qml.RZ, qml.PhaseShift):
        arguments = [tf.constant(angles, dtype=tf.float64)]
        if gate is qml.RZ:
            expected = np.stack([np.diag(np.exp(np.array([-0.5j, 0.5j]) * a)) for a in angles])
        else:
            expected = np.stack([np.diag([1, np.exp(1j * a)]) for a in angles])
    else:
        arguments = [tf.constant(angles, dtype=tf.float64), tf.constant(0.613, dtype=tf.float64), tf.constant(-0.941, dtype=tf.float64)]
        y = np.array([[0, -1j], [1j, 0]])
        expected = []
        for a in angles:
            if gate is qml.Rot:
                matrix = np.diag(np.exp(np.array([-0.5j, 0.5j]) * -0.941)) @ expm(-0.5j * 0.613 * y) @ np.diag(np.exp(np.array([-0.5j, 0.5j]) * a))
            else:
                matrix = np.diag([1, np.exp(0.613j)]) @ expm(-0.5j * a * y) @ np.diag([1, np.exp(-0.941j)])
            expected.append(matrix)
        expected = np.stack(expected)
    actual = gate.compute_matrix(*arguments).numpy()
    assert actual.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(actual.imag)) > 0.1
    np.testing.assert_allclose(actual.conj().transpose(0, 2, 1) @ actual, np.broadcast_to(np.eye(2), (3, 2, 2)), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pennylane as qml
import pytest
from scipy.linalg import expm
from pennylane.ops.qubit import parametric_ops_single_qubit as single_qubit

@pytest.mark.parametrize('gate,axis', [(qml.RX, np.array([[0, 1], [1, 0]], dtype=complex)), (qml.RY, np.array([[0, -1j], [1j, 0]], dtype=complex))])
@pytest.mark.parametrize('batched', [False, True])
def test_qsc_r2_close_complex_rotation_matrix_entries_s4_1(gate, axis, batched):
    angles = np.array([0.73 + 0.46j, -1.19 + 0.31j, 2.07 - 0.58j])
    theta = angles if batched else angles[0]
    actual = np.asarray(gate.compute_matrix(theta))
    references = np.stack([expm(-0.5j * angle * axis) for angle in angles])
    expected = references if batched else references[0]
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.min(np.abs(np.imag(np.cos(np.atleast_1d(theta) / 2)))) > 0.05
    assert np.min(np.abs(np.imag(np.sin(np.atleast_1d(theta) / 2)))) > 0.05
    assert np.min(np.abs(actual[..., 0, 0].imag)) > 0.05
    if gate is qml.RY:
        assert np.min(np.abs(actual[..., 1, 0].imag)) > 0.05
    for matrix in actual.reshape((-1, 2, 2)):
        np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-12)
        assert np.linalg.norm(matrix.conj().T @ matrix - np.eye(2)) > 0.2
        assert np.linalg.norm(matrix @ matrix - np.eye(2)) > 0.2

@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('dtype_name', ['float64', 'complex128'])
def test_qsc_r2_close_tensorflow_rz_phase_and_conjugation_s4_2(batched, dtype_name):
    tf = pytest.importorskip('tensorflow')
    angles = np.array([0.83, -1.37, 2.21], dtype=np.float64)
    values = angles if batched else angles[0]
    theta = tf.constant(values, dtype=getattr(tf, dtype_name))
    matrix = qml.RZ.compute_matrix(theta)
    eigenvalues = qml.RZ.compute_eigvals(theta)
    assert tf.is_tensor(matrix)
    assert tf.is_tensor(eigenvalues)
    expected_eigenvalues = np.exp(np.asarray(values)[..., None] * np.array([-0.5j, 0.5j]))
    expected_matrix = expected_eigenvalues[..., :, None] * np.eye(2)
    actual_matrix = matrix.numpy()
    actual_eigenvalues = eigenvalues.numpy()
    assert actual_matrix.shape == expected_matrix.shape
    assert actual_eigenvalues.shape == expected_eigenvalues.shape
    np.testing.assert_allclose(actual_matrix, expected_matrix, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual_eigenvalues, expected_eigenvalues, rtol=1e-12, atol=1e-12)
    assert np.min(np.abs(actual_eigenvalues.imag)) > 0.3
    assert np.min(np.abs(actual_eigenvalues[..., 0] - actual_eigenvalues[..., 1])) > 0.7
    np.testing.assert_allclose(actual_eigenvalues[..., 1], np.conj(actual_eigenvalues[..., 0]), atol=1e-12)
    for result in actual_matrix.reshape((-1, 2, 2)):
        np.testing.assert_allclose(result.conj().T @ result, np.eye(2), atol=1e-12)

@pytest.mark.parametrize('batched', [False, True])
def test_qsc_r2_close_tensorflow_phaseshift_complex_exponential_s4_3(batched):
    tf = pytest.importorskip('tensorflow')
    angles = np.array([0.71 + 0.29j, -1.23 - 0.41j, 2.13 + 0.37j])
    values = angles if batched else angles[0]
    phi = tf.constant(values, dtype=tf.complex128)
    matrix = qml.PhaseShift.compute_matrix(phi)
    eigenvalues = qml.PhaseShift.compute_eigvals(phi)
    assert tf.is_tensor(matrix)
    assert tf.is_tensor(eigenvalues)
    phases = np.exp(1j * values)
    expected_eigenvalues = np.stack([np.ones_like(phases), phases], axis=-1)
    expected_matrix = expected_eigenvalues[..., :, None] * np.eye(2)
    actual_matrix = matrix.numpy()
    actual_eigenvalues = eigenvalues.numpy()
    assert actual_matrix.shape == expected_matrix.shape
    assert actual_eigenvalues.shape == expected_eigenvalues.shape
    np.testing.assert_allclose(actual_matrix, expected_matrix, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual_eigenvalues, expected_eigenvalues, rtol=1e-12, atol=1e-12)
    assert np.min(np.abs(actual_eigenvalues[..., 1].imag)) > 0.4
    np.testing.assert_allclose(np.abs(actual_eigenvalues[..., 1]), np.exp(-np.imag(values)), rtol=1e-12, atol=1e-12)
    assert np.min(np.abs(np.abs(actual_eigenvalues[..., 1]) - 1)) > 0.2

@pytest.mark.parametrize('angle', [0.73, -1.19, 2.07])
def test_qsc_r2_close_rz_to_ry_cliff_adjoint_basis_change_s4_4(angle):
    script = qml.tape.make_qscript(single_qubit._rz_to_ry_cliff)(angle, wires=qml.wires.Wires(['logical']))
    actual = np.asarray(qml.matrix(script, wire_order=['logical']))
    reference = np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1.0, rtol=1e-12, atol=1e-12)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    transfer = np.array([[np.trace(actual.conj().T @ p @ actual @ q).real / 2 for q in paulis] for p in paulis])
    expected_transfer = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    np.testing.assert_allclose(transfer, expected_transfer, rtol=1e-12, atol=1e-12)
    assert abs(transfer[0, 1]) > 0.6
