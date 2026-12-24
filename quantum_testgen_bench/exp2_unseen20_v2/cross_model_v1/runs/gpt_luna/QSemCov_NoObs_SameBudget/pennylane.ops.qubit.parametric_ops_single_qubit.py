# === Segment 0 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, RX, RY, RZ, U1, U2, U3, _can_replace, _cphase_to_ppr, _cphase_to_ppr_resource, _controlled_rot_decomp, _controlled_rot_resource, _controlled_rx_decomp, _controlled_rx_resource, _controlled_ry_decomp, _controlled_ry_resource, _controlled_rz_decomp, _controlled_rz_resource

def _queued_operations(function, *args, **kwargs):
    with qml.queuing.AnnotatedQueue() as queue:
        function(*args, **kwargs)
    return qml.tape.QuantumScript.from_queue(queue).operations

def _decomposition_matrix(operations, wires):
    """Operations in a decomposition are listed in execution order."""
    result = np.eye(2 ** len(wires), dtype=complex)
    for operation in operations:
        result = qml.matrix(operation, wire_order=wires) @ result
    return result

@pytest.mark.parametrize(('gate', 'pauli'), [(RX, qml.PauliX), (RY, qml.PauliY), (RZ, qml.PauliZ)])
def test_pauli_rotations_match_exponential_generator_and_sparse_matrix_s0_1(gate, pauli):
    from scipy.linalg import expm
    angle = -1.37
    op = gate(angle, wires='target')
    sigma = qml.matrix(pauli(wires='target'))
    expected = expm(-0.5j * angle * sigma)
    dense = np.asarray(gate.compute_matrix(angle))
    np.testing.assert_allclose(dense, expected, atol=1e-14)
    np.testing.assert_allclose(qml.matrix(op), expected, atol=1e-14)
    np.testing.assert_allclose(gate.compute_sparse_matrix(angle, format='csc').toarray(), expected)
    np.testing.assert_allclose(qml.matrix(op.generator()), -0.5 * sigma)
    np.testing.assert_allclose(dense.conj().T @ dense, np.eye(2), atol=1e-14)
    assert gate.compute_sparse_matrix(angle, format='csc').format == 'csc'
    assert op.resource_params == {}
    assert op.parameter_frequencies == [(1,)]
    assert op.grad_method == 'A'

@pytest.mark.parametrize('gate', [RX, RY, RZ])
def test_pauli_rotation_broadcast_adjoint_power_control_and_undefined_decomposition_s0_2(gate):
    angles = np.array([-1.2, 0.0, 0.73])
    matrices = np.asarray(gate.compute_matrix(angles))
    assert matrices.shape == (3, 2, 2)
    for index, angle in enumerate(angles):
        np.testing.assert_allclose(matrices[index], gate.compute_matrix(angle), atol=1e-14)
    op = gate(0.73, wires='t')
    np.testing.assert_allclose(qml.matrix(op.adjoint()) @ qml.matrix(op), np.eye(2), atol=1e-14)
    np.testing.assert_allclose(qml.matrix(op.pow(2.5)[0]), np.linalg.matrix_power(qml.matrix(op), 2) @ gate.compute_matrix(0.365), atol=1e-14)
    np.testing.assert_allclose(qml.matrix(op._controlled(qml.wires.Wires(['c'])), wire_order=['c', 't']), qml.matrix(qml.ctrl(gate(0.73, wires='t'), control='c'), wire_order=['c', 't']))
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.73, wires='t')

@pytest.mark.parametrize(('gate', 'period'), [(RX, 4 * np.pi), (RY, 4 * np.pi), (RZ, 4 * np.pi), (PhaseShift, 2 * np.pi), (U1, 2 * np.pi)])
def test_single_parameter_simplification_preserves_exact_matrix_s0_3(gate, period):
    assert isinstance(gate(period, wires=0).simplify(), qml.Identity)
    angle = -0.47
    simplified = gate(angle, wires=0).simplify()
    assert isinstance(simplified, gate)
    assert 0 <= simplified.data[0] < period
    np.testing.assert_allclose(qml.matrix(simplified), qml.matrix(gate(angle, wires=0)))

def test_can_replace_rejects_trainable_values_even_if_numerically_equal_s0_4():
    assert _can_replace(np.array(0.0), 0.0)
    assert not _can_replace(np.array(0.1), 0.0)
    trainable = qml.numpy.array(0.0, requires_grad=True)
    assert not _can_replace(trainable, 0.0)

@pytest.mark.parametrize(('gate', 'angles'), [(RX, [np.pi / 2, 0.83, -np.pi / 2]), (RY, [0.0, 0.83, 0.0]), (RZ, [0.83, 0.0, 0.0]), (PhaseShift, [0.83, 0.0, 0.0])])
def test_single_qubit_rot_angles_s0_5(gate, angles):
    np.testing.assert_allclose(gate(0.83, wires=0).single_qubit_rot_angles(), angles)

@pytest.mark.parametrize('gate', [RZ, PhaseShift])
def test_diagonal_gate_eigenvalues_and_broadcast_s0_6(gate):
    angles = np.array([-0.91, 0.0, 1.37])
    expected = np.exp(0.5j * angles[:, None] * np.array([-1, 1])) if gate is RZ else np.exp(1j * angles[:, None] * np.array([0, 1]))
    np.testing.assert_allclose(gate.compute_eigvals(angles), expected)
    np.testing.assert_allclose(np.diagonal(gate.compute_matrix(angles), axis1=-2, axis2=-1), expected)
    for angle, eigenvalues in zip(angles, expected):
        np.testing.assert_allclose(gate.compute_eigvals(angle), eigenvalues)

@pytest.mark.parametrize('gate', [PhaseShift, U1])
def test_phase_gates_matrix_generator_adjoint_power_and_decomposition_s0_7(gate):
    angle = 0.81
    op = gate(angle, wires='q')
    expected = np.diag([1, np.exp(1j * angle)])
    np.testing.assert_allclose(qml.matrix(op), expected)
    np.testing.assert_allclose(qml.matrix(op.generator()), np.diag([0, 1]))
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T)
    np.testing.assert_allclose(qml.matrix(op.pow(-2)[0]), np.diag([1, np.exp(-2j * angle)]))
    np.testing.assert_allclose(_decomposition_matrix(gate.compute_decomposition(angle, wires='q'), ['q']), expected)
    assert op.resource_params == {}
    if gate is PhaseShift:
        controlled = op._controlled(qml.wires.Wires(['c']))
        np.testing.assert_allclose(qml.matrix(controlled, wire_order=['c', 'q']), np.diag([1, 1, 1, np.exp(1j * angle)]))

def test_rot_matrix_decomposition_adjoint_and_simplification_branches_s0_8():
    phi, theta, omega = (0.43, -0.79, 1.17)
    op = Rot(phi, theta, omega, wires=0)
    expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    np.testing.assert_allclose(qml.matrix(op), expected, atol=1e-14)
    np.testing.assert_allclose(_decomposition_matrix(Rot.compute_decomposition(phi, theta, omega, wires=0), [0]), expected)
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [phi, theta, omega])
    assert op.resource_params == {}
    cases = [((0, 0, 0), qml.Identity), ((np.pi / 2, 0.71, -np.pi / 2), RX), ((0, 0.71, 0), RY), ((0.34, 0, 0.56), RZ), ((np.pi, np.pi / 2, 0), qml.Hadamard), ((0.34, 0.71, 0.56), Rot)]
    for parameters, expected_type in cases:
        assert isinstance(Rot(*parameters, wires=0).simplify(), expected_type)
    np.testing.assert_allclose(Rot(0.34, 0, 0.56, wires=0).simplify().data[0], 0.9)

@pytest.mark.parametrize('gate', [U2, U3])
def test_u_gates_quantitative_matrices_decompositions_adjoint_and_broadcast_s0_9(gate):
    phi, delta = (0.39, -0.82)
    theta = 1.13
    parameters = (phi, delta) if gate is U2 else (theta, phi, delta)
    op = gate(*parameters, wires='q')
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    if gate is U2:
        c = s = 1 / np.sqrt(2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(qml.matrix(op), expected)
    np.testing.assert_allclose(expected.conj().T @ expected, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(_decomposition_matrix(gate.compute_decomposition(*parameters, wires='q'), ['q']), expected, atol=1e-14)
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, atol=1e-14)
    assert op.resource_params == {}
    batch = np.array([0.19, -0.41, 0.73])
    batched = (batch, phi) if gate is U2 else (batch, phi, delta)
    matrices = np.asarray(gate.compute_matrix(*batched))
    assert matrices.shape == (3, 2, 2)
    for index, value in enumerate(batch):
        args = (value, phi) if gate is U2 else (value, phi, delta)
        np.testing.assert_allclose(matrices[index], gate.compute_matrix(*args))

def test_u1_broadcast_matches_phaseshift_s0_10():
    angles = np.array([-0.32, 0.0, 1.19])
    np.testing.assert_allclose(U1.compute_matrix(angles), PhaseShift.compute_matrix(angles))

def test_u2_and_u3_simplification_branches_s0_11():
    for parameters, expected_type in [((0, 0), RY), ((3 * np.pi / 2, np.pi / 2), RX), ((np.pi / 2, 3 * np.pi / 2), RX), ((0.37, 0.91), U2)]:
        assert isinstance(U2(*parameters, wires=0).simplify(), expected_type)
    for parameters, expected_type in [((0, 0, 0), qml.Identity), ((0, 0.72, 0), PhaseShift), ((0.72, 3 * np.pi / 2, np.pi / 2), RX), ((0.72, 0, 0), RY), ((0.72, 0.31, 0.48), U3)]:
        assert isinstance(U3(*parameters, wires=0).simplify(), expected_type)

@pytest.mark.parametrize(('gate', 'decomposition', 'resources'), [(RX, _controlled_rx_decomp, _controlled_rx_resource), (RY, _controlled_ry_decomp, _controlled_ry_resource), (RZ, _controlled_rz_decomp, _controlled_rz_resource), (Rot, _controlled_rot_decomp, _controlled_rot_resource)])
@pytest.mark.parametrize('number_of_controls', [1, 2])
def test_controlled_rotation_decompositions_and_resource_branches_s0_12(gate, decomposition, resources, number_of_controls):
    controls = list(range(number_of_controls))
    wires = controls + [number_of_controls]
    parameters = (0.31, -0.57, 0.84) if gate is Rot else (0.73,)
    operations = _queued_operations(decomposition, *parameters, wires=wires, control_wires=controls, work_wires=[], work_wire_type='borrowed')
    expected = qml.matrix(qml.ctrl(gate(*parameters, wires=wires[-1]), control=controls), wire_order=wires)
    np.testing.assert_allclose(_decomposition_matrix(operations, wires), expected, atol=1e-13)
    declared = resources(num_control_wires=number_of_controls, num_work_wires=0, work_wire_type='borrowed')
    if number_of_controls == 1:
        assert len(operations) == 1
        assert sum(declared.values()) == 1
    else:
        assert sum((isinstance(op, qml.MultiControlledX) for op in operations)) == 2
        assert sum(declared.values()) == len(operations)

@pytest.mark.parametrize('number_of_controls', [1, 2])
def test_controlled_phase_pauli_decomposition_including_global_phase_s0_13(number_of_controls):
    angle = -0.67
    wires = list(range(number_of_controls + 1))
    operations = _queued_operations(_cphase_to_ppr, angle, wires=wires)
    expected = np.eye(2 ** len(wires), dtype=complex)
    expected[-1, -1] = np.exp(1j * angle)
    np.testing.assert_allclose(_decomposition_matrix(operations, wires), expected, atol=1e-13)
    assert sum((isinstance(op, qml.PauliRot) for op in operations)) == 2 ** len(wires) - 1
    assert sum((isinstance(op, qml.GlobalPhase) for op in operations)) == 1
    assert sum(_cphase_to_ppr_resource(number_of_controls).values()) == len(operations)

def test_rot_and_u3_act_unitarily_on_entangled_complex_state_s0_14():
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    local = U3.compute_matrix(0.74, -0.39, 1.12) @ Rot.compute_matrix(0.21, 0.83, -0.51)
    transformed = np.kron(np.eye(2), local) @ state
    np.testing.assert_allclose(np.vdot(transformed, transformed), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.kron(np.eye(2), local.conj().T) @ transformed, state, atol=1e-14)

# === Segment 1 ===
from types import SimpleNamespace
import numpy as np
import pennylane as qml
import pytest
from pennylane.ops.qubit import parametric_ops_single_qubit as single

class _TensorFlowBranchMath:
    """Select the TensorFlow branch while keeping NumPy as the array backend."""

    def get_interface(self, _value):
        return 'tensorflow'

    def __getattr__(self, name):
        return getattr(qml.math, name)

@pytest.mark.parametrize(('operation', 'pauli'), [(single.RX, np.array([[0, 1], [1, 0]], dtype=complex)), (single.RY, np.array([[0, -1j], [1j, 0]], dtype=complex)), (single.RZ, np.array([[1, 0], [0, -1]], dtype=complex))])
@pytest.mark.parametrize('angles', [np.array(0.73), np.array([-1.2, 0.0, 0.73])])
def test_tensorflow_compute_matrix_branch_values_and_invariants_s1_1(monkeypatch, operation, pauli, angles):
    monkeypatch.setattr(single, 'qp', SimpleNamespace(math=_TensorFlowBranchMath()))
    result = np.asarray(operation.compute_matrix(angles))
    expected = np.stack([np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * pauli for angle in np.atleast_1d(angles)])
    if angles.ndim == 0:
        expected = expected[0]
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    for matrix in result.reshape(-1, 2, 2):
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-12)

def test_tensorflow_rz_branch_conjugate_diagonal_for_batched_angles_s1_2(monkeypatch):
    monkeypatch.setattr(single, 'qp', SimpleNamespace(math=_TensorFlowBranchMath()))
    angles = np.array([-2.1, 0.4, 1.7])
    matrices = np.asarray(single.RZ.compute_matrix(angles))
    assert matrices.shape == (3, 2, 2)
    np.testing.assert_allclose(matrices[:, 0, 0], np.exp(-0.5j * angles))
    np.testing.assert_allclose(matrices[:, 1, 1], np.conj(matrices[:, 0, 0]))
    np.testing.assert_array_equal(matrices[:, 0, 1], np.zeros(3))
    np.testing.assert_array_equal(matrices[:, 1, 0], np.zeros(3))

# === Segment 2 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.ops.qubit import parametric_ops_single_qubit as single

def test_rz_compute_eigvals_tensorflow_compatibility_branch_s2_1(monkeypatch):
    monkeypatch.setattr(qml.math, 'get_interface', lambda _: 'tensorflow')
    monkeypatch.setattr(qml.math, 'cast_like', lambda value, _: np.asarray(value, dtype=complex))
    theta = np.array([0.0, 0.37, -1.2])
    eigvals = single.RZ.compute_eigvals(theta)
    expected_phase = np.exp(-0.5j * theta)
    expected = np.stack([expected_phase, np.conj(expected_phase)], axis=-1)
    assert eigvals.shape == (3, 2)
    assert np.allclose(eigvals, expected)
    assert np.allclose(np.abs(eigvals), 1.0)
    assert np.allclose(eigvals[:, 0] * eigvals[:, 1], 1.0)

def test_phaseshift_compute_eigvals_tensorflow_compatibility_branch_s2_2(monkeypatch):
    monkeypatch.setattr(qml.math, 'get_interface', lambda _: 'tensorflow')
    monkeypatch.setattr(qml.math, 'cast_like', lambda value, _: np.asarray(value, dtype=complex))
    monkeypatch.setattr(single, 'stack_last', lambda values: np.stack(values, axis=-1))
    phi = np.array([-0.8, 0.0, 1.35])
    eigvals = single.PhaseShift.compute_eigvals(phi)
    expected = np.stack([np.ones_like(phi, dtype=complex), np.exp(1j * phi)], axis=-1)
    assert eigvals.shape == (3, 2)
    assert np.allclose(eigvals, expected)
    assert np.allclose(eigvals[:, 0], 1.0)
    assert np.allclose(np.abs(eigvals[:, 1]), 1.0)

def test_u1_compute_matrix_tensorflow_compatibility_branch_s2_3(monkeypatch):
    monkeypatch.setattr(qml.math, 'get_interface', lambda _: 'tensorflow')
    monkeypatch.setattr(qml.math, 'cast_like', lambda value, _: np.asarray(value, dtype=complex))
    monkeypatch.setattr(qml.math, 'convert_like', lambda value, _: np.asarray(value, dtype=complex))
    phi = np.array([-0.4, 0.0, 1.1])
    matrices = single.U1.compute_matrix(phi)
    expected = np.zeros((3, 2, 2), dtype=complex)
    expected[:, 0, 0] = 1.0
    expected[:, 1, 1] = np.exp(1j * phi)
    assert matrices.shape == (3, 2, 2)
    assert np.allclose(matrices, expected)
    assert np.allclose(matrices[:, 0, 1], 0.0)
    assert np.allclose(matrices[:, 1, 0], 0.0)
    for matrix in matrices:
        assert np.allclose(matrix.conj().T @ matrix, np.eye(2))
        assert np.isclose(np.linalg.det(matrix), matrix[1, 1])

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, U2

@pytest.mark.parametrize(('gate', 'off_diagonal'), [(RX, lambda s: -1j * s), (RY, lambda s: -s)])
def test_rotation_matrix_tensorflow_cast_branch_with_numpy_backend_s3_1(monkeypatch, gate, off_diagonal):
    """Exercise the TensorFlow-specific cast without requiring TensorFlow."""
    theta = np.array([-0.83, 0.0, 1.27])
    original_get_interface = qml.math.get_interface
    original_cast_like = qml.math.cast_like
    casts = []

    def get_interface(*values):
        if len(values) == 1 and values[0] is theta:
            return 'tensorflow'
        return original_get_interface(*values)

    def cast_like(value, like):
        casts.append(np.asarray(value).copy())
        return original_cast_like(value, like)
    monkeypatch.setattr(qml.math, 'get_interface', get_interface)
    monkeypatch.setattr(qml.math, 'cast_like', cast_like)
    actual = np.asarray(gate.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    upper_right = off_diagonal(s)
    lower_left = upper_right if gate is RX else s
    expected = np.empty((len(theta), 2, 2), dtype=complex)
    expected[:, 0, 0] = c
    expected[:, 0, 1] = upper_right
    expected[:, 1, 0] = lower_left
    expected[:, 1, 1] = c
    assert len(casts) == 2
    np.testing.assert_allclose(casts[0], c)
    np.testing.assert_allclose(casts[1], s)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(actual.conj().swapaxes(-1, -2) @ actual, np.broadcast_to(np.eye(2), actual.shape), atol=1e-14)

def test_u2_matrix_tensorflow_cast_branch_with_numpy_backend_s3_2(monkeypatch):
    """Check both parameter casts and the resulting batched unitary."""
    phi = np.array([-0.41, 0.72, 1.13])
    delta = np.array([0.35, -1.27, 0.0])
    original_get_interface = qml.math.get_interface
    original_asarray = qml.math.asarray
    original_cast_like = qml.math.cast_like
    converted = []
    casts = []

    def get_interface(*values):
        if len(values) == 2 and values[0] is phi and (values[1] is delta):
            return 'tensorflow'
        return original_get_interface(*values)

    def asarray(value, *args, **kwargs):
        if kwargs.get('like') == 'tensorflow':
            converted.append(value)
            return np.asarray(value)
        return original_asarray(value, *args, **kwargs)

    def cast_like(value, like):
        casts.append(np.asarray(value).copy())
        return original_cast_like(value, like)
    monkeypatch.setattr(qml.math, 'get_interface', get_interface)
    monkeypatch.setattr(qml.math, 'asarray', asarray)
    monkeypatch.setattr(qml.math, 'cast_like', cast_like)
    actual = np.asarray(U2.compute_matrix(phi, delta))
    expected = np.empty((len(phi), 2, 2), dtype=complex)
    expected[:, 0, 0] = 1
    expected[:, 0, 1] = -np.exp(1j * delta)
    expected[:, 1, 0] = np.exp(1j * phi)
    expected[:, 1, 1] = np.exp(1j * (phi + delta))
    expected /= np.sqrt(2)
    assert len(converted) == 2
    assert converted[0] is phi and converted[1] is delta
    assert len(casts) == 2
    np.testing.assert_array_equal(casts[0], phi)
    np.testing.assert_array_equal(casts[1], delta)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(actual.conj().swapaxes(-1, -2) @ actual, np.broadcast_to(np.eye(2), actual.shape), atol=1e-14)

# === Segment 4 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, RX, RY, RZ, U1, U2, U3, _can_replace, _controlled_rot_decomp, _controlled_rx_decomp, _controlled_ry_decomp, _controlled_rz_decomp, _cphase_to_ppr

def _product_matrix(operations, wires):
    result = np.eye(2 ** len(wires), dtype=complex)
    for operation in operations:
        result = qml.matrix(operation, wire_order=wires) @ result
    return result

def _rotation_reference(axis, theta):
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    pauli = {'X': x, 'Y': y, 'Z': z}[axis]
    return np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * pauli

def test_qsc_noobs_r1_rotation_matrices_generators_sparse_and_inverses_s4_1():
    paulis = {RX: ('X', np.array([[0, 1], [1, 0]], dtype=complex)), RY: ('Y', np.array([[0, -1j], [1j, 0]], dtype=complex)), RZ: ('Z', np.diag([1, -1]).astype(complex))}
    theta = 0.73
    for gate, (axis, pauli) in paulis.items():
        op = gate(theta, wires='target')
        expected = _rotation_reference(axis, theta)
        np.testing.assert_allclose(qml.matrix(op), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.generator()), -pauli / 2, rtol=1e-06, atol=1e-07)
        for fmt in ('csr', 'csc'):
            sparse = gate.compute_sparse_matrix(theta, format=fmt)
            assert sparse.format == fmt
            np.testing.assert_allclose(sparse.toarray(), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.pow(2.5)[0]), _rotation_reference(axis, 2.5 * theta), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op._controlled(qml.wires.Wires(['control']))), np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), expected]]), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(Rot(*op.single_qubit_rot_angles(), wires='target')), expected, rtol=1e-06, atol=1e-07)
        with pytest.raises(DecompositionUndefinedError):
            gate.compute_decomposition(theta, wires='target')

def test_qsc_noobs_r1_batched_phase_matrices_and_eigenvalues_s4_2():
    angles = np.array([0.37, -0.73, 1.19])
    for gate, phases in ((RZ, np.stack([np.exp(-0.5j * angles), np.exp(0.5j * angles)], axis=-1)), (PhaseShift, np.stack([np.ones(3), np.exp(1j * angles)], axis=-1)), (U1, np.stack([np.ones(3), np.exp(1j * angles)], axis=-1))):
        expected = np.array([np.diag(row) for row in phases])
        np.testing.assert_allclose(gate.compute_matrix(angles), expected, rtol=1e-06, atol=1e-07)
        for angle, matrix in zip(angles, expected):
            np.testing.assert_allclose(gate.compute_matrix(angle), matrix, rtol=1e-06, atol=1e-07)
        if gate is not U1:
            np.testing.assert_allclose(gate.compute_eigvals(angles), phases, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(gate.compute_eigvals(angles[0]), phases[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RZ.compute_sparse_matrix(angles[0], format='csc').toarray(), np.diag(phases[0] * np.array([1, 1])), rtol=1e-06, atol=1e-07) if False else None
    np.testing.assert_allclose(RZ.compute_sparse_matrix(angles[0], format='csc').toarray(), np.diag([np.exp(-0.5j * angles[0]), np.exp(0.5j * angles[0])]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_generators_decompositions_and_powers_s4_3():
    theta = 0.73
    expected = np.diag([1, np.exp(1j * theta)])
    for gate in (PhaseShift, U1):
        op = gate(theta, wires=0)
        np.testing.assert_allclose(qml.matrix(op), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.generator()), np.diag([0, 1]), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(_product_matrix(gate.compute_decomposition(theta, wires=0), [0]), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.pow(1.5)[0]), np.diag([1, np.exp(1.5j * theta)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qml.matrix(PhaseShift(theta, wires=1)._controlled(qml.wires.Wires([0]))), np.diag([1, 1, 1, np.exp(1j * theta)]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_general_rot_and_u_gate_entries_decompositions_adjoints_s4_4():
    phi, theta, delta = (0.37, 0.73, -1.19)
    z_phi = _rotation_reference('Z', phi)
    z_delta = _rotation_reference('Z', delta)
    rot_ref = z_delta @ _rotation_reference('Y', theta) @ z_phi
    rot = Rot(phi, theta, delta, wires=0)
    np.testing.assert_allclose(qml.matrix(rot), rot_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_product_matrix(Rot.compute_decomposition(phi, theta, delta, wires=0), [0]), rot_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qml.matrix(rot.adjoint()), rot_ref.conj().T, rtol=1e-06, atol=1e-07)
    cases = ((U2, (phi, delta), np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)), (U3, (theta, phi, delta), np.array([[np.cos(theta / 2), -np.sin(theta / 2) * np.exp(1j * delta)], [np.sin(theta / 2) * np.exp(1j * phi), np.cos(theta / 2) * np.exp(1j * (phi + delta))]])))
    for gate, params, reference in cases:
        op = gate(*params, wires=0)
        np.testing.assert_allclose(qml.matrix(op), reference, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(_product_matrix(gate.compute_decomposition(*params, wires=0), [0]), reference, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(op.adjoint()), reference.conj().T, rtol=1e-06, atol=1e-07)
        assert np.linalg.norm(reference - reference.conj().T) > 0.1

def test_qsc_noobs_r1_batched_rot_u2_u3_complex_entries_s4_5():
    phi = np.array([0.37, -0.61])
    theta = np.array([0.73, 1.17])
    delta = np.array([-1.19, 0.43])
    for gate, params in ((Rot, (phi, theta, delta)), (U2, (phi, delta)), (U3, (theta, phi, delta))):
        batch = gate.compute_matrix(*params)
        reference = np.stack([gate.compute_matrix(*(parameter[i] for parameter in params)) for i in range(2)])
        np.testing.assert_allclose(batch, reference, rtol=1e-06, atol=1e-07)
        assert np.max(np.abs(np.imag(batch))) > 0.1

def test_qsc_noobs_r1_simplification_preserves_nontrivial_matrices_s4_6():
    theta = 0.73
    cases = ((RX(theta + 4 * np.pi, wires=0), RX), (RY(theta + 4 * np.pi, wires=0), RY), (RZ(theta + 4 * np.pi, wires=0), RZ), (PhaseShift(theta + 2 * np.pi, wires=0), PhaseShift), (U1(theta + 2 * np.pi, wires=0), U1), (Rot(np.pi / 2, theta, -np.pi / 2, wires=0), RX), (Rot(0, theta, 0, wires=0), RY), (Rot(0.37, 0, 0.73, wires=0), RZ), (Rot(0.37, theta, -0.61, wires=0), Rot), (U2(0, 0, wires=0), RY), (U2(0.37, -0.61, wires=0), U2), (U3(0, theta, 0, wires=0), PhaseShift), (U3(theta, 0, 0, wires=0), RY), (U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0), RX), (U3(theta, 0.37, -0.61, wires=0), U3))
    for original, expected_type in cases:
        simplified = original.simplify()
        assert isinstance(simplified, expected_type)
        np.testing.assert_allclose(qml.matrix(simplified), qml.matrix(original), rtol=1e-06, atol=1e-07)
    for gate, period in ((RX, 4 * np.pi), (RY, 4 * np.pi), (RZ, 4 * np.pi), (PhaseShift, 2 * np.pi), (U1, 2 * np.pi)):
        np.testing.assert_allclose(qml.matrix(gate(period, wires=0).simplify()), np.eye(2), rtol=1e-06, atol=1e-07)
    assert _can_replace(0.37, 0.37)
    assert not _can_replace(0.37, 0.73)

@pytest.mark.parametrize('gate,decomposition,params', [(RX, _controlled_rx_decomp, (0.73,)), (RY, _controlled_ry_decomp, (0.73,)), (RZ, _controlled_rz_decomp, (0.73,)), (Rot, _controlled_rot_decomp, (0.37, 0.73, -1.19))])
@pytest.mark.parametrize('number_of_controls', [1, 2])
def test_qsc_noobs_r1_controlled_decompositions_exact_action_s4_7(gate, decomposition, params, number_of_controls):
    wires = list(range(number_of_controls + 1))
    controls = wires[:-1]
    with qml.tape.QuantumTape() as tape:
        decomposition(*params, wires=wires, control_wires=controls, work_wires=[], work_wire_type='borrowed')
    actual = _product_matrix(tape.operations, wires)
    local = qml.matrix(gate(*params, wires=wires[-1]))
    expected = np.eye(2 ** len(wires), dtype=complex)
    expected[-2:, -2:] = local
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('number_of_controls', [1, 2])
def test_qsc_noobs_r1_controlled_phase_pauli_expansion_s4_8(number_of_controls):
    theta = 0.73
    wires = list(range(number_of_controls + 1))
    with qml.tape.QuantumTape() as tape:
        _cphase_to_ppr(theta, wires=wires)
    actual = _product_matrix(tape.operations, wires)
    expected = np.eye(2 ** len(wires), dtype=complex)
    expected[-1, -1] = np.exp(1j * theta)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    assert sum((isinstance(op, qml.PauliRot) for op in tape.operations)) == 2 ** len(wires) - 1
    assert sum((isinstance(op, qml.GlobalPhase) for op in tape.operations)) == 1

# === Segment 5 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, RY, RZ, U3

def test_qsc_noobs_r2_phaseshift_scalar_batch_eigvals_and_decomposition_s5_1():
    angles = np.array([0.0, 0.37, -0.73, 2 * np.pi])
    expected = np.array([np.diag([1.0 + 0j, np.exp(1j * angle)]) for angle in angles])
    np.testing.assert_allclose(PhaseShift.compute_matrix(angles), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(PhaseShift.compute_eigvals(angles), np.array([[1.0 + 0j, np.exp(1j * angle)] for angle in angles]), rtol=1e-06, atol=1e-07)
    for angle, reference in zip(angles, expected):
        np.testing.assert_allclose(PhaseShift.compute_matrix(float(angle)), reference, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(PhaseShift(float(angle), wires='t')), reference, rtol=1e-06, atol=1e-07)
        decomposition = PhaseShift.compute_decomposition(float(angle), wires='t')
        np.testing.assert_allclose(qml.matrix(qml.prod(*reversed(decomposition))), reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qml.matrix(PhaseShift(0.37, wires='t').generator()), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_against_independent_zyz_product_s5_2():
    triples = [(0.37, 0.73, -1.11), (-0.62, -0.41, 1.29), (0.0, 0.0, 0.0), (0.47, np.pi, -0.91)]

    def rz(angle):
        return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])

    def ry(angle):
        return np.array([[np.cos(angle / 2), -np.sin(angle / 2)], [np.sin(angle / 2), np.cos(angle / 2)]], dtype=complex)
    expected = np.array([rz(omega) @ ry(theta) @ rz(phi) for phi, theta, omega in triples])
    phi, theta, omega = (np.array(column) for column in zip(*triples))
    np.testing.assert_allclose(Rot.compute_matrix(phi, theta, omega), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Rot.compute_matrix(0.37, theta, -1.11), np.array([rz(-1.11) @ ry(t) @ rz(0.37) for t in theta]), rtol=1e-06, atol=1e-07)
    for params, reference in zip(triples, expected):
        np.testing.assert_allclose(Rot.compute_matrix(*params), reference, rtol=1e-06, atol=1e-07)
        decomposition = Rot.compute_decomposition(*params, wires='t')
        np.testing.assert_allclose(qml.matrix(qml.prod(*reversed(decomposition))), reference, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(Rot(*params, wires='t').adjoint()), reference.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_phase_order_batch_and_cross_representation_s5_3():
    triples = [(0.73, 0.37, -1.11), (-0.41, 1.29, -0.62), (0.0, 0.37, -0.73), (np.pi, -0.47, 0.91)]

    def ry(angle):
        return np.array([[np.cos(angle / 2), -np.sin(angle / 2)], [np.sin(angle / 2), np.cos(angle / 2)]], dtype=complex)
    expected = np.array([np.diag([1.0, np.exp(1j * phi)]) @ ry(theta) @ np.diag([1.0, np.exp(1j * delta)]) for theta, phi, delta in triples])
    theta, phi, delta = (np.array(column) for column in zip(*triples))
    np.testing.assert_allclose(U3.compute_matrix(theta, phi, delta), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U3.compute_matrix(theta, 0.37, -1.11), np.array([np.diag([1.0, np.exp(0.37j)]) @ ry(t) @ np.diag([1.0, np.exp(-1.11j)]) for t in theta]), rtol=1e-06, atol=1e-07)
    for params, reference in zip(triples, expected):
        t, p, d = params
        np.testing.assert_allclose(U3.compute_matrix(*params), reference, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.exp(0.5j * (p + d)) * Rot.compute_matrix(d, t, p), reference, rtol=1e-06, atol=1e-07)
        decomposition = U3.compute_decomposition(*params, wires='t')
        np.testing.assert_allclose(qml.matrix(qml.prod(*reversed(decomposition))), reference, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_complex_state_action_and_qubit_asymmetry_s5_4():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    u3 = U3.compute_matrix(0.73, 0.37, -1.11)
    rot = Rot.compute_matrix(-0.62, 0.41, 1.29)
    phase = PhaseShift.compute_matrix(-0.47)
    for actual, reference in ((qml.matrix(U3(0.73, 0.37, -1.11, wires='t')), u3), (qml.matrix(Rot(-0.62, 0.41, 1.29, wires='t')), rot), (qml.matrix(PhaseShift(-0.47, wires='t')), phase)):
        np.testing.assert_allclose(actual @ psi, reference @ psi, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual @ rho @ actual.conj().T, reference @ rho @ reference.conj().T, rtol=1e-06, atol=1e-07)
    entangled = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    left = np.kron(u3, phase)
    right = np.kron(phase, u3)
    assert np.linalg.norm(left @ entangled - right @ entangled) > 0.1
    actual_left = np.kron(qml.matrix(U3(0.73, 0.37, -1.11, wires=0)), np.eye(2))
    actual_left = actual_left @ np.kron(np.eye(2), qml.matrix(PhaseShift(-0.47, wires=1)))
    np.testing.assert_allclose(actual_left @ entangled, left @ entangled, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_matrix_parameter_derivatives_by_finite_difference_s5_5():
    epsilon = 1e-06
    phi, theta, omega = (0.37, 0.73, -1.11)
    phase_derivative = (PhaseShift.compute_matrix(phi + epsilon) - PhaseShift.compute_matrix(phi - epsilon)) / (2 * epsilon)
    np.testing.assert_allclose(phase_derivative, np.diag([0.0, 1j * np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)
    rot_derivative = (Rot.compute_matrix(phi, theta + epsilon, omega) - Rot.compute_matrix(phi, theta - epsilon, omega)) / (2 * epsilon)
    rz_phi = np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)])
    rz_omega = np.diag([np.exp(-0.5j * omega), np.exp(0.5j * omega)])
    ry_derivative = 0.5 * np.array([[-np.sin(theta / 2), -np.cos(theta / 2)], [np.cos(theta / 2), -np.sin(theta / 2)]])
    np.testing.assert_allclose(rot_derivative, rz_omega @ ry_derivative @ rz_phi, rtol=1e-06, atol=1e-07)
    u3_derivative = (U3.compute_matrix(theta, phi + epsilon, omega) - U3.compute_matrix(theta, phi - epsilon, omega)) / (2 * epsilon)
    expected_u3_derivative = np.diag([0.0, 1j * np.exp(1j * phi)]) @ np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]]) @ np.diag([1.0, np.exp(1j * omega)])
    np.testing.assert_allclose(u3_derivative, expected_u3_derivative, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_tensorflow_matrix_branches_when_available_s5_6():
    tf = pytest.importorskip('tensorflow')
    angles = np.array([0.0, 0.37, -0.73], dtype=np.float64)
    t = tf.constant(angles)
    p = tf.constant(0.41, dtype=tf.float64)
    d = tf.constant(-1.11, dtype=tf.float64)
    phase_actual = PhaseShift.compute_matrix(t)
    phase_expected = np.array([np.diag([1.0 + 0j, np.exp(1j * a)]) for a in angles])
    np.testing.assert_allclose(phase_actual.numpy(), phase_expected, rtol=1e-06, atol=1e-07)
    rot_actual = Rot.compute_matrix(p, t, d)
    u3_actual = U3.compute_matrix(t, p, d)
    for i, angle in enumerate(angles):
        c, s = (np.cos(angle / 2), np.sin(angle / 2))
        ry = np.array([[c, -s], [s, c]])
        rz_p = np.diag([np.exp(-0.5j * 0.41), np.exp(0.5j * 0.41)])
        rz_d = np.diag([np.exp(0.555j), np.exp(-0.555j)])
        np.testing.assert_allclose(rot_actual[i].numpy(), rz_d @ ry @ rz_p, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(u3_actual[i].numpy(), np.diag([1.0, np.exp(0.41j)]) @ ry @ np.diag([1.0, np.exp(-1.11j)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(PhaseShift.compute_matrix(tf.constant(0.37, dtype=tf.float64)).numpy(), np.diag([1.0 + 0j, np.exp(0.37j)]), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.decomposition import resource_rep
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, RX, RY, RZ, U1, U2, U3, _controlled_rot_decomp, _controlled_rot_resource, _controlled_rx_decomp, _controlled_rx_resource, _controlled_ry_decomp, _controlled_ry_resource, _controlled_rz_decomp, _controlled_rz_resource, _cphase_to_ppr, _cphase_to_ppr_resource

@pytest.mark.parametrize('gate', [PhaseShift, U1])
def test_qsc_noobs_r2_close_phase_gate_complex_entries_and_noninteger_power_s6_1(gate):
    phi = -0.83
    op = gate(phi, wires='target')
    expected = np.diag([1, np.exp(1j * phi)])
    actual = np.asarray(qml.matrix(op))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert np.linalg.norm(actual - actual.conj().T) > 0.7
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, rtol=0, atol=1e-12)
    powered = op.pow(1.75)
    assert len(powered) == 1
    np.testing.assert_allclose(qml.matrix(powered[0]), np.diag([1, np.exp(1.75j * phi)]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(qml.matrix(op.generator()), np.diag([0, 1]), rtol=0, atol=1e-12)

def test_qsc_noobs_r2_close_rot_matrix_and_reversed_parameter_adjoint_s6_2():
    phi, theta, omega = (0.37, 1.13, -0.91)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    op = Rot(phi, theta, omega, wires='target')
    actual = np.asarray(qml.matrix(op))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert np.linalg.norm(actual - actual.T) > 0.2
    assert np.linalg.norm(actual - actual.conj().T) > 0.2
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, rtol=0, atol=1e-12)
    assert np.linalg.norm(qml.matrix(op.adjoint()) - expected) > 0.2

@pytest.mark.parametrize(('gate', 'parameters'), [(U2, (0.43, -0.79)), (U3, (1.17, 0.43, -0.79))])
def test_qsc_noobs_r2_close_u_gate_complex_adjoint_and_decomposition_s6_3(gate, parameters):
    phi, delta = parameters[-2:]
    theta = np.pi / 2 if gate is U2 else parameters[0]
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    op = gate(*parameters, wires=0)
    actual = np.asarray(qml.matrix(op))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert np.linalg.norm(actual - actual.T) > 0.2
    assert np.linalg.norm(actual - actual.conj().T) > 0.2
    np.testing.assert_allclose(qml.matrix(op.adjoint()), expected.conj().T, rtol=0, atol=1e-12)
    composed = np.eye(2, dtype=complex)
    for operation in op.decomposition():
        composed = np.asarray(qml.matrix(operation)) @ composed
    np.testing.assert_allclose(composed, expected, rtol=0, atol=1e-12)

@pytest.mark.parametrize('gate', [RZ, PhaseShift, U1])
def test_qsc_noobs_r2_close_batched_diagonal_entries_and_eigenvalues_s6_4(gate):
    angles = np.array([0.31, -0.87, 1.29])
    matrices = np.asarray(gate.compute_matrix(angles))
    if gate is RZ:
        expected_diagonal = np.stack([np.exp(-0.5j * angles), np.exp(0.5j * angles)], axis=-1)
    else:
        expected_diagonal = np.stack([np.ones_like(angles), np.exp(1j * angles)], axis=-1)
    expected_matrices = np.zeros((3, 2, 2), dtype=complex)
    expected_matrices[:, 0, 0] = expected_diagonal[:, 0]
    expected_matrices[:, 1, 1] = expected_diagonal[:, 1]
    np.testing.assert_allclose(matrices, expected_matrices, rtol=0, atol=1e-12)
    if gate is not U1:
        np.testing.assert_allclose(gate.compute_eigvals(angles), expected_diagonal, rtol=0, atol=1e-12)

@pytest.mark.parametrize(('gate', 'decomp', 'resources', 'angles'), [(RX, _controlled_rx_decomp, _controlled_rx_resource, (0.71,)), (RY, _controlled_ry_decomp, _controlled_ry_resource, (-0.83,)), (RZ, _controlled_rz_decomp, _controlled_rz_resource, (1.07,)), (Rot, _controlled_rot_decomp, _controlled_rot_resource, (0.37, 1.13, -0.91))])
@pytest.mark.parametrize('num_controls', [1, 2])
def test_qsc_noobs_r2_close_controlled_dispatch_matrix_and_resource_keys_s6_5(gate, decomp, resources, angles, num_controls):
    controls = list(range(num_controls))
    wires = controls + [num_controls]
    target = np.asarray(qml.matrix(gate(*angles, wires=num_controls)))
    expected = np.eye(2 ** (num_controls + 1), dtype=complex)
    expected[-2:, -2:] = target
    with qml.queuing.AnnotatedQueue() as queue:
        decomp(*angles, wires=wires, control_wires=controls, work_wires=[], work_wire_type='borrowed')
    emitted = list(queue.queue)
    assert len(emitted) == (1 if num_controls == 1 else 6 if gate is RX else 4 if gate in (RY, RZ) else 7)
    composed = np.eye(expected.shape[0], dtype=complex)
    for operation in emitted:
        composed = np.asarray(qml.matrix(operation, wire_order=wires)) @ composed
    np.testing.assert_allclose(composed, expected, rtol=0, atol=1e-12)
    actual_resources = resources(num_control_wires=num_controls, num_work_wires=0, work_wire_type='borrowed')
    if num_controls == 1:
        controlled_gate = {RX: qml.CRX, RY: qml.CRY, RZ: qml.CRZ, Rot: qml.CRot}[gate]
        assert actual_resources == {controlled_gate: 1}
    else:
        mcx = resource_rep(qml.MultiControlledX, num_control_wires=2, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
        expected_resources = {RX: {qml.H: 2, qml.RZ: 2, mcx: 2}, RY: {qml.RY: 2, mcx: 2}, RZ: {qml.RZ: 2, mcx: 2}, Rot: {qml.RZ: 3, qml.RY: 2, mcx: 2}}
        assert actual_resources == expected_resources[gate]

def test_qsc_noobs_r2_close_controlled_phase_fractional_phase_and_resource_keys_s6_6():
    theta = 0.71
    wires = [0, 1, 2]
    with qml.queuing.AnnotatedQueue() as queue:
        _cphase_to_ppr(theta, wires=wires)
    emitted = list(queue.queue)
    assert len(emitted) == 8
    composed = np.eye(8, dtype=complex)
    for operation in emitted:
        composed = np.asarray(qml.matrix(operation, wire_order=wires)) @ composed
    expected = np.eye(8, dtype=complex)
    expected[-1, -1] = np.exp(1j * theta)
    np.testing.assert_allclose(composed, expected, rtol=0, atol=1e-12)
    assert _cphase_to_ppr_resource(num_control_wires=2) == {resource_rep(qml.PauliRot, pauli_word='Z'): 3, resource_rep(qml.PauliRot, pauli_word='ZZ'): 3, resource_rep(qml.PauliRot, pauli_word='ZZZ'): 1, resource_rep(qml.GlobalPhase): 1}
