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
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, RX, RY, RZ, U1, U2, U3

def test_qsc_r1_complex_clifford_basis_change_decompositions_s4_1():
    theta = 0.67 + 0.29j
    cases = ((single._ry_to_rx_cliff, RY), (single._ry_to_rz_cliff, RY), (single._rz_to_ry_cliff, RZ))
    for decomposition, target in cases:
        script = qml.tape.make_qscript(decomposition)(theta, wires='t')
        actual = qml.matrix(script, wire_order=['t'])
        expected = target.compute_matrix(theta)
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    s = np.diag([1, 1j])
    assert np.linalg.norm(s.conj().T - s) > 1
    np.testing.assert_allclose(qml.matrix(qml.adjoint(qml.S(wires='t'))), s.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_batched_diagonal_rotations_and_phase_decomposition_s4_2():
    angles = np.array([0.37, -0.83, 1.19])
    for gate, diagonal in ((RZ, lambda a: [np.exp(-0.5j * a), np.exp(0.5j * a)]), (PhaseShift, lambda a: [1, np.exp(1j * a)]), (U1, lambda a: [1, np.exp(1j * a)])):
        expected = np.array([np.diag(diagonal(a)) for a in angles])
        np.testing.assert_allclose(gate.compute_matrix(angles), expected)
        if gate is not U1:
            np.testing.assert_allclose(gate.compute_eigvals(angles), np.diagonal(expected, axis1=1, axis2=2))
    phi = 0.73
    ops = PhaseShift.compute_decomposition(phi, wires='t')
    np.testing.assert_allclose(qml.matrix(qml.prod(*reversed(ops)), wire_order=['t']), PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rot_u2_u3_phase_sensitive_matrices_and_decompositions_s4_3():
    phi, theta, delta = (0.37, 0.73, -0.91)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    rot_ref = RZ.compute_matrix(delta) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    np.testing.assert_allclose(Rot.compute_matrix(phi, theta, delta), rot_ref)
    np.testing.assert_allclose(U2.compute_matrix(phi, delta), np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2))
    u3_ref = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(U3.compute_matrix(theta, phi, delta), u3_ref)
    for gate in (Rot(phi, theta, delta, wires='t'), U2(phi, delta, wires='t'), U3(theta, phi, delta, wires='t')):
        original = qml.matrix(gate)
        decomposition = gate.compute_decomposition(*gate.parameters, wires='t')
        reconstructed = np.eye(2, dtype=complex)
        for op in decomposition:
            reconstructed = qml.matrix(op) @ reconstructed
        np.testing.assert_allclose(reconstructed, original, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(gate.adjoint()), original.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_rotation_decompositions_on_asymmetric_three_qubit_states_s4_4():
    theta = 0.73
    wires = (0, 1, 2)
    cases = ((single._controlled_rx_decomp, (theta,), RX.compute_matrix(theta)), (single._controlled_ry_decomp, (theta,), RY.compute_matrix(theta)), (single._controlled_rz_decomp, (theta,), RZ.compute_matrix(theta)), (single._controlled_rot_decomp, (0.37, theta, -0.91), Rot.compute_matrix(0.37, theta, -0.91)))
    for decomposition, parameters, target in cases:
        script = qml.tape.make_qscript(decomposition)(*parameters, wires=wires, control_wires=(0, 1), work_wires=(), work_wire_type='zeroed')
        expected = np.eye(8, dtype=complex)
        expected[6:8, 6:8] = target
        np.testing.assert_allclose(qml.matrix(script, wire_order=wires), expected, rtol=1e-06, atol=1e-07)
    psi = np.array([0.3, 0.2j, -0.1, 0.4, 0.2, -0.3j, 0.5j, 0.6], dtype=complex)
    psi /= np.linalg.norm(psi)
    script = qml.tape.make_qscript(single._controlled_ry_decomp)(theta, wires=wires, control_wires=(0, 1), work_wires=(), work_wire_type='zeroed')
    expected = np.eye(8, dtype=complex)
    expected[6:8, 6:8] = RY.compute_matrix(theta)
    np.testing.assert_allclose(qml.matrix(script, wire_order=wires) @ psi, expected @ psi)

def test_qsc_r1_controlled_phase_pauli_rotation_expansion_s4_5():
    theta = 0.73
    for wires in ((0, 1), (0, 1, 2)):
        script = qml.tape.make_qscript(single._cphase_to_ppr)(theta, wires=wires)
        expected = np.eye(2 ** len(wires), dtype=complex)
        expected[-1, -1] = np.exp(1j * theta)
        np.testing.assert_allclose(qml.matrix(script, wire_order=wires), expected, rtol=1e-06, atol=1e-07)
        assert len(script.operations) == 2 ** len(wires)

def test_qsc_r1_generators_adjoint_powers_and_undefined_decompositions_s4_6():
    paulis = ((RX, np.array([[0, 1], [1, 0]], dtype=complex)), (RY, np.array([[0, -1j], [1j, 0]], dtype=complex)), (RZ, np.diag([1, -1]).astype(complex)))
    theta = 0.73
    for gate, pauli in paulis:
        op = gate(theta, wires='t')
        np.testing.assert_allclose(qml.matrix(op.generator()), -0.5 * pauli)
        np.testing.assert_allclose(qml.matrix(op.adjoint()), qml.matrix(op).conj().T)
        np.testing.assert_allclose(qml.matrix(op.pow(2.5)[0]), gate.compute_matrix(2.5 * theta))
        with pytest.raises(DecompositionUndefinedError):
            gate.compute_decomposition(theta, wires='t')
    np.testing.assert_allclose(qml.matrix(PhaseShift(theta, wires='t').generator()), np.diag([0, 1]))
    for gate in (RX, RY, RZ, PhaseShift, U1):
        op = gate(theta, wires='t')
        np.testing.assert_allclose(qml.matrix(op.pow(2.5)[0]), gate.compute_matrix(2.5 * theta))

# === Segment 5 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as single
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, RX, RY, RZ, U1, U2, U3

def test_qsc_r1_complex_rx_ry_matrices_and_sparse_paths_s5_1():
    theta = 0.73 + 0.41j
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    assert abs(c.imag) > 0.05
    assert abs(s.imag) > 0.1
    references = ((RX, np.array([[c, -1j * s], [-1j * s, c]])), (RY, np.array([[c, -s], [s, c]])))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    for gate, expected in references:
        np.testing.assert_allclose(gate.compute_matrix(theta), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(gate.compute_sparse_matrix(theta, format='csc').toarray(), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qml.matrix(gate(theta, wires='t')) @ psi, expected @ psi, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, U2, U3

def expected_u3(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])

def test_qsc_r2_phaseshift_complex_action_eigvals_and_decomposition_s6_1():
    phi = 0.73
    expected = np.diag([1.0, np.exp(1j * phi)])
    actual = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(PhaseShift.compute_eigvals(phi), np.diag(expected), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(actual @ rho @ actual.conj().T, expected @ rho @ expected.conj().T, rtol=1e-06, atol=1e-07)
    assert abs((actual @ rho @ actual.conj().T)[0, 1].imag) > 0.1
    decomp = PhaseShift.compute_decomposition(phi, wires='target')
    reconstructed = np.eye(2, dtype=complex)
    for op in decomp:
        reconstructed = qml.matrix(op, wire_order=['target']) @ reconstructed
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
    phases = np.array([0.37, -0.73, 1.19])
    batched = np.asarray(PhaseShift.compute_matrix(phases))
    reference = np.array([np.diag([1, np.exp(1j * x)]) for x in phases])
    np.testing.assert_allclose(batched, reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(PhaseShift.compute_eigvals(phases), np.array([[1, np.exp(1j * x)] for x in phases]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_phase_entries_batch_decomposition_and_u2_boundary_s6_2():
    theta, phi, delta = (0.73, 0.37, -1.19)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    actual = np.asarray(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-07)
    assert abs(actual[0, 1].imag) > 0.1
    assert abs(actual[1, 0].imag) > 0.1
    reconstructed = np.eye(2, dtype=complex)
    for op in U3.compute_decomposition(theta, phi, delta, wires='target'):
        reconstructed = qml.matrix(op) @ reconstructed
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(actual @ rho @ actual.conj().T, expected @ rho @ expected.conj().T, rtol=1e-06, atol=1e-07)
    angles = np.array([0.37, 0.73, 1.19])
    batched = np.asarray(U3.compute_matrix(angles, angles + 0.2, angles - 0.4))
    reference = np.array([expected_u3(x, x + 0.2, x - 0.4) for x in angles])
    np.testing.assert_allclose(batched, reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U3.compute_matrix(np.pi / 2, phi, delta), U2.compute_matrix(phi, delta), rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, Rot, U2, U3

def expected_u3_s7(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])

def test_qsc_r2_rot_matrix_order_adjoint_and_complex_state_action_s7_1():
    phi, theta, omega = (0.37, 0.73, -1.19)
    rz_phi = np.diag(np.exp(np.array([-0.5j, 0.5j]) * phi))
    rz_omega = np.diag(np.exp(np.array([-0.5j, 0.5j]) * omega))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    ry_theta = np.array([[c, -s], [s, c]], dtype=complex)
    expected = rz_omega @ ry_theta @ rz_phi
    actual = np.asarray(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-07)
    np.testing.assert_allclose(qml.matrix(Rot(phi, theta, omega, wires='target').adjoint()), actual.conj().T, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    np.testing.assert_allclose(actual @ psi, expected @ psi, rtol=1e-06, atol=1e-07)
    assert abs((actual @ psi)[0].imag) > 0.01
    reconstructed = np.eye(2, dtype=complex)
    for op in Rot.compute_decomposition(phi, theta, omega, wires='target'):
        reconstructed = qml.matrix(op) @ reconstructed
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
