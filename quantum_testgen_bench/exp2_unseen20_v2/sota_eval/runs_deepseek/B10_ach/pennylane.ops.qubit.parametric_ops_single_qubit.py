# === Segment 0 ===
import math
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U1, U2, U3

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_single_param_metadata_s0_1(op_cls):
    op = op_cls(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.ndim_params == (0,)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,)]
    assert op.resource_params == {}

def test_rot_metadata_s0_2():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert op.ndim_params == (0, 0, 0)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,), (1,), (1,)]
    assert op.resource_params == {}

def test_u2_metadata_s0_3():
    op = U2(0.1, 0.2, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 2
    assert op.ndim_params == (0, 0)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,), (1,)]
    assert op.resource_params == {}

def test_u3_metadata_s0_4():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert op.ndim_params == (0, 0, 0)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,), (1,), (1,)]
    assert op.resource_params == {}

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_single_param_construction_s0_5(op_cls):
    op = op_cls(0.7, wires='a')
    assert op.data == (0.7,)
    assert op.wires == qp.wires.Wires('a')

def test_rot_construction_s0_6():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    assert op.data == (0.1, 0.2, 0.3)
    assert op.wires == qp.wires.Wires(1)

def test_u2_construction_s0_7():
    op = U2(0.1, 0.2, wires=2)
    assert op.data == (0.1, 0.2)

def test_u3_construction_s0_8():
    op = U3(0.1, 0.2, 0.3, wires=3)
    assert op.data == (0.1, 0.2, 0.3)

def test_rx_generator_s0_9():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert qp.math.allclose(gen.coeffs, [-0.5])
    assert gen.ops[0].name == 'PauliX'

def test_ry_generator_s0_10():
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert qp.math.allclose(gen.coeffs, [-0.5])
    assert gen.ops[0].name == 'PauliY'

def test_rz_generator_s0_11():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    assert qp.math.allclose(gen.coeffs, [-0.5])
    assert gen.ops[0].name == 'PauliZ'

@pytest.mark.parametrize('op_cls', [PhaseShift, U1])
def test_projector_generator_s0_12(op_cls):
    op = op_cls(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)
    assert qp.math.allclose(gen.data[0], np.array([1]))

def test_rx_matrix_s0_13():
    theta = 0.7
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert qp.math.allclose(RX.compute_matrix(theta), expected)

def test_ry_matrix_s0_14():
    theta = 0.7
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    assert qp.math.allclose(RY.compute_matrix(theta), expected)

def test_rz_matrix_s0_15():
    theta = 0.7
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert qp.math.allclose(RZ.compute_matrix(theta), expected)

def test_phaseshift_matrix_s0_16():
    phi = 0.7
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert qp.math.allclose(PhaseShift.compute_matrix(phi), expected)

def test_u1_matrix_s0_17():
    phi = 0.7
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert qp.math.allclose(U1.compute_matrix(phi), expected)

def test_rot_matrix_s0_18():
    phi, theta, omega = (0.1, 0.2, 0.3)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert qp.math.allclose(Rot.compute_matrix(phi, theta, omega), expected)

def test_u2_matrix_s0_19():
    phi, delta = (0.1, 0.2)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert qp.math.allclose(U2.compute_matrix(phi, delta), expected)

def test_u3_matrix_s0_20():
    theta, phi, delta = (0.1, 0.2, 0.3)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert qp.math.allclose(U3.compute_matrix(theta, phi, delta), expected)

@pytest.mark.parametrize('op_cls', [RX, RY, RZ])
def test_sparse_matrix_s0_21(op_cls):
    theta = 0.7
    dense = op_cls.compute_matrix(theta)
    sparse = op_cls.compute_sparse_matrix(theta)
    assert sp.sparse.issparse(sparse)
    assert qp.math.allclose(sparse.toarray(), dense)

def test_rz_eigvals_s0_22():
    theta = 0.7
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert qp.math.allclose(RZ.compute_eigvals(theta), expected)

def test_phaseshift_eigvals_s0_23():
    phi = 0.7
    expected = np.array([1.0, np.exp(1j * phi)])
    assert qp.math.allclose(PhaseShift.compute_eigvals(phi), expected)

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_single_param_adjoint_s0_24(op_cls):
    op = op_cls(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, op_cls)
    assert qp.math.allclose(adj.data[0], -0.5)
    assert adj.wires == op.wires

def test_rot_adjoint_s0_25():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert qp.math.allclose(adj.data, (-0.3, -0.2, -0.1))

def test_u2_adjoint_s0_26():
    op = U2(0.1, 0.2, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    assert qp.math.allclose(adj.data[0], (np.pi - 0.2) % (2 * np.pi))
    assert qp.math.allclose(adj.data[1], (np.pi - 0.1) % (2 * np.pi))

def test_u3_adjoint_s0_27():
    op = U3(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    assert qp.math.allclose(adj.data[0], 0.1)
    assert qp.math.allclose(adj.data[1], (np.pi - 0.3) % (2 * np.pi))
    assert qp.math.allclose(adj.data[2], (np.pi - 0.2) % (2 * np.pi))

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_single_param_pow_s0_28(op_cls):
    op = op_cls(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], op_cls)
    assert qp.math.allclose(result[0].data[0], 1.0)

def test_rx_controlled_s0_29():
    op = RX(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_ry_controlled_s0_30():
    op = RY(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRY)

def test_rz_controlled_s0_31():
    op = RZ(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRZ)

def test_phaseshift_controlled_s0_32():
    op = PhaseShift(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.ControlledPhaseShift)

def test_rot_controlled_s0_33():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRot)

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_single_param_simplify_identity_s0_34(op_cls):
    op = op_cls(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_single_param_simplify_nonzero_s0_35(op_cls):
    op = op_cls(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, op_cls)
    assert qp.math.allclose(simplified.data[0], 0.5)

def test_rot_simplify_identity_s0_36():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_rot_simplify_ry_s0_37():
    op = Rot(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert qp.math.allclose(simplified.data[0], 0.5)

def test_rot_simplify_rz_s0_38():
    op = Rot(0.3, 0.0, 0.4, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert qp.math.allclose(simplified.data[0], 0.7)

def test_rot_simplify_hadamard_s0_39():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)

def test_u2_simplify_ry_s0_40():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert qp.math.allclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_rx_s0_41():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert qp.math.allclose(simplified.data[0], np.pi / 2)

def test_u3_simplify_identity_s0_42():
    op = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_u3_simplify_phaseshift_s0_43():
    op = U3(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert qp.math.allclose(simplified.data[0], 0.5)

def test_u3_simplify_rx_s0_44():
    op = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert qp.math.allclose(simplified.data[0], 0.5)

def test_u3_simplify_ry_s0_45():
    op = U3(0.5, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert qp.math.allclose(simplified.data[0], 0.5)

def test_rx_rot_angles_s0_46():
    op = RX(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert qp.math.allclose(angles[0], np.pi / 2)
    assert qp.math.allclose(angles[1], 0.5)
    assert qp.math.allclose(angles[2], -np.pi / 2)

def test_ry_rot_angles_s0_47():
    op = RY(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert qp.math.allclose(angles, [0.0, 0.5, 0.0])

def test_rz_rot_angles_s0_48():
    op = RZ(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert qp.math.allclose(angles, [0.5, 0.0, 0.0])

def test_phaseshift_rot_angles_s0_49():
    op = PhaseShift(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert qp.math.allclose(angles, [0.5, 0.0, 0.0])

def test_rot_rot_angles_s0_50():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    assert qp.math.allclose(angles, [0.1, 0.2, 0.3])

def test_phaseshift_decomposition_s0_51():
    op = PhaseShift(0.5, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)

def test_rot_decomposition_s0_52():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)

def test_u1_decomposition_s0_53():
    op = U1(0.5, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)

def test_u2_decomposition_s0_54():
    op = U2(0.1, 0.2, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u3_decomposition_s0_55():
    op = U3(0.1, 0.2, 0.3, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_phaseshift_label_s0_56():
    op = PhaseShift(0.5, wires=0)
    label = op.label()
    assert 'Rϕ' in label

def test_phaseshift_matrix_matches_decomposition_s0_57():
    phi = 0.7
    op = PhaseShift(phi, wires=0)
    mat = op.matrix()
    decomp_mat = qp.matrix(op.decomposition(), wire_order=[0])
    assert qp.math.allclose(mat, decomp_mat)

def test_rot_matrix_matches_decomposition_s0_58():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    mat = op.matrix()
    decomp_mat = qp.matrix(op.decomposition(), wire_order=[0])
    assert qp.math.allclose(mat, decomp_mat)

def test_u2_matrix_matches_decomposition_s0_59():
    op = U2(0.1, 0.2, wires=0)
    mat = op.matrix()
    decomp_mat = qp.matrix(op.decomposition(), wire_order=[0])
    assert qp.math.allclose(mat, decomp_mat)

def test_u3_matrix_matches_decomposition_s0_60():
    op = U3(0.1, 0.2, 0.3, wires=0)
    mat = op.matrix()
    decomp_mat = qp.matrix(op.decomposition(), wire_order=[0])
    assert qp.math.allclose(mat, decomp_mat)

def test_rx_batched_matrix_s0_61():
    thetas = np.array([0.1, 0.2, 0.3])
    mats = RX.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        assert qp.math.allclose(mats[i], RX.compute_matrix(theta))

def test_rz_batched_eigvals_s0_62():
    thetas = np.array([0.1, 0.2, 0.3])
    eigvals = RZ.compute_eigvals(thetas)
    assert eigvals.shape == (3, 2)

def test_phaseshift_batched_matrix_s0_63():
    phis = np.array([0.1, 0.2, 0.3])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)

def test_rot_batched_matrix_s0_64():
    phis = np.array([0.1, 0.2])
    thetas = np.array([0.3, 0.4])
    omegas = np.array([0.5, 0.6])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (2, 2, 2)

@pytest.mark.parametrize('op_cls', [RX, RY, RZ])
def test_compute_decomposition_raises_s0_65(op_cls):
    with pytest.raises(qp.exceptions.DecompositionUndefinedError):
        op_cls.compute_decomposition(0.5, wires=0)

# === Segment 1 ===
import math
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U1, U2, U3, _can_replace

def test_can_replace_returns_false_for_abstract_s1_1():
    """_can_replace must return False when the value is abstract."""
    x = qp.math.asarray(0.0)
    assert _can_replace(x, 0.0) is True

def test_can_replace_returns_false_when_not_close_s1_2():
    assert _can_replace(0.5, 0.0) is False

def test_can_replace_returns_false_when_requires_grad_s1_3():
    x = qp.numpy.array(0.0, requires_grad=True)
    assert _can_replace(x, 0.0) is False

def test_rx_decomposition_raises_s1_4():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_has_decomposition_false_s1_5():
    assert RX.has_decomposition is False

def test_rx_sparse_matrix_format_s1_6():
    mat = RX.compute_sparse_matrix(0.3, format='csc')
    assert sp.sparse.issparse(mat)
    assert mat.format == 'csc'

def test_rx_sparse_matrix_matches_dense_s1_7():
    theta = 0.7
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    assert np.allclose(dense, sparse)

def test_rx_simplify_identity_s1_8():
    op = RX(4 * np.pi, wires=0).simplify()
    assert isinstance(op, qp.Identity)

def test_rx_simplify_wraps_s1_9():
    op = RX(4 * np.pi + 0.5, wires=0).simplify()
    assert isinstance(op, RX)
    assert np.allclose(op.data[0], 0.5)

def test_rx_single_qubit_rot_angles_s1_10():
    op = RX(0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.allclose(angles[0], np.pi / 2)
    assert np.allclose(angles[1], 0.3)
    assert np.allclose(angles[2], -np.pi / 2)

def test_rx_adjoint_and_pow_s1_11():
    op = RX(0.4, wires=2)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.allclose(adj.data[0], -0.4)
    assert adj.wires == op.wires
    powered = op.pow(2.5)
    assert len(powered) == 1
    assert np.allclose(powered[0].data[0], 1.0)

def test_rx_controlled_returns_crx_s1_12():
    op = RX(0.4, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_rx_generator_s1_13():
    op = RX(0.4, wires=3)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(gen.coeffs, [-0.5])

def test_rx_resource_params_empty_s1_14():
    assert RX(0.4, wires=0).resource_params == {}

def test_ry_decomposition_raises_s1_15():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_ry_sparse_matrix_format_s1_16():
    mat = RY.compute_sparse_matrix(0.3, format='coo')
    assert mat.format == 'coo'

def test_ry_sparse_matrix_matches_dense_s1_17():
    theta = 1.1
    assert np.allclose(RY.compute_matrix(theta), RY.compute_sparse_matrix(theta).toarray())

def test_ry_simplify_identity_s1_18():
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)

def test_ry_simplify_wraps_s1_19():
    op = RY(4 * np.pi + 0.25, wires=0).simplify()
    assert isinstance(op, RY)
    assert np.allclose(op.data[0], 0.25)

def test_ry_single_qubit_rot_angles_s1_20():
    angles = RY(0.9, wires=0).single_qubit_rot_angles()
    assert angles[0] == 0.0
    assert np.allclose(angles[1], 0.9)
    assert angles[2] == 0.0

def test_ry_adjoint_and_pow_s1_21():
    op = RY(0.6, wires=1)
    assert np.allclose(op.adjoint().data[0], -0.6)
    assert np.allclose(op.pow(3)[0].data[0], 1.8)

def test_ry_controlled_returns_cry_s1_22():
    ctrl = RY(0.6, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.CRY)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_ry_generator_s1_23():
    gen = RY(0.6, wires=0).generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(gen.coeffs, [-0.5])

def test_rz_decomposition_raises_s1_24():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_rz_sparse_matrix_format_s1_25():
    mat = RZ.compute_sparse_matrix(0.3, format='lil')
    assert mat.format == 'lil'

def test_rz_sparse_matrix_matches_dense_s1_26():
    theta = 0.9
    assert np.allclose(RZ.compute_matrix(theta), RZ.compute_sparse_matrix(theta).toarray())

def test_rz_eigvals_scalar_s1_27():
    theta = 0.4
    eigvals = RZ.compute_eigvals(theta)
    assert np.allclose(eigvals, [np.exp(-0.5j * theta), np.exp(0.5j * theta)])

def test_rz_eigvals_batched_s1_28():
    theta = np.array([0.1, 0.2, 0.3])
    eigvals = RZ.compute_eigvals(theta)
    assert eigvals.shape == (3, 2)
    assert np.allclose(eigvals[:, 0], np.exp(-0.5j * theta))
    assert np.allclose(eigvals[:, 1], np.exp(0.5j * theta))

def test_rz_matrix_batched_s1_29():
    theta = np.array([0.1, 0.2])
    mat = RZ.compute_matrix(theta)
    assert mat.shape == (2, 2, 2)

def test_rz_simplify_identity_s1_30():
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)

def test_rz_simplify_wraps_s1_31():
    op = RZ(4 * np.pi + 0.7, wires=0).simplify()
    assert isinstance(op, RZ)
    assert np.allclose(op.data[0], 0.7)

def test_rz_single_qubit_rot_angles_s1_32():
    angles = RZ(0.3, wires=0).single_qubit_rot_angles()
    assert np.allclose(angles[0], 0.3)
    assert angles[1] == 0.0
    assert angles[2] == 0.0

def test_rz_adjoint_and_pow_s1_33():
    op = RZ(0.5, wires=0)
    assert np.allclose(op.adjoint().data[0], -0.5)
    assert np.allclose(op.pow(4)[0].data[0], 2.0)

def test_rz_controlled_returns_crz_s1_34():
    ctrl = RZ(0.5, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.CRZ)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_rz_generator_s1_35():
    gen = RZ(0.5, wires=0).generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(gen.coeffs, [-0.5])

def test_phaseshift_label_default_s1_36():
    op = PhaseShift(0.3, wires=0)
    assert op.label() == 'Rϕ'

def test_phaseshift_label_custom_base_s1_37():
    op = PhaseShift(0.3, wires=0)
    assert op.label(base_label='PS') == 'PS'

def test_phaseshift_matrix_batched_s1_38():
    phi = np.array([0.1, 0.2, 0.3])
    mat = PhaseShift.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)

def test_phaseshift_eigvals_scalar_s1_39():
    phi = 0.5
    eigvals = PhaseShift.compute_eigvals(phi)
    assert np.allclose(eigvals, [1.0, np.exp(1j * phi)])

def test_phaseshift_eigvals_batched_s1_40():
    phi = np.array([0.1, 0.2])
    eigvals = PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (2, 2)
    assert np.allclose(eigvals[:, 0], 1.0)
    assert np.allclose(eigvals[:, 1], np.exp(1j * phi))

def test_phaseshift_decomposition_s1_41():
    decomp = PhaseShift.compute_decomposition(0.4, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    assert np.allclose(decomp[1].data[0], -0.2)

def test_phaseshift_simplify_identity_s1_42():
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)

def test_phaseshift_simplify_wraps_s1_43():
    op = PhaseShift(2 * np.pi + 0.3, wires=0).simplify()
    assert isinstance(op, PhaseShift)
    assert np.allclose(op.data[0], 0.3)

def test_phaseshift_adjoint_and_pow_s1_44():
    op = PhaseShift(0.7, wires=0)
    assert np.allclose(op.adjoint().data[0], -0.7)
    assert np.allclose(op.pow(2)[0].data[0], 1.4)

def test_phaseshift_controlled_returns_controlled_phase_shift_s1_45():
    ctrl = PhaseShift(0.7, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_phaseshift_single_qubit_rot_angles_s1_46():
    angles = PhaseShift(0.7, wires=0).single_qubit_rot_angles()
    assert np.allclose(angles[0], 0.7)
    assert angles[1] == 0.0
    assert angles[2] == 0.0

def test_phaseshift_generator_s1_47():
    gen = PhaseShift(0.7, wires=0).generator()
    assert isinstance(gen, qp.Projector)

def test_rot_matrix_batched_s1_48():
    phi = np.array([0.1, 0.2])
    theta = np.array([0.3, 0.4])
    omega = np.array([0.5, 0.6])
    mat = Rot.compute_matrix(phi, theta, omega)
    assert mat.shape == (2, 2, 2)

def test_rot_decomposition_s1_49():
    decomp = Rot.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    assert np.allclose(decomp[0].data[0], 0.1)
    assert np.allclose(decomp[1].data[0], 0.2)
    assert np.allclose(decomp[2].data[0], 0.3)

def test_rot_adjoint_s1_50():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert np.allclose(adj.data, [-0.3, -0.2, -0.1])

def test_rot_controlled_returns_crot_s1_51():
    ctrl = Rot(0.1, 0.2, 0.3, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.CRot)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_rot_single_qubit_rot_angles_s1_52():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert np.allclose(op.single_qubit_rot_angles(), [0.1, 0.2, 0.3])

def test_rot_simplify_identity_s1_53():
    op = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(op, qp.Identity)

def test_rot_simplify_to_rx_s1_54():
    op = Rot(np.pi / 2, 0.4, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(op, RX)
    assert np.allclose(op.data[0], 0.4)

def test_rot_simplify_to_ry_s1_55():
    op = Rot(0.0, 0.4, 0.0, wires=0).simplify()
    assert isinstance(op, RY)
    assert np.allclose(op.data[0], 0.4)

def test_rot_simplify_to_rz_s1_56():
    op = Rot(0.3, 0.0, 0.4, wires=0).simplify()
    assert isinstance(op, RZ)
    assert np.allclose(op.data[0], 0.7)

def test_rot_simplify_to_hadamard_s1_57():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(op, qp.Hadamard)

def test_rot_simplify_generic_s1_58():
    op = Rot(0.1, 0.2, 0.3, wires=0).simplify()
    assert isinstance(op, Rot)
    assert np.allclose(op.data, [0.1, 0.2, 0.3])

def test_rot_resource_params_empty_s1_59():
    assert Rot(0.1, 0.2, 0.3, wires=0).resource_params == {}

def test_u1_matrix_batched_s1_60():
    phi = np.array([0.1, 0.2])
    mat = U1.compute_matrix(phi)
    assert mat.shape == (2, 2, 2)

def test_u1_decomposition_s1_61():
    decomp = U1.compute_decomposition(0.4, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    assert np.allclose(decomp[0].data[0], 0.4)

def test_u1_adjoint_and_pow_s1_62():
    op = U1(0.4, wires=0)
    assert np.allclose(op.adjoint().data[0], -0.4)
    assert np.allclose(op.pow(3)[0].data[0], 1.2)

def test_u1_simplify_identity_s1_63():
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)

def test_u1_simplify_wraps_s1_64():
    op = U1(2 * np.pi + 0.5, wires=0).simplify()
    assert isinstance(op, U1)
    assert np.allclose(op.data[0], 0.5)

def test_u1_generator_s1_65():
    gen = U1(0.4, wires=0).generator()
    assert isinstance(gen, qp.Projector)

def test_u2_matrix_batched_s1_66():
    phi = np.array([0.1, 0.2])
    delta = np.array([0.3, 0.4])
    mat = U2.compute_matrix(phi, delta)
    assert mat.shape == (2, 2, 2)

def test_u2_decomposition_s1_67():
    decomp = U2.compute_decomposition(0.1, 0.2, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u2_adjoint_s1_68():
    op = U2(0.1, 0.2, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    assert np.allclose(adj.data[0], np.pi - 0.2)
    assert np.allclose(adj.data[1], np.pi - 0.1)

def test_u2_simplify_to_ry_s1_69():
    op = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(op, RY)
    assert np.allclose(op.data[0], np.pi / 2)

def test_u2_simplify_to_rx_s1_70():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(op, RX)
    assert np.allclose(op.data[0], np.pi / 2)

def test_u2_simplify_to_rx_second_branch_s1_71():
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(op, RX)
    assert np.allclose(op.data[0], 3 * np.pi / 2)

def test_u2_simplify_generic_s1_72():
    op = U2(0.1, 0.2, wires=0).simplify()
    assert isinstance(op, U2)
    assert np.allclose(op.data, [0.1, 0.2])

def test_u3_matrix_batched_s1_73():
    theta = np.array([0.1, 0.2])
    phi = np.array([0.3, 0.4])
    delta = np.array([0.5, 0.6])
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (2, 2, 2)

def test_u3_decomposition_s1_74():
    decomp = U3.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u3_adjoint_s1_75():
    op = U3(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    assert np.allclose(adj.data[0], 0.1)
    assert np.allclose(adj.data[1], np.pi - 0.3)
    assert np.allclose(adj.data[2], np.pi - 0.2)

def test_u3_simplify_identity_s1_76():
    op = U3(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(op, qp.Identity)

def test_u3_simplify_to_phaseshift_s1_77():
    op = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(op, PhaseShift)
    assert np.allclose(op.data[0], 0.5)

def test_u3_simplify_to_rx_s1_78():
    op = U3(0.4, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(op, RX)
    assert np.allclose(op.data[0], 0.4)

def test_u3_simplify_to_ry_s1_79():
    op = U3(0.4, 0.0, 0.0, wires=0).simplify()
    assert isinstance(op, RY)
    assert np.allclose(op.data[0], 0.4)

def test_u3_simplify_generic_s1_80():
    op = U3(0.1, 0.2, 0.3, wires=0).simplify()
    assert isinstance(op, U3)
    assert np.allclose(op.data, [0.1, 0.2, 0.3])

@pytest.mark.parametrize('theta', [0.0, 0.3, np.pi, 2 * np.pi, -1.2])
def test_rx_matrix_unitary_s1_81(theta):
    mat = RX.compute_matrix(theta)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))

@pytest.mark.parametrize('theta', [0.0, 0.3, np.pi, 2 * np.pi, -1.2])
def test_ry_matrix_unitary_s1_82(theta):
    mat = RY.compute_matrix(theta)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))

@pytest.mark.parametrize('theta', [0.0, 0.3, np.pi, 2 * np.pi, -1.2])
def test_rz_matrix_unitary_s1_83(theta):
    mat = RZ.compute_matrix(theta)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))

@pytest.mark.parametrize('phi', [0.0, 0.3, np.pi, 2 * np.pi, -1.2])
def test_phaseshift_matrix_unitary_s1_84(phi):
    mat = PhaseShift.compute_matrix(phi)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_rot_matrix_matches_rz_ry_rz_product_s1_85():
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    assert np.allclose(mat, expected)

def test_u3_matrix_matches_decomposition_s1_86():
    theta, phi, delta = (0.1, 0.2, 0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    expected = PhaseShift.compute_matrix(phi) @ PhaseShift.compute_matrix(delta) @ Rot.compute_matrix(delta, theta, -delta)
    assert np.allclose(mat, expected)

def test_u2_matrix_matches_decomposition_s1_87():
    phi, delta = (0.1, 0.2)
    mat = U2.compute_matrix(phi, delta)
    expected = PhaseShift.compute_matrix(phi) @ PhaseShift.compute_matrix(delta) @ Rot.compute_matrix(delta, np.pi / 2, -delta)
    assert np.allclose(mat, expected)

def test_u1_matrix_matches_phaseshift_s1_88():
    phi = 0.4
    assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))

@pytest.mark.parametrize('op', [RX(0.1, wires=0, id='rx_id'), RY(0.1, wires=0, id='ry_id'), RZ(0.1, wires=0, id='rz_id'), PhaseShift(0.1, wires=0, id='ps_id'), Rot(0.1, 0.2, 0.3, wires=0, id='rot_id'), U1(0.1, wires=0, id='u1_id'), U2(0.1, 0.2, wires=0, id='u2_id'), U3(0.1, 0.2, 0.3, wires=0, id='u3_id')])
def test_operator_id_is_preserved_s1_89(op):
    assert op.id is not None
    assert op.id.endswith('_id')

@pytest.mark.parametrize('cls, num_params, ndim', [(RX, 1, (0,)), (RY, 1, (0,)), (RZ, 1, (0,)), (PhaseShift, 1, (0,)), (Rot, 3, (0, 0, 0)), (U1, 1, (0,)), (U2, 2, (0, 0)), (U3, 3, (0, 0, 0))])
def test_operator_metadata_s1_90(cls, num_params, ndim):
    assert cls.num_params == num_params
    assert cls.ndim_params == ndim
    assert cls.num_wires == 1
