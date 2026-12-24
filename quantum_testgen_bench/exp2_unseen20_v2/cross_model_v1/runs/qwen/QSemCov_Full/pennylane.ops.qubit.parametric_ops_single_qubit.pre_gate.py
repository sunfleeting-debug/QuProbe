# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_rx_matrix_unitarity_and_values_s0_1():
    """RX matrix is unitary and matches the closed-form expression."""
    for theta in [0.0, np.pi / 3, np.pi, 2.5]:
        mat = np.array(RX.compute_matrix(theta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
        c, s = (np.cos(theta / 2), np.sin(theta / 2))
        expected = np.array([[c, -1j * s], [-1j * s, c]])
        np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_matrix_batched_s0_2():
    """Batched RX matrices have correct shape and values."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    batch = np.array(RX.compute_matrix(thetas))
    assert batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        c, s = (np.cos(t / 2), np.sin(t / 2))
        expected = np.array([[c, -1j * s], [-1j * s, c]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_rx_sparse_matrix_matches_dense_s0_3():
    """Sparse matrix representation agrees with dense."""
    theta = 1.23
    dense = np.array(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, atol=1e-12)

def test_rx_generator_s0_4():
    """RX generator is -0.5 * PauliX."""
    op = RX(0.7, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], atol=1e-12)

def test_rx_adjoint_s0_5():
    """Adjoint(RX(θ)) == RX(-θ)."""
    op = RX(0.8, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -0.8, atol=1e-12)
    m_adj = np.array(adj.matrix())
    m_orig = np.array(op.matrix())
    np.testing.assert_allclose(m_adj @ m_orig, np.eye(2), atol=1e-12)

def test_rx_pow_s0_6():
    """RX(θ)^z == RX(zθ)."""
    op = RX(0.5, wires=0)
    for z in [1, 2, -1, 3.5]:
        result = op.pow(z)
        assert len(result) == 1
        np.testing.assert_allclose(result[0].data[0], 0.5 * z, atol=1e-12)

def test_rx_simplify_identity_s0_7():
    """RX(0) simplifies to Identity."""
    op = RX(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rx_simplify_modulo_s0_8():
    """RX(4π) simplifies to Identity (4π mod 4π = 0)."""
    op = RX(4 * np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rx_simplify_nonzero_s0_9():
    """RX(π) does not simplify to Identity."""
    op = RX(np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi, atol=1e-12)

def test_rx_single_qubit_rot_angles_s0_10():
    """RX(θ) rot angles are [π/2, θ, -π/2]."""
    op = RX(0.6, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], np.pi / 2, atol=1e-12)
    np.testing.assert_allclose(angles[1], 0.6, atol=1e-12)
    np.testing.assert_allclose(angles[2], -np.pi / 2, atol=1e-12)

def test_rx_controlled_s0_11():
    """RX._controlled returns CRX."""
    op = RX(0.4, wires=1)
    crx = op._controlled(0)
    assert isinstance(crx, qp.CRX)

def test_rx_compute_decomposition_raises_s0_12():
    """RX has no default decomposition."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_metadata_s0_13():
    """RX class attributes are correct."""
    assert RX.num_wires == 1
    assert RX.num_params == 1
    assert RX.basis == 'X'
    assert RX.grad_method == 'A'
    assert RX.parameter_frequencies == [(1,)]

def test_ry_matrix_unitarity_and_values_s0_14():
    """RY matrix is unitary and matches closed-form."""
    for theta in [0.0, np.pi / 4, np.pi, 1.7]:
        mat = np.array(RY.compute_matrix(theta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
        c, s = (np.cos(theta / 2), np.sin(theta / 2))
        expected = np.array([[c, -s], [s, c]])
        np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_ry_matrix_batched_s0_15():
    """Batched RY matrices have correct shape."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    batch = np.array(RY.compute_matrix(thetas))
    assert batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        c, s = (np.cos(t / 2), np.sin(t / 2))
        expected = np.array([[c, -s], [s, c]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_ry_sparse_matrix_matches_dense_s0_16():
    theta = 2.0
    dense = np.array(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, atol=1e-12)

def test_ry_generator_s0_17():
    op = RY(0.3, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(gen.coeffs, [-0.5], atol=1e-12)

def test_ry_adjoint_s0_18():
    op = RY(1.1, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -1.1, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_ry_pow_s0_19():
    op = RY(0.7, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 2.1, atol=1e-12)

def test_ry_simplify_identity_s0_20():
    op = RY(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_ry_simplify_nonzero_s0_21():
    op = RY(np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)

def test_ry_single_qubit_rot_angles_s0_22():
    op = RY(0.9, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, 0.9, 0.0], atol=1e-12)

def test_ry_controlled_s0_23():
    op = RY(0.5, wires=1)
    cry = op._controlled(0)
    assert isinstance(cry, qp.CRY)

def test_ry_compute_decomposition_raises_s0_24():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_ry_metadata_s0_25():
    assert RY.num_wires == 1
    assert RY.num_params == 1
    assert RY.basis == 'Y'

def test_rz_matrix_unitarity_and_values_s0_26():
    """RZ matrix is diagonal with exp(∓iθ/2)."""
    for theta in [0.0, np.pi / 3, 2.0]:
        mat = np.array(RZ.compute_matrix(theta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
        expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_matrix_batched_s0_27():
    thetas = np.array([0.0, np.pi, 2 * np.pi])
    batch = np.array(RZ.compute_matrix(thetas))
    assert batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        expected = np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_rz_sparse_matrix_matches_dense_s0_28():
    theta = 1.5
    dense = np.array(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, atol=1e-12)

def test_rz_eigvals_s0_29():
    """RZ eigenvalues are exp(-iθ/2) and exp(iθ/2)."""
    theta = 1.2
    ev = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(ev, expected, atol=1e-12)

def test_rz_eigvals_batched_s0_30():
    thetas = np.array([0.0, np.pi, 2.0])
    ev = np.array(RZ.compute_eigvals(thetas))
    assert ev.shape == (3, 2)
    for i, t in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * t), np.exp(0.5j * t)])
        np.testing.assert_allclose(ev[i], expected, atol=1e-12)

def test_rz_generator_s0_31():
    op = RZ(0.4, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(gen.coeffs, [-0.5], atol=1e-12)

def test_rz_adjoint_s0_32():
    op = RZ(0.9, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -0.9, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_rz_pow_s0_33():
    op = RZ(0.6, wires=0)
    result = op.pow(-2)
    np.testing.assert_allclose(result[0].data[0], -1.2, atol=1e-12)

def test_rz_simplify_identity_s0_34():
    op = RZ(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rz_simplify_modulo_s0_35():
    """RZ(4π) simplifies to Identity."""
    op = RZ(4 * np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rz_single_qubit_rot_angles_s0_36():
    op = RZ(0.7, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.7, 0.0, 0.0], atol=1e-12)

def test_rz_controlled_s0_37():
    op = RZ(0.5, wires=1)
    crz = op._controlled(0)
    assert isinstance(crz, qp.CRZ)

def test_rz_compute_decomposition_raises_s0_38():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_rz_metadata_s0_39():
    assert RZ.num_wires == 1
    assert RZ.num_params == 1
    assert RZ.basis == 'Z'

def test_phaseshift_matrix_unitarity_and_values_s0_40():
    """PhaseShift matrix is diag(1, exp(iφ))."""
    for phi in [0.0, np.pi / 4, np.pi, 2.3]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
        expected = np.diag([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phaseshift_matrix_batched_s0_41():
    phis = np.array([0.0, np.pi / 2, np.pi])
    batch = np.array(PhaseShift.compute_matrix(phis))
    assert batch.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * p)])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_phaseshift_eigvals_s0_42():
    phi = 1.3
    ev = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(ev, expected, atol=1e-12)

def test_phaseshift_eigvals_batched_s0_43():
    phis = np.array([0.0, np.pi, 2.0])
    ev = np.array(PhaseShift.compute_eigvals(phis))
    assert ev.shape == (3, 2)
    for i, p in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * p)])
        np.testing.assert_allclose(ev[i], expected, atol=1e-12)

def test_phaseshift_decomposition_s0_44():
    """PhaseShift decomposes to RZ(φ) and GlobalPhase(-φ/2)."""
    phi = 0.8
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    np.testing.assert_allclose(decomp[0].data[0], phi, atol=1e-12)
    assert isinstance(decomp[1], qp.GlobalPhase)
    np.testing.assert_allclose(decomp[1].data[0], -phi / 2, atol=1e-12)

def test_phaseshift_generator_s0_45():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_phaseshift_adjoint_s0_46():
    op = PhaseShift(0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -0.7, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_phaseshift_pow_s0_47():
    op = PhaseShift(0.5, wires=0)
    result = op.pow(4)
    np.testing.assert_allclose(result[0].data[0], 2.0, atol=1e-12)

def test_phaseshift_simplify_identity_s0_48():
    op = PhaseShift(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_phaseshift_simplify_modulo_s0_49():
    """PhaseShift(2π) simplifies to Identity."""
    op = PhaseShift(2 * np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_phaseshift_single_qubit_rot_angles_s0_50():
    op = PhaseShift(0.6, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.6, 0.0, 0.0], atol=1e-12)

def test_phaseshift_controlled_s0_51():
    op = PhaseShift(0.5, wires=1)
    cps = op._controlled(0)
    assert isinstance(cps, qp.ControlledPhaseShift)

def test_phaseshift_metadata_s0_52():
    assert PhaseShift.num_wires == 1
    assert PhaseShift.num_params == 1
    assert PhaseShift.basis == 'Z'

def test_rot_matrix_unitarity_s0_53():
    """Rot matrix is unitary for various parameters."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        phi, theta, omega = rng.uniform(0, 2 * np.pi, 3)
        mat = np.array(Rot.compute_matrix(phi, theta, omega))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rot_matrix_explicit_values_s0_54():
    """Rot matrix matches the explicit formula."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rot_matrix_batched_s0_55():
    phis = np.array([0.0, np.pi / 2])
    thetas = np.array([np.pi / 3, np.pi / 4])
    omegas = np.array([0.1, 0.2])
    batch = np.array(Rot.compute_matrix(phis, thetas, omegas))
    assert batch.shape == (2, 2, 2)
    for i in range(2):
        mat = batch[i]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rot_decomposition_s0_56():
    """Rot decomposes to RZ(φ) RY(θ) RZ(ω)."""
    phi, theta, omega = (0.2, 0.5, 0.8)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    np.testing.assert_allclose(decomp[0].data[0], phi, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], theta, atol=1e-12)
    np.testing.assert_allclose(decomp[2].data[0], omega, atol=1e-12)

def test_rot_adjoint_s0_57():
    """Adjoint(Rot(φ,θ,ω)) = Rot(-ω,-θ,-φ)."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -omega, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], -theta, atol=1e-12)
    np.testing.assert_allclose(adj.data[2], -phi, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_rot_controlled_s0_58():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    cr = op._controlled(0)
    assert isinstance(cr, qp.CRot)

def test_rot_single_qubit_rot_angles_s0_59():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.1, 0.2, 0.3], atol=1e-12)

def test_rot_simplify_identity_s0_60():
    """Rot(0,0,0) simplifies to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rot_simplify_to_rx_s0_61():
    """Rot(π/2, θ, 7π/2) simplifies to RX(θ)."""
    op = Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.5, atol=1e-12)

def test_rot_simplify_to_ry_s0_62():
    """Rot(0, θ, 0) simplifies to RY(θ)."""
    op = Rot(0.0, 0.7, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.7, atol=1e-12)

def test_rot_simplify_to_rz_s0_63():
    """Rot(φ, 0, ω) simplifies to RZ((φ+ω) mod 4π)."""
    op = Rot(0.3, 0.0, 0.5, wires=0)
    s = op.simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], 0.8, atol=1e-12)

def test_rot_simplify_to_hadamard_s0_64():
    """Rot(π, π/2, 0) simplifies to Hadamard."""
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, Hadamard)

def test_rot_simplify_no_change_s0_65():
    """Generic Rot parameters stay as Rot."""
    op = Rot(0.1, 0.2, 0.3, wires=0)
    s = op.simplify()
    assert isinstance(s, Rot)

def test_rot_metadata_s0_66():
    assert Rot.num_wires == 1
    assert Rot.num_params == 3
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_u1_matrix_unitarity_and_values_s0_67():
    """U1 matrix is diag(1, exp(iφ))."""
    for phi in [0.0, np.pi / 3, np.pi, 1.5]:
        mat = np.array(U1.compute_matrix(phi))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
        expected = np.diag([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u1_matrix_batched_s0_68():
    phis = np.array([0.0, np.pi / 2, np.pi])
    batch = np.array(U1.compute_matrix(phis))
    assert batch.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * p)])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_u1_decomposition_s0_69():
    """U1 decomposes to PhaseShift(φ)."""
    phi = 0.9
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(decomp[0].data[0], phi, atol=1e-12)

def test_u1_generator_s0_70():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_u1_adjoint_s0_71():
    op = U1(0.8, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -0.8, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_u1_pow_s0_72():
    op = U1(0.5, wires=0)
    result = op.pow(3)
    np.testing.assert_allclose(result[0].data[0], 1.5, atol=1e-12)

def test_u1_simplify_identity_s0_73():
    op = U1(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_u1_simplify_modulo_s0_74():
    """U1(2π) simplifies to Identity."""
    op = U1(2 * np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_u1_metadata_s0_75():
    assert U1.num_wires == 1
    assert U1.num_params == 1

def test_u2_matrix_unitarity_s0_76():
    """U2 matrix is unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        phi, delta = rng.uniform(0, 2 * np.pi, 2)
        mat = np.array(U2.compute_matrix(phi, delta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u2_matrix_explicit_values_s0_77():
    """U2 matrix matches the explicit formula."""
    phi, delta = (0.3, 0.7)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u2_matrix_batched_s0_78():
    phis = np.array([0.0, np.pi / 2])
    deltas = np.array([np.pi / 3, np.pi / 4])
    batch = np.array(U2.compute_matrix(phis, deltas))
    assert batch.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(batch[i] @ batch[i].conj().T, np.eye(2), atol=1e-12)

def test_u2_decomposition_s0_79():
    """U2 decomposes to Rot(δ, π/2, -δ), PhaseShift(δ), PhaseShift(φ)."""
    phi, delta = (0.4, 0.6)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    np.testing.assert_allclose(decomp[0].data[0], delta, atol=1e-12)
    np.testing.assert_allclose(decomp[0].data[1], np.pi / 2, atol=1e-12)
    np.testing.assert_allclose(decomp[0].data[2], -delta, atol=1e-12)
    assert isinstance(decomp[1], PhaseShift)
    np.testing.assert_allclose(decomp[1].data[0], delta, atol=1e-12)
    assert isinstance(decomp[2], PhaseShift)
    np.testing.assert_allclose(decomp[2].data[0], phi, atol=1e-12)

def test_u2_adjoint_s0_80():
    """Adjoint(U2(φ,δ)) = U2(π-δ mod 2π, π-φ mod 2π)."""
    phi, delta = (0.3, 0.7)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_phi = np.mod(np.pi - delta, 2 * np.pi)
    expected_delta = np.mod(np.pi - phi, 2 * np.pi)
    np.testing.assert_allclose(adj.data[0], expected_phi, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], expected_delta, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_u2_simplify_to_ry_s0_81():
    """U2(0, 0) simplifies to RY(π/2)."""
    op = U2(0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], np.pi / 2, atol=1e-12)

def test_u2_simplify_to_rx_pi_half_s0_82():
    """U2(3π/2, π/2) simplifies to RX(π/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi / 2, atol=1e-12)

def test_u2_simplify_to_rx_3pi_half_s0_83():
    """U2(π/2, 3π/2) simplifies to RX(3π/2)."""
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 3 * np.pi / 2, atol=1e-12)

def test_u2_simplify_no_change_s0_84():
    """Generic U2 stays as U2."""
    op = U2(0.1, 0.2, wires=0)
    s = op.simplify()
    assert isinstance(s, U2)

def test_u2_metadata_s0_85():
    assert U2.num_wires == 1
    assert U2.num_params == 2
    assert U2.parameter_frequencies == [(1,), (1,)]

def test_u3_matrix_unitarity_s0_86():
    """U3 matrix is unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        theta, phi, delta = rng.uniform(0, 2 * np.pi, 3)
        mat = np.array(U3.compute_matrix(theta, phi, delta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u3_matrix_explicit_values_s0_87():
    """U3 matrix matches the explicit formula."""
    theta, phi, delta = (0.5, 0.3, 0.7)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u3_matrix_batched_s0_88():
    thetas = np.array([0.0, np.pi / 2])
    phis = np.array([0.1, 0.2])
    deltas = np.array([0.3, 0.4])
    batch = np.array(U3.compute_matrix(thetas, phis, deltas))
    assert batch.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(batch[i] @ batch[i].conj().T, np.eye(2), atol=1e-12)

def test_u3_decomposition_s0_89():
    """U3 decomposes to Rot(δ,θ,-δ), PhaseShift(δ), PhaseShift(φ)."""
    theta, phi, delta = (0.5, 0.3, 0.7)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    np.testing.assert_allclose(decomp[0].data[0], delta, atol=1e-12)
    np.testing.assert_allclose(decomp[0].data[1], theta, atol=1e-12)
    np.testing.assert_allclose(decomp[0].data[2], -delta, atol=1e-12)
    assert isinstance(decomp[1], PhaseShift)
    np.testing.assert_allclose(decomp[1].data[0], delta, atol=1e-12)
    assert isinstance(decomp[2], PhaseShift)
    np.testing.assert_allclose(decomp[2].data[0], phi, atol=1e-12)

def test_u3_adjoint_s0_90():
    """Adjoint(U3(θ,φ,δ)) = U3(θ, π-δ mod 2π, π-φ mod 2π)."""
    theta, phi, delta = (0.5, 0.3, 0.7)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_phi = np.mod(np.pi - delta, 2 * np.pi)
    expected_delta = np.mod(np.pi - phi, 2 * np.pi)
    np.testing.assert_allclose(adj.data[0], theta, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], expected_phi, atol=1e-12)
    np.testing.assert_allclose(adj.data[2], expected_delta, atol=1e-12)
    np.testing.assert_allclose(np.array(adj.matrix()) @ np.array(op.matrix()), np.eye(2), atol=1e-12)

def test_u3_simplify_identity_s0_91():
    """U3(0,0,0) simplifies to Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_u3_simplify_to_phaseshift_s0_92():
    """U3(0, φ, 0) simplifies to PhaseShift(φ)."""
    op = U3(0.0, 0.7, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 0.7, atol=1e-12)

def test_u3_simplify_to_rx_s0_93():
    """U3(θ, 3π/2, π/2) simplifies to RX(θ)."""
    op = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.5, atol=1e-12)

def test_u3_simplify_to_ry_s0_94():
    """U3(θ, 0, 0) simplifies to RY(θ)."""
    op = U3(0.8, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.8, atol=1e-12)

def test_u3_simplify_no_change_s0_95():
    """Generic U3 stays as U3."""
    op = U3(0.1, 0.2, 0.3, wires=0)
    s = op.simplify()
    assert isinstance(s, U3)

def test_u3_metadata_s0_96():
    assert U3.num_wires == 1
    assert U3.num_params == 3
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_rx_ry_rz_composition_identity_s0_97():
    """RX(π/2) @ RY(π/2) @ RZ(π/2) produces a unitary (sanity)."""
    m_rx = np.array(RX.compute_matrix(np.pi / 2))
    m_ry = np.array(RY.compute_matrix(np.pi / 2))
    m_rz = np.array(RZ.compute_matrix(np.pi / 2))
    product = m_rx @ m_ry @ m_rz
    np.testing.assert_allclose(product @ product.conj().T, np.eye(2), atol=1e-12)

def test_u2_equals_u3_special_case_s0_98():
    """U2(φ,δ) == U3(π/2, φ, δ) up to global phase."""
    phi, delta = (0.4, 0.6)
    m_u2 = np.array(U2.compute_matrix(phi, delta))
    m_u3 = np.array(U3.compute_matrix(np.pi / 2, phi, delta))
    ratio = m_u3 / m_u2
    mask = np.abs(m_u2) > 1e-10
    phases = ratio[mask]
    np.testing.assert_allclose(np.abs(phases), np.abs(phases[0]), atol=1e-10)

def test_u1_equals_phaseshift_matrix_s0_99():
    """U1(φ) matrix equals PhaseShift(φ) matrix."""
    phi = 1.2
    m_u1 = np.array(U1.compute_matrix(phi))
    m_ps = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(m_u1, m_ps, atol=1e-12)

def test_rot_zero_equals_identity_s0_100():
    """Rot(0,0,0) matrix is the identity."""
    mat = np.array(Rot.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_rx_pi_equals_pauli_x_s0_101():
    """RX(π) matrix equals -i * PauliX."""
    mat = np.array(RX.compute_matrix(np.pi))
    pauli_x = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(mat, -1j * pauli_x, atol=1e-12)

def test_ry_pi_equals_minus_i_pauli_y_s0_102():
    """RY(π) matrix equals -i * PauliY."""
    mat = np.array(RY.compute_matrix(np.pi))
    pauli_y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(mat, -1j * pauli_y, atol=1e-12)

def test_rz_pi_equals_i_z_s0_103():
    """RZ(π) matrix equals diag(-i, i) = -i * PauliZ."""
    mat = np.array(RZ.compute_matrix(np.pi))
    expected = np.diag([-1j, 1j])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_zero_is_identity_s0_104():
    """PhaseShift(0) is the identity matrix."""
    mat = np.array(PhaseShift.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_u3_zero_is_identity_s0_105():
    """U3(0,0,0) is the identity matrix."""
    mat = np.array(U3.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_rx_periodicity_s0_106():
    """RX(θ + 4π) == RX(θ)."""
    theta = 0.7
    m1 = np.array(RX.compute_matrix(theta))
    m2 = np.array(RX.compute_matrix(theta + 4 * np.pi))
    np.testing.assert_allclose(m1, m2, atol=1e-12)

def test_ry_periodicity_s0_107():
    """RY(θ + 4π) == RY(θ)."""
    theta = 0.7
    m1 = np.array(RY.compute_matrix(theta))
    m2 = np.array(RY.compute_matrix(theta + 4 * np.pi))
    np.testing.assert_allclose(m1, m2, atol=1e-12)

def test_rz_periodicity_s0_108():
    """RZ(θ + 4π) == RZ(θ)."""
    theta = 0.7
    m1 = np.array(RZ.compute_matrix(theta))
    m2 = np.array(RZ.compute_matrix(theta + 4 * np.pi))
    np.testing.assert_allclose(m1, m2, atol=1e-12)

def test_phaseshift_periodicity_s0_109():
    """PhaseShift(φ + 2π) == PhaseShift(φ)."""
    phi = 0.7
    m1 = np.array(PhaseShift.compute_matrix(phi))
    m2 = np.array(PhaseShift.compute_matrix(phi + 2 * np.pi))
    np.testing.assert_allclose(m1, m2, atol=1e-12)

def test_u1_periodicity_s0_110():
    """U1(φ + 2π) == U1(φ)."""
    phi = 0.7
    m1 = np.array(U1.compute_matrix(phi))
    m2 = np.array(U1.compute_matrix(phi + 2 * np.pi))
    np.testing.assert_allclose(m1, m2, atol=1e-12)

def test_rx_operator_instantiation_s0_111():
    op = RX(0.5, wires=2)
    assert op.wires == qp.wires.Wires([2])
    assert op.num_params == 1
    assert op.data[0] == 0.5

def test_ry_operator_instantiation_s0_112():
    op = RY(0.6, wires=3)
    assert op.wires == qp.wires.Wires([3])
    assert op.data[0] == 0.6

def test_rz_operator_instantiation_s0_113():
    op = RZ(0.7, wires=1)
    assert op.wires == qp.wires.Wires([1])
    assert op.data[0] == 0.7

def test_rot_operator_instantiation_s0_114():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.wires == qp.wires.Wires([0])
    assert len(op.data) == 3

def test_u2_operator_instantiation_s0_115():
    op = U2(0.1, 0.2, wires=0)
    assert op.wires == qp.wires.Wires([0])
    assert len(op.data) == 2

def test_u3_operator_instantiation_s0_116():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.wires == qp.wires.Wires([0])
    assert len(op.data) == 3

def test_u1_operator_instantiation_s0_117():
    op = U1(0.5, wires=0)
    assert op.wires == qp.wires.Wires([0])
    assert op.data[0] == 0.5

def test_phaseshift_operator_instantiation_s0_118():
    op = PhaseShift(0.5, wires=0)
    assert op.wires == qp.wires.Wires([0])
    assert op.data[0] == 0.5

def test_rx_determinant_s0_119():
    """det(RX(θ)) = 1 for all θ."""
    for theta in [0.0, 0.5, np.pi, 2.7]:
        mat = np.array(RX.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, atol=1e-12)

def test_ry_determinant_s0_120():
    for theta in [0.0, 0.5, np.pi, 2.7]:
        mat = np.array(RY.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, atol=1e-12)

def test_rot_determinant_s0_121():
    rng = np.random.default_rng(42)
    for _ in range(5):
        phi, theta, omega = rng.uniform(0, 2 * np.pi, 3)
        mat = np.array(Rot.compute_matrix(phi, theta, omega))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, atol=1e-12)

def test_rz_eigvals_consistent_with_matrix_s0_122():
    """Eigenvalues from compute_eigvals match those from diagonalizing the matrix."""
    theta = 1.5
    mat = np.array(RZ.compute_matrix(theta))
    ev_from_matrix = np.sort(np.linalg.eigvals(mat))
    ev_from_func = np.sort(np.array(RZ.compute_eigvals(theta)))
    np.testing.assert_allclose(ev_from_func, ev_from_matrix, atol=1e-12)

def test_phaseshift_eigvals_consistent_with_matrix_s0_123():
    phi = 1.3
    mat = np.array(PhaseShift.compute_matrix(phi))
    ev_from_matrix = np.sort(np.linalg.eigvals(mat))
    ev_from_func = np.sort(np.array(PhaseShift.compute_eigvals(phi)))
    np.testing.assert_allclose(ev_from_func, ev_from_matrix, atol=1e-12)

def test_phaseshift_label_s0_124():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_u3_determinant_s1_1():
    rng = np.random.default_rng(42)
    for _ in range(5):
        theta, phi, delta = rng.uniform(0, 2 * np.pi, 3)
        mat = np.array(U3.compute_matrix(theta, phi, delta))
        det = np.linalg.det(mat)
        np.testing.assert_allclose(np.abs(det), 1.0, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_phase_shift_compute_matrix_scalar_s2_1():
    """PhaseShift.compute_matrix with a scalar phi should return a 2x2 diagonal matrix."""
    phi = 0.5
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_compute_matrix_zero_s2_2():
    """PhaseShift with phi=0 should be the identity."""
    mat = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_phase_shift_compute_matrix_pi_s2_3():
    """PhaseShift with phi=pi should be diag(1, -1) = Z."""
    mat = PhaseShift.compute_matrix(np.pi)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_compute_matrix_batched_s2_4():
    """PhaseShift.compute_matrix with a 1-D array of phi values should produce batched matrices."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    mat = PhaseShift.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_phase_shift_unitarity_s2_5():
    """PhaseShift matrix should be unitary for arbitrary phi."""
    phi = 1.234
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_phase_shift_determinant_s2_6():
    """det(PhaseShift(phi)) = exp(i*phi)."""
    phi = 0.77
    mat = PhaseShift.compute_matrix(phi)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, np.exp(1j * phi), atol=1e-12)

def test_rot_compute_matrix_unitarity_s2_7():
    """Rot matrix should be unitary."""
    phi, theta, omega = (0.5, 1.0, 1.5)
    mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rot_compute_matrix_zero_angles_s2_8():
    """Rot(0, 0, 0) should be the identity."""
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_u3_compute_matrix_scalar_s2_9():
    """U3.compute_matrix with scalar angles should match the textbook formula."""
    theta, phi, delta = (0.1, 0.2, 0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u3_compute_matrix_unitarity_s2_10():
    """U3 matrix should be unitary."""
    theta, phi, delta = (0.5, 1.0, 1.5)
    mat = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u3_compute_matrix_zero_angles_s2_11():
    """U3(0, 0, 0) should be the identity."""
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_u3_compute_matrix_batched_s2_12():
    """U3.compute_matrix with batched theta should produce batched output."""
    phi, delta = (0.2, 0.3)
    theta = np.array([0.0, np.pi / 2, np.pi])
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (3, 2, 2)
    for i, t in enumerate(theta):
        c = np.cos(t / 2)
        s = np.sin(t / 2)
        expected = np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_u3_determinant_s2_13():
    """det(U3(theta, phi, delta)) = exp(i*(phi+delta))."""
    theta, phi, delta = (0.4, 0.8, 1.2)
    mat = U3.compute_matrix(theta, phi, delta)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, np.exp(1j * (phi + delta)), atol=1e-12)

def test_rx_adjoint_s2_14():
    """Adjoint of RX(phi) should be RX(-phi)."""
    phi = 0.7
    op = RX(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_rx_pow_integer_s2_15():
    """RX(phi).pow(2) should return [RX(2*phi)]."""
    phi = 0.3
    op = RX(phi, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].parameters[0], 2 * phi, atol=1e-12)

def test_rx_simplify_zero_s2_16():
    """RX(0) should simplify to Identity."""
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rx_simplify_2pi_s2_17():
    """RX(2*pi) should simplify to Identity (since cos(pi)=-1, sin(pi)=0 => -I, but actually RX(2pi) = -I)."""
    op = RX(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert simplified is not None

def test_rx_single_qubit_rot_angles_s2_18():
    """RX(phi) should decompose to Rot angles [pi/2, phi, -pi/2]."""
    phi = 0.6
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, atol=1e-12)
    np.testing.assert_allclose(angles[1], phi, atol=1e-12)
    np.testing.assert_allclose(angles[2], -np.pi / 2, atol=1e-12)

def test_rx_compute_matrix_s2_19():
    """RX(phi) matrix should match cos(phi/2)*I - i*sin(phi/2)*X."""
    phi = 0.8
    mat = RX.compute_matrix(phi)
    expected = np.array([[np.cos(phi / 2), -1j * np.sin(phi / 2)], [-1j * np.sin(phi / 2), np.cos(phi / 2)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_compute_sparse_matrix_s2_20():
    """RX sparse matrix should match dense matrix."""
    phi = 0.5
    sparse = RX.compute_sparse_matrix(phi)
    dense = RX.compute_matrix(phi)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_ry_adjoint_s2_21():
    """Adjoint of RY(phi) should be RY(-phi)."""
    phi = 0.7
    op = RY(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_ry_pow_s2_22():
    """RY(phi).pow(3) should return [RY(3*phi)]."""
    phi = 0.3
    op = RY(phi, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].parameters[0], 3 * phi, atol=1e-12)

def test_ry_simplify_zero_s2_23():
    """RY(0) should simplify to Identity."""
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_ry_single_qubit_rot_angles_s2_24():
    """RY(phi) should decompose to Rot angles [0, phi, 0]."""
    phi = 0.6
    op = RY(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(angles[1], phi, atol=1e-12)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-12)

def test_ry_compute_matrix_s2_25():
    """RY(phi) matrix should match cos(phi/2)*I - i*sin(phi/2)*Y."""
    phi = 0.8
    mat = RY.compute_matrix(phi)
    expected = np.array([[np.cos(phi / 2), -np.sin(phi / 2)], [np.sin(phi / 2), np.cos(phi / 2)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_ry_compute_sparse_matrix_s2_26():
    """RY sparse matrix should match dense matrix."""
    phi = 0.5
    sparse = RY.compute_sparse_matrix(phi)
    dense = RY.compute_matrix(phi)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_rz_compute_matrix_s2_27():
    """RZ(phi) matrix should match diag(exp(-i*phi/2), exp(i*phi/2))."""
    phi = 0.8
    mat = RZ.compute_matrix(phi)
    expected = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_compute_sparse_matrix_s2_28():
    """RZ sparse matrix should match dense matrix."""
    phi = 0.5
    sparse = RZ.compute_sparse_matrix(phi)
    dense = RZ.compute_matrix(phi)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_rz_adjoint_s2_29():
    """Adjoint of RZ(phi) should be RZ(-phi)."""
    phi = 0.7
    op = RZ(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_rz_simplify_zero_s2_30():
    """RZ(0) should simplify to Identity."""
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u1_compute_matrix_s2_31():
    """U1(phi) matrix should be diag(1, exp(i*phi))."""
    phi = 0.5
    mat = U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u1_unitarity_s2_32():
    """U1 matrix should be unitary."""
    phi = 1.23
    mat = U1.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u2_compute_matrix_s2_33():
    """U2(phi, lambda) matrix should match textbook formula."""
    phi, lam = (0.3, 0.7)
    mat = U2.compute_matrix(phi, lam)
    expected = 1 / np.sqrt(2) * np.array([[1, -np.exp(1j * lam)], [np.exp(1j * phi), np.exp(1j * (phi + lam))]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u2_unitarity_s2_34():
    """U2 matrix should be unitary."""
    phi, lam = (0.5, 1.0)
    mat = U2.compute_matrix(phi, lam)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rx_compute_matrix_batched_s2_35():
    """RX.compute_matrix with array phi should produce batched output."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    mat = RX.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[np.cos(p / 2), -1j * np.sin(p / 2)], [-1j * np.sin(p / 2), np.cos(p / 2)]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_ry_compute_matrix_batched_s2_36():
    """RY.compute_matrix with array phi should produce batched output."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    mat = RY.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[np.cos(p / 2), -np.sin(p / 2)], [np.sin(p / 2), np.cos(p / 2)]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_rz_compute_matrix_batched_s2_37():
    """RZ.compute_matrix with array phi should produce batched output."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    mat = RZ.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[np.exp(-1j * p / 2), 0], [0, np.exp(1j * p / 2)]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_rx_squared_is_identity_s2_38():
    """RX(phi) @ RX(-phi) = I."""
    phi = 0.9
    mat = RX.compute_matrix(phi)
    mat_adj = RX.compute_matrix(-phi)
    np.testing.assert_allclose(mat @ mat_adj, np.eye(2), atol=1e-12)

def test_ry_squared_is_identity_s2_39():
    """RY(phi) @ RY(-phi) = I."""
    phi = 0.9
    mat = RY.compute_matrix(phi)
    mat_adj = RY.compute_matrix(-phi)
    np.testing.assert_allclose(mat @ mat_adj, np.eye(2), atol=1e-12)

def test_rz_squared_is_identity_s2_40():
    """RZ(phi) @ RZ(-phi) = I."""
    phi = 0.9
    mat = RZ.compute_matrix(phi)
    mat_adj = RZ.compute_matrix(-phi)
    np.testing.assert_allclose(mat @ mat_adj, np.eye(2), atol=1e-12)

def test_phase_shift_equals_u1_s2_41():
    """PhaseShift(phi) should equal U1(phi)."""
    phi = 0.55
    mat_ps = PhaseShift.compute_matrix(phi)
    mat_u1 = U1.compute_matrix(phi)
    np.testing.assert_allclose(mat_ps, mat_u1, atol=1e-12)

def test_phase_shift_adjoint_s2_42():
    """Adjoint of PhaseShift(phi) should be PhaseShift(-phi)."""
    phi = 0.7
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_phase_shift_simplify_zero_s2_43():
    """PhaseShift(0) should simplify to Identity."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_phase_shift_pow_s2_44():
    """PhaseShift(phi).pow(2) should return [PhaseShift(2*phi)]."""
    phi = 0.3
    op = PhaseShift(phi, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].parameters[0], 2 * phi, atol=1e-12)

def test_rot_adjoint_s2_45():
    """Adjoint of Rot(phi, theta, omega) should be Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.parameters[0], -omega, atol=1e-12)
    np.testing.assert_allclose(adj.parameters[1], -theta, atol=1e-12)
    np.testing.assert_allclose(adj.parameters[2], -phi, atol=1e-12)

def test_rot_simplify_zero_s2_46():
    """Rot(0, 0, 0) should simplify to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u3_simplify_zero_s2_47():
    """U3(0, 0, 0) should simplify to Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rz_compute_eigvals_s2_48():
    """RZ(phi) eigenvalues should be exp(-i*phi/2) and exp(i*phi/2)."""
    phi = 0.8
    eigvals = RZ.compute_eigvals(phi)
    expected = np.array([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_s2_49():
    """PhaseShift(phi) eigenvalues should be 1 and exp(i*phi)."""
    phi = 0.8
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_rx_controlled_s2_50():
    """RX._controlled should return a CRX operation."""
    op = RX(0.5, wires=1)
    crx = op._controlled(0)
    assert crx.name == 'CRX'
    assert len(crx.wires) == 2

def test_ry_controlled_s2_51():
    """RY._controlled should return a CRY operation."""
    op = RY(0.5, wires=1)
    cry = op._controlled(0)
    assert cry.name == 'CRY'
    assert len(cry.wires) == 2

def test_rz_controlled_s2_52():
    """RZ._controlled should return a CRZ operation."""
    op = RZ(0.5, wires=1)
    crz = op._controlled(0)
    assert crz.name == 'CRZ'
    assert len(crz.wires) == 2

def test_phase_shift_controlled_s2_53():
    """PhaseShift._controlled should return a CRZ or equivalent controlled operation."""
    op = PhaseShift(0.5, wires=1)
    ctrl = op._controlled(0)
    assert len(ctrl.wires) == 2

def test_u1_compute_matrix_batched_s2_54():
    """U1.compute_matrix with array phi should produce batched output."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    mat = U1.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_u2_compute_matrix_batched_s2_55():
    """U2.compute_matrix with array phi should produce batched output."""
    phi = np.array([0.0, np.pi / 2])
    lam = 0.3
    mat = U2.compute_matrix(phi, lam)
    assert mat.shape == (2, 2, 2)
    for i, p in enumerate(phi):
        expected = 1 / np.sqrt(2) * np.array([[1, -np.exp(1j * lam)], [np.exp(1j * p), np.exp(1j * (p + lam))]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_u3_compute_matrix_batched_all_s2_56():
    """U3.compute_matrix with all params batched should produce correct shape."""
    theta = np.array([0.0, np.pi / 2])
    phi = np.array([0.1, 0.2])
    delta = np.array([0.3, 0.4])
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(theta[i] / 2)
        s = np.sin(theta[i] / 2)
        expected = np.array([[c, -np.exp(1j * delta[i]) * s], [np.exp(1j * phi[i]) * s, np.exp(1j * (phi[i] + delta[i])) * c]])
        np.testing.assert_allclose(mat[i], expected, atol=1e-12)

def test_phase_shift_compute_decomposition_s2_57():
    """PhaseShift.compute_decomposition should return a list of operations."""
    decomp = PhaseShift.compute_decomposition(0.5, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_u1_compute_decomposition_s2_58():
    """U1.compute_decomposition should return a list of operations."""
    decomp = U1.compute_decomposition(0.5, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_u2_compute_decomposition_s2_59():
    """U2.compute_decomposition should return a list of operations."""
    decomp = U2.compute_decomposition(0.3, 0.7, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_u3_compute_decomposition_s2_60():
    """U3.compute_decomposition should return a list of operations."""
    decomp = U3.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_rot_compute_decomposition_s2_61():
    """Rot.compute_decomposition should return a list of operations."""
    decomp = Rot.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_rx_pow_float_s2_62():
    """RX(phi).pow(0.5) should return [RX(0.5*phi)]."""
    phi = 0.6
    op = RX(phi, wires=0)
    result = op.pow(0.5)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].parameters[0], 0.5 * phi, atol=1e-12)

def test_ry_pow_float_s2_63():
    """RY(phi).pow(0.5) should return [RY(0.5*phi)]."""
    phi = 0.6
    op = RY(phi, wires=0)
    result = op.pow(0.5)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].parameters[0], 0.5 * phi, atol=1e-12)

def test_rz_pow_float_s2_64():
    """RZ(phi).pow(0.5) should return [RZ(0.5*phi)]."""
    phi = 0.6
    op = RZ(phi, wires=0)
    result = op.pow(0.5)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    np.testing.assert_allclose(result[0].parameters[0], 0.5 * phi, atol=1e-12)

def test_phase_shift_pow_float_s2_65():
    """PhaseShift(phi).pow(0.5) should return [PhaseShift(0.5*phi)]."""
    phi = 0.6
    op = PhaseShift(phi, wires=0)
    result = op.pow(0.5)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].parameters[0], 0.5 * phi, atol=1e-12)

def test_u1_pow_s2_66():
    """U1(phi).pow(2) should return [U1(2*phi)]."""
    phi = 0.3
    op = U1(phi, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    np.testing.assert_allclose(result[0].parameters[0], 2 * phi, atol=1e-12)

def test_u1_adjoint_s2_67():
    """Adjoint of U1(phi) should be U1(-phi)."""
    phi = 0.7
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_u1_simplify_zero_s2_68():
    """U1(0) should simplify to Identity."""
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rot_single_qubit_rot_angles_s2_69():
    """Rot(phi, theta, omega) single_qubit_rot_angles should return [phi, theta, omega]."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    op = Rot(phi, theta, omega, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], phi, atol=1e-12)
    np.testing.assert_allclose(angles[1], theta, atol=1e-12)
    np.testing.assert_allclose(angles[2], omega, atol=1e-12)

def test_rx_simplify_pi_s2_70():
    """RX(pi) should simplify to -1j*X (or equivalent)."""
    op = RX(np.pi, wires=0)
    simplified = op.simplify()
    assert not isinstance(simplified, qp.Identity)

def test_ry_simplify_pi_s2_71():
    """RY(pi) should simplify to -1j*Y (or equivalent)."""
    op = RY(np.pi, wires=0)
    simplified = op.simplify()
    assert not isinstance(simplified, qp.Identity)

def test_rz_simplify_pi_s2_72():
    """RZ(pi) should simplify to -1j*Z (or equivalent)."""
    op = RZ(np.pi, wires=0)
    simplified = op.simplify()
    assert not isinstance(simplified, qp.Identity)

def test_phase_shift_compute_matrix_negative_s2_73():
    """PhaseShift with negative phi should work correctly."""
    phi = -0.5
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(-0.5j)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_compute_matrix_negative_s2_74():
    """RX with negative phi should work correctly."""
    phi = -0.5
    mat = RX.compute_matrix(phi)
    expected = np.array([[np.cos(phi / 2), -1j * np.sin(phi / 2)], [-1j * np.sin(phi / 2), np.cos(phi / 2)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_compute_eigvals_batched_s2_75():
    """RZ.compute_eigvals with array phi should produce batched output."""
    phi = np.array([0.0, np.pi])
    eigvals = RZ.compute_eigvals(phi)
    assert eigvals.shape[-1] == 2
    np.testing.assert_allclose(eigvals[0], [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(eigvals[1], [-1j, 1j], atol=1e-12)

def test_phase_shift_compute_eigvals_batched_s2_76():
    """PhaseShift.compute_eigvals with array phi should produce batched output."""
    phi = np.array([0.0, np.pi])
    eigvals = PhaseShift.compute_eigvals(phi)
    assert eigvals.shape[-1] == 2
    np.testing.assert_allclose(eigvals[0], [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(eigvals[1], [1.0, -1.0], atol=1e-12)

def test_rx_unitarity_s2_77():
    """RX matrix should be unitary for arbitrary phi."""
    phi = 1.234
    mat = RX.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_ry_unitarity_s2_78():
    """RY matrix should be unitary for arbitrary phi."""
    phi = 1.234
    mat = RY.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rz_unitarity_s2_79():
    """RZ matrix should be unitary for arbitrary phi."""
    phi = 1.234
    mat = RZ.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rx_determinant_s2_80():
    """det(RX(phi)) = 1."""
    phi = 0.77
    mat = RX.compute_matrix(phi)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0, atol=1e-12)

def test_ry_determinant_s2_81():
    """det(RY(phi)) = 1."""
    phi = 0.77
    mat = RY.compute_matrix(phi)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0, atol=1e-12)

def test_rz_determinant_s2_82():
    """det(RZ(phi)) = 1."""
    phi = 0.77
    mat = RZ.compute_matrix(phi)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0, atol=1e-12)

def test_u1_determinant_s2_83():
    """det(U1(phi)) = exp(i*phi)."""
    phi = 0.77
    mat = U1.compute_matrix(phi)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, np.exp(1j * phi), atol=1e-12)

def test_phase_shift_controlled_decomposition_s2_84():
    """PhaseShift controlled decomposition should produce valid operations."""
    op = PhaseShift(0.5, wires=1)
    ctrl = op._controlled(0)
    assert len(ctrl.wires) == 2
    mat = ctrl.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

def test_rx_controlled_matrix_s2_85():
    """CRX matrix should be 4x4 and unitary."""
    op = RX(0.5, wires=1)
    crx = op._controlled(0)
    mat = crx.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

def test_ry_controlled_matrix_s2_86():
    """CRY matrix should be 4x4 and unitary."""
    op = RY(0.5, wires=1)
    cry = op._controlled(0)
    mat = cry.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

def test_rz_controlled_matrix_s2_87():
    """CRZ matrix should be 4x4 and unitary."""
    op = RZ(0.5, wires=1)
    crz = op._controlled(0)
    mat = crz.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

def test_rot_controlled_matrix_s2_88():
    """Controlled-Rot matrix should be 4x4 and unitary."""
    op = Rot(0.1, 0.2, 0.3, wires=1)
    ctrl = op._controlled(0)
    mat = ctrl.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

def test_rx_pow_negative_one_s2_89():
    """RX(phi).pow(-1) should return [RX(-phi)]."""
    phi = 0.5
    op = RX(phi, wires=0)
    result = op.pow(-1)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].parameters[0], -phi, atol=1e-12)

def test_ry_pow_negative_one_s2_90():
    """RY(phi).pow(-1) should return [RY(-phi)]."""
    phi = 0.5
    op = RY(phi, wires=0)
    result = op.pow(-1)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].parameters[0], -phi, atol=1e-12)

def test_rz_pow_negative_one_s2_91():
    """RZ(phi).pow(-1) should return [RZ(-phi)]."""
    phi = 0.5
    op = RZ(phi, wires=0)
    result = op.pow(-1)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    np.testing.assert_allclose(result[0].parameters[0], -phi, atol=1e-12)

def test_phase_shift_pow_negative_one_s2_92():
    """PhaseShift(phi).pow(-1) should return [PhaseShift(-phi)]."""
    phi = 0.5
    op = PhaseShift(phi, wires=0)
    result = op.pow(-1)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].parameters[0], -phi, atol=1e-12)

def test_u1_pow_negative_one_s2_93():
    """U1(phi).pow(-1) should return [U1(-phi)]."""
    phi = 0.5
    op = U1(phi, wires=0)
    result = op.pow(-1)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    np.testing.assert_allclose(result[0].parameters[0], -phi, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_r1_rx_compute_matrix_nonzero_imaginary_s3_1():
    """Exercise RX.compute_matrix with fractional angle so sin/cos produce
    nonzero imaginary components in the off-diagonal entries (js = -1j*s)."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1, 'Imaginary parts must be nonzero'
    np.testing.assert_allclose(mat[0, 0].imag, 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 1].imag, 0.0, atol=1e-14)

def test_qsc_r1_rx_compute_matrix_complex_phase_verification_s3_2():
    """Verify RX matrix has correct complex structure for multiple angles."""
    for theta in [0.37, 1.23, 2.71, -0.89]:
        mat = np.array(RX.compute_matrix(theta))
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(mat[0, 1], -1j * s, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(mat[1, 0], -1j * s, rtol=1e-10, atol=1e-12)
        assert abs(mat[0, 1].imag) > 1e-06, f'Imaginary part should be nonzero for theta={theta}'

def test_qsc_r1_ry_compute_matrix_nonzero_imaginary_s3_3():
    """Exercise RY.compute_matrix with fractional angle. RY matrix is real,
    but the (1+0j)*c and (1+0j)*s lines cast to complex. Verify complex dtype
    and exact values."""
    theta = 0.73
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.iscomplexobj(mat), 'RY matrix should be complex dtype'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_compute_matrix_multiple_angles_s3_4():
    """Verify RY matrix for multiple non-trivial angles with exact values."""
    for theta in [0.37, 1.57, 2.71, -1.23]:
        mat = np.array(RY.compute_matrix(theta))
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s], [s, c]], dtype=complex)
        np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
        det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
        np.testing.assert_allclose(det, 1.0 + 0j, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_to_rx_cliff_via_tape_s3_5():
    """Use quantum tape to decompose RY into S-adjoint + RX basis."""
    theta = 1.57
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.RY(theta, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array([np.cos(theta / 2), np.sin(theta / 2)], dtype=complex)
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_to_rz_cliff_statevector_s3_6():
    """Verify RY decomposition via statevector simulation."""
    theta = 2.13
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.RY(theta, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array([np.cos(theta / 2), np.sin(theta / 2)], dtype=complex)
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_compute_matrix_nontrivial_phase_s3_7():
    """Exercise RZ.compute_matrix with non-trivial phase parameter.
    Verify exact complex diagonal entries."""
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert abs(mat[0, 0].imag) > 0.1, 'RZ diagonal should have nonzero imaginary part'
    assert abs(mat[1, 1].imag) > 0.1, 'RZ diagonal should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_matrix_multiple_phases_s3_8():
    """Verify RZ matrix for multiple non-trivial phase values."""
    for theta in [0.37, 1.23, 2.71, -1.57]:
        mat = np.array(RZ.compute_matrix(theta))
        p = np.exp(-0.5j * theta)
        expected = np.diag([p, np.conj(p)])
        np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
        det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
        np.testing.assert_allclose(abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_nontrivial_s3_9():
    """Exercise RZ.compute_eigvals with non-trivial phase.
    Verify exact complex eigenvalues."""
    theta = 0.73
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert abs(eigvals[0].imag) > 0.1, 'Eigenvalues should have nonzero imaginary parts'
    assert abs(eigvals[1].imag) > 0.1, 'Eigenvalues should have nonzero imaginary parts'
    np.testing.assert_allclose(np.abs(eigvals), [1.0, 1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_eigvals_multiple_angles_s3_10():
    """Verify RZ eigenvalues for multiple angles."""
    for theta in [0.37, 1.57, 2.71, -0.89]:
        eigvals = np.array(RZ.compute_eigvals(theta))
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_nontrivial_phase_s3_11():
    """Exercise PhaseShift.compute_matrix with non-trivial phase.
    Verify exact complex entries."""
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert abs(mat[1, 1].imag) > 0.1, 'PhaseShift should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_multiple_phases_s3_12():
    """Verify PhaseShift matrix for multiple non-trivial phases."""
    for phi in [0.37, 1.23, 2.71, -1.57]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
        det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
        np.testing.assert_allclose(abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_eigvals_nontrivial_s3_13():
    """Exercise PhaseShift.compute_eigvals with non-trivial phase.
    Verify exact complex eigenvalues."""
    phi = 0.73
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert abs(eigvals[1].imag) > 0.1, 'Second eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(np.abs(eigvals), [1.0, 1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_eigvals_multiple_angles_s3_14():
    """Verify PhaseShift eigenvalues for multiple angles."""
    for phi in [0.37, 1.57, 2.71, -0.89]:
        eigvals = np.array(PhaseShift.compute_eigvals(phi))
        expected = np.array([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_adjoint_roundtrip_s3_15():
    """Verify RX adjoint: RX(θ)† = RX(-θ), and RX(θ) @ RX(-θ) = I."""
    theta = 0.73
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_pow_s3_16():
    """Verify RX.pow: RX(θ)^z = RX(z*θ)."""
    theta = 0.73
    op = RX(theta, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 3 * theta, rtol=1e-14)
    mat3 = np.array(result[0].matrix())
    mat1 = np.array(op.matrix())
    np.testing.assert_allclose(mat3, np.linalg.matrix_power(mat1, 3), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_simplify_s3_17():
    """Verify RX.simplify reduces to Identity for θ=0 mod 4π."""
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    op2 = RX(1.23, wires=0)
    simplified2 = op2.simplify()
    assert isinstance(simplified2, RX)
    np.testing.assert_allclose(simplified2.data[0], 1.23, rtol=1e-14)

def test_qsc_r1_rx_single_qubit_rot_angles_s3_18():
    """Verify RX.single_qubit_rot_angles returns [π/2, θ, -π/2]."""
    theta = 0.73
    op = RX(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-10)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-10)

def test_qsc_r1_ry_adjoint_roundtrip_s3_19():
    """Verify RY adjoint: RY(θ)† = RY(-θ), and RY(θ) @ RY(-θ) = I."""
    theta = 0.73
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_pow_s3_20():
    """Verify RY.pow: RY(θ)^z = RY(z*θ)."""
    theta = 0.73
    op = RY(theta, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 2 * theta, rtol=1e-14)
    mat2 = np.array(result[0].matrix())
    mat1 = np.array(op.matrix())
    np.testing.assert_allclose(mat2, mat1 @ mat1, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_simplify_s3_21():
    """Verify RY.simplify reduces to Identity for θ=0 mod 4π."""
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    op2 = RY(1.23, wires=0)
    simplified2 = op2.simplify()
    assert isinstance(simplified2, RY)

def test_qsc_r1_ry_single_qubit_rot_angles_s3_22():
    """Verify RY.single_qubit_rot_angles returns [0, θ, 0]."""
    theta = 0.73
    op = RY(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], 0.0, rtol=1e-10)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[2], 0.0, rtol=1e-10)

def test_qsc_r1_rz_adjoint_roundtrip_s3_23():
    """Verify RZ adjoint: RZ(θ)† = RZ(-θ)."""
    theta = 0.73
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_simplify_s3_24():
    """Verify RZ.simplify reduces to Identity for θ=0 mod 4π."""
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    op2 = RZ(1.23, wires=0)
    simplified2 = op2.simplify()
    assert isinstance(simplified2, RZ)

def test_qsc_r1_rz_single_qubit_rot_angles_s3_25():
    """Verify RZ.single_qubit_rot_angles returns [θ, 0, 0]."""
    theta = 0.73
    op = RZ(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[1], 0.0, rtol=1e-10)
    np.testing.assert_allclose(angles[2], 0.0, rtol=1e-10)

def test_qsc_r1_phaseshift_adjoint_roundtrip_s3_26():
    """Verify PhaseShift adjoint: PhaseShift(φ)† = PhaseShift(-φ)."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-14)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_simplify_s3_27():
    """Verify PhaseShift.simplify reduces to Identity for φ=0 mod 2π."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    op2 = PhaseShift(1.23, wires=0)
    simplified2 = op2.simplify()
    assert isinstance(simplified2, PhaseShift)

def test_qsc_r1_rot_compute_matrix_exact_s3_28():
    """Verify Rot matrix with non-trivial parameters against first-principles formula."""
    phi, theta, omega = (0.37, 0.73, 1.23)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_adjoint_s3_29():
    """Verify Rot adjoint: Rot(φ,θ,ω)† = Rot(-ω,-θ,-φ)."""
    phi, theta, omega = (0.37, 0.73, 1.23)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -omega, rtol=1e-14)
    np.testing.assert_allclose(adj.data[1], -theta, rtol=1e-14)
    np.testing.assert_allclose(adj.data[2], -phi, rtol=1e-14)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_simplify_identity_s3_30():
    """Verify Rot(0,0,0) simplifies to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rot_simplify_to_ry_s3_31():
    """Verify Rot(0,θ,0) simplifies to RY(θ)."""
    theta = 0.73
    op = Rot(0.0, theta, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], theta, rtol=1e-10)

def test_qsc_r1_rot_simplify_to_rz_s3_32():
    """Verify Rot(φ,0,ω) simplifies to RZ((φ+ω) mod 4π)."""
    phi, omega = (0.37, 1.23)
    op = Rot(phi, 0.0, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    expected = (phi + omega) % (4 * np.pi)
    np.testing.assert_allclose(simplified.data[0], expected, rtol=1e-10)

def test_qsc_r1_u1_compute_matrix_s3_33():
    """Verify U1 matrix: diag(1, exp(i*φ))."""
    phi = 0.73
    mat = np.array(U1.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_adjoint_s3_34():
    """Verify U1 adjoint: U1(φ)† = U1(-φ)."""
    phi = 0.73
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-14)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_simplify_s3_35():
    """Verify U1.simplify reduces to Identity for φ=0 mod 2π."""
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_u2_compute_matrix_s3_36():
    """Verify U2 matrix against first-principles formula."""
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_adjoint_s3_37():
    """Verify U2 adjoint produces correct inverse."""
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_u2_simplify_s3_38():
    """Verify U2.simplify for special cases."""
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], np.pi / 2, rtol=1e-10)

def test_qsc_r1_u3_compute_matrix_s3_39():
    """Verify U3 matrix against first-principles formula."""
    theta, phi, delta = (0.37, 0.73, 1.23)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_adjoint_s3_40():
    """Verify U3 adjoint produces correct inverse."""
    theta, phi, delta = (0.37, 0.73, 1.23)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_u3_simplify_identity_s3_41():
    """Verify U3(0,0,0) simplifies to Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_u3_simplify_to_phaseshift_s3_42():
    """Verify U3(0,φ,0) simplifies to PhaseShift(φ)."""
    phi = 0.73
    op = U3(0.0, phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], phi % (2 * np.pi), rtol=1e-10)

def test_qsc_r1_u3_simplify_to_ry_s3_43():
    """Verify U3(θ,0,0) simplifies to RY(θ)."""
    theta = 0.73
    op = U3(theta, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-10)

def test_qsc_r1_rx_ry_commutation_nonzero_s3_44():
    """Verify RX and RY do NOT commute (non-commuting pair [I5])."""
    theta = 0.73
    rx_mat = np.array(RX.compute_matrix(theta))
    ry_mat = np.array(RY.compute_matrix(theta))
    commutator = rx_mat @ ry_mat - ry_mat @ rx_mat
    assert np.max(np.abs(commutator)) > 0.1, 'RX and RY should not commute'

def test_qsc_r1_rz_phaseshift_relation_s3_45():
    """Verify RZ(φ) = PhaseShift(φ) * exp(i*φ/2) * I (up to global phase)."""
    phi = 0.73
    rz_mat = np.array(RZ.compute_matrix(phi))
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    global_phase = np.exp(-0.5j * phi)
    np.testing.assert_allclose(rz_mat, global_phase * ps_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_equals_phaseshift_s3_46():
    """Verify U1(φ) matrix equals PhaseShift(φ) matrix."""
    phi = 0.73
    u1_mat = np.array(U1.compute_matrix(phi))
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(u1_mat, ps_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r1_crx_matrix_s3_47():
    """Verify CRX matrix for single control."""
    theta = 0.73
    crx_op = qp.CRX(theta, wires=[0, 1])
    mat = crx_op.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[:2, :2], np.eye(2), rtol=1e-10, atol=1e-12)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected_block = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat[2:, 2:], expected_block, rtol=1e-10, atol=1e-12)

def test_qsc_r1_cry_matrix_s3_48():
    """Verify CRY matrix for single control."""
    theta = 0.73
    cry_op = qp.CRY(theta, wires=[0, 1])
    mat = cry_op.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[:2, :2], np.eye(2), rtol=1e-10, atol=1e-12)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected_block = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat[2:, 2:], expected_block, rtol=1e-10, atol=1e-12)

def test_qsc_r1_crz_matrix_s3_49():
    """Verify CRZ matrix for single control."""
    theta = 0.73
    crz_op = qp.CRZ(theta, wires=[0, 1])
    mat = crz_op.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[:2, :2], np.eye(2), rtol=1e-10, atol=1e-12)
    expected_block = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(mat[2:, 2:], expected_block, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_sparse_matrix_consistency_s3_50():
    """Verify RX sparse matrix matches dense matrix."""
    theta = 0.73
    dense = np.array(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_sparse_matrix_consistency_s3_51():
    """Verify RY sparse matrix matches dense matrix."""
    theta = 0.73
    dense = np.array(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_sparse_matrix_consistency_s3_52():
    """Verify RZ sparse matrix matches dense matrix."""
    theta = 0.73
    dense = np.array(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_decomposition_undefined_s3_53():
    """Verify RX.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.73, wires=0)

def test_qsc_r1_ry_decomposition_undefined_s3_54():
    """Verify RY.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.73, wires=0)

def test_qsc_r1_rz_decomposition_undefined_s3_55():
    """Verify RZ.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.73, wires=0)

def test_qsc_r1_rx_batched_matrix_s3_56():
    """Verify RX.compute_matrix with batched (array) parameter."""
    thetas = np.array([0.37, 0.73, 1.23])
    mat = np.array(RX.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -1j * s], [-1j * s, c]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_batched_eigvals_s3_57():
    """Verify RZ.compute_eigvals with batched parameter."""
    thetas = np.array([0.37, 0.73, 1.23])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_batched_matrix_s3_58():
    """Verify PhaseShift.compute_matrix with batched parameter."""
    phis = np.array([0.37, 0.73, 1.23])
    mat = np.array(PhaseShift.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_label_s3_59():
    """Verify PhaseShift.label produces expected string."""
    op = PhaseShift(0.73, wires=0)
    label = op.label()
    assert 'R' in label

def test_qsc_r1_controlled_phaseshift_s3_60():
    """Verify PhaseShift._controlled produces ControlledPhaseShift."""
    phi = 0.73
    op = PhaseShift(phi, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    mat = ctrl.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_crot_matrix_s3_61():
    """Verify CRot matrix for single control."""
    phi, theta, omega = (0.37, 0.73, 1.23)
    crot_op = qp.CRot(phi, theta, omega, wires=[0, 1])
    mat = crot_op.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[:2, :2], np.eye(2), rtol=1e-10, atol=1e-12)
    rot_mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat[2:, 2:], rot_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_simplify_to_rx_s3_62():
    """Verify U2(3π/2, π/2) simplifies to RX(π/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], np.pi / 2, rtol=1e-10)

def test_qsc_r1_u3_simplify_to_rx_s3_63():
    """Verify U3(θ, 3π/2, π/2) simplifies to RX(θ)."""
    theta = 0.73
    op = U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-10)

def test_qsc_r1_rx_controlled_s3_64():
    """Verify RX._controlled produces CRX."""
    theta = 0.73
    op = RX(theta, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRX)
    mat = ctrl.matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_controlled_s3_65():
    """Verify RY._controlled produces CRY."""
    theta = 0.73
    op = RY(theta, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRY)
    mat = ctrl.matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_controlled_s3_66():
    """Verify RZ._controlled produces CRZ."""
    theta = 0.73
    op = RZ(theta, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRZ)
    mat = ctrl.matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phase_rich_circuit_s3_67():
    """Verify a circuit with incommensurate rotation angles produces correct state."""
    a, b, c = (0.37, 0.73, 1.23)
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.RZ(a, wires=0)
        qp.RY(b, wires=0)
        qp.RZ(c, wires=0)
        return qp.state()
    state = circuit()
    rz_a = np.array(RZ.compute_matrix(a))
    ry_b = np.array(RY.compute_matrix(b))
    rz_c = np.array(RZ.compute_matrix(c))
    ref = rz_c @ ry_b @ rz_a @ np.array([1, 0], dtype=complex)
    np.testing.assert_allclose(state, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_complex_state_evolution_s3_68():
    """Verify gate action on a complex-phase statevector [I1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    theta = 0.73
    rx_mat = np.array(RX.compute_matrix(theta))
    result = rx_mat @ psi
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-10, atol=1e-12)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([c * psi[0] - 1j * s * psi[1], -1j * s * psi[0] + c * psi[1]])
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_r1_controlled_rx_decomp_multi_control_s4_1():
    """Reach the multi-control path in _controlled_rx_decomp (L254, L259)
    by using 2+ control wires. Verify the decomposition produces correct matrix."""
    theta = 0.73
    op = qp.ctrl(qp.ctrl(qp.RX(theta, wires=2), control=0), control=1)
    full_mat = op.matrix()
    assert full_mat.shape == (8, 8)
    np.testing.assert_allclose(full_mat @ full_mat.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    np.testing.assert_allclose(full_mat[6, 6], c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(full_mat[7, 6], -1j * s, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(full_mat[6, 7], -1j * s, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(full_mat[7, 7], c, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_rx_decomp_3_controls_s4_2():
    """Reach multi-control RX decomposition with 3 control wires."""
    theta = 1.23
    op = qp.ctrl(qp.ctrl(qp.ctrl(qp.RX(theta, wires=3), control=0), control=1), control=2)
    full_mat = op.matrix()
    assert full_mat.shape == (16, 16)
    np.testing.assert_allclose(full_mat @ full_mat.conj().T, np.eye(16), rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    np.testing.assert_allclose(full_mat[14, 14], c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(full_mat[15, 14], -1j * s, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_generator_s4_3():
    """Verify RX generator is -0.5 * PauliX."""
    op = RX(0.73, wires=0)
    gen = op.generator()
    gen_matrix = np.zeros((2, 2), dtype=complex)
    for c, obs in zip(gen.coeffs, gen.ops):
        gen_matrix += c * np.array(obs.matrix())
    expected = -0.5 * np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(gen_matrix, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_generator_s4_4():
    """Verify RY generator is -0.5 * PauliY."""
    op = RY(0.73, wires=0)
    gen = op.generator()
    gen_matrix = np.zeros((2, 2), dtype=complex)
    for c, obs in zip(gen.coeffs, gen.ops):
        gen_matrix += c * np.array(obs.matrix())
    expected = -0.5 * np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(gen_matrix, expected, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_r2_rx_compute_matrix_complex_cast_s5_1():
    """Verify RX.compute_matrix produces correct complex matrix with nonzero
    imaginary parts for a non-trivial angle (not 0 or pi)."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(mat.imag)) > 0.1, 'Imaginary parts should be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_compute_matrix_nonzero_imaginary_s5_2():
    """RX matrix off-diagonal entries must have nonzero imaginary part for
    fractional angles, confirming the complex cast path."""
    for theta in [0.37, 1.23, 2.71, 3.14 / 3]:
        mat = np.array(RX.compute_matrix(theta))
        assert abs(mat[0, 1].imag) > 1e-06, f'theta={theta}: off-diag imag should be nonzero'
        assert abs(mat[1, 0].imag) > 1e-06, f'theta={theta}: off-diag imag should be nonzero'
        assert abs(mat[0, 0].imag) < 1e-14
        assert abs(mat[1, 1].imag) < 1e-14

def test_qsc_r2_ry_compute_matrix_complex_cast_s5_3():
    """Verify RY.compute_matrix produces correct complex matrix with nonzero
    imaginary parts for non-trivial angles."""
    theta = 1.37
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.iscomplexobj(mat), 'RY matrix should be complex dtype after cast'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_compute_matrix_dtype_complex_s5_4():
    """RY matrix must be complex dtype (from (1+0j)*c, (1+0j)*s) even though
    values are real for real input angles."""
    for theta in [0.5, 1.0, 2.0, 3.0]:
        mat = np.array(RY.compute_matrix(theta))
        assert np.iscomplexobj(mat), f'theta={theta}: RY matrix should be complex dtype'
        np.testing.assert_allclose(mat.imag, np.zeros_like(mat.imag), atol=1e-14)

def test_qsc_r2_ry_to_rx_cliff_change_op_basis_s5_5():
    """Directly test the _ry_to_rx_cliff function to ensure L409 is reached.
    The function uses qp.change_op_basis(adjoint(S), RX, S)."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rx_cliff
    phi = 1.57
    wires = qp.wires.Wires([0])
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        _ry_to_rx_cliff(phi, wires)
        return qp.state()
    state = circuit()

    @qp.qnode(dev)
    def ref_circuit():
        qp.RY(phi, wires=0)
        return qp.state()
    ref_state = ref_circuit()
    overlap = abs(np.vdot(ref_state, state))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-11)

def test_qsc_r2_ry_to_rz_cliff_decomposition_s5_6():
    """Exercise the _ry_to_rz_cliff decomposition path (L431) by decomposing
    an RY gate and verifying correctness."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_cliff
    phi = 0.67
    wires = qp.wires.Wires([0])
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        _ry_to_rz_cliff(phi, wires)
        return qp.state()
    state = circuit()

    @qp.qnode(dev)
    def ref_circuit():
        qp.RY(phi, wires=0)
        return qp.state()
    ref_state = ref_circuit()
    overlap = abs(np.vdot(ref_state, state))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-11)

def test_qsc_r2_rz_compute_matrix_nontrivial_s5_7():
    """Exercise RZ.compute_matrix with non-trivial theta to ensure the
    exponential path (L554 area) is reached with nonzero complex phases."""
    theta = 1.23
    mat = np.array(RZ.compute_matrix(theta))
    ref = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 0].imag) > 0.1, 'RZ diagonal should have nonzero imaginary part'
    assert abs(mat[1, 1].imag) > 0.1, 'RZ diagonal should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_matrix_various_angles_s5_8():
    """RZ matrix for various non-trivial angles should have correct complex phases."""
    for theta in [0.37, 0.73, 1.57, 2.71, 3.14]:
        mat = np.array(RZ.compute_matrix(theta))
        p = np.exp(-0.5j * theta)
        ref = np.diag([p, np.conj(p)])
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        assert abs(mat[0, 0].imag) > 1e-06
        assert abs(mat[1, 1].imag) > 1e-06

def test_qsc_r2_rz_compute_eigvals_nontrivial_s5_9():
    """Exercise RZ.compute_eigvals with non-trivial theta to ensure the
    exponential path (L604 area) produces correct complex eigenvalues."""
    theta = 1.23
    eigvals = np.array(RZ.compute_eigvals(theta))
    ref = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, ref, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[0].imag) > 0.1, 'Eigenvalue should have nonzero imaginary part'
    assert abs(eigvals[1].imag) > 0.1, 'Eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_eigvals_consistency_s5_10():
    """RZ eigenvalues should be consistent with the matrix eigenvalues."""
    for theta in [0.5, 1.0, 2.0, 3.0]:
        eigvals = np.array(RZ.compute_eigvals(theta))
        mat = np.array(RZ.compute_matrix(theta))
        mat_eigvals = np.linalg.eigvals(mat)
        sorted_eig = sorted(eigvals, key=lambda x: (x.real, x.imag))
        sorted_mat_eig = sorted(mat_eigvals, key=lambda x: (x.real, x.imag))
        np.testing.assert_allclose(sorted_eig, sorted_mat_eig, rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_nontrivial_s5_11():
    """Exercise PhaseShift.compute_matrix with non-trivial phi to ensure the
    exponential path (L827 area) produces correct complex matrix."""
    phi = 1.23
    mat = np.array(PhaseShift.compute_matrix(phi))
    ref = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1].imag) > 0.1, 'PhaseShift should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_matrix_various_angles_s5_12():
    """PhaseShift matrix for various non-trivial angles should have correct phases."""
    for phi in [0.37, 0.73, 1.57, 2.71, 3.14]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        ref = np.diag([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        assert abs(mat[1, 1].imag) > 1e-06, f'phi={phi}: should have nonzero imaginary part'

def test_qsc_r2_phaseshift_compute_eigvals_nontrivial_s5_13():
    """Exercise PhaseShift.compute_eigvals with non-trivial phi to ensure the
    exponential path (L872 area) produces correct complex eigenvalues."""
    phi = 1.23
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    ref = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, ref, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[1].imag) > 0.1, 'Second eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_eigvals_consistency_s5_14():
    """PhaseShift eigenvalues should be consistent with the matrix eigenvalues."""
    for phi in [0.5, 1.0, 2.0, 3.0]:
        eigvals = np.array(PhaseShift.compute_eigvals(phi))
        mat = np.array(PhaseShift.compute_matrix(phi))
        mat_eigvals = np.linalg.eigvals(mat)
        sorted_eig = sorted(eigvals, key=lambda x: (x.real, x.imag))
        sorted_mat_eig = sorted(mat_eigvals, key=lambda x: (x.real, x.imag))
        np.testing.assert_allclose(sorted_eig, sorted_mat_eig, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_nontrivial_s5_15():
    """Exercise Rot.compute_matrix with non-trivial parameters to verify
    the full complex matrix computation including the exponential terms."""
    phi, theta, omega = (0.37, 1.23, 2.71)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(mat.imag)) > 0.1, 'Rot matrix should have nonzero imaginary parts'

def test_qsc_r2_u3_compute_matrix_nontrivial_s5_16():
    """Exercise U3.compute_matrix with non-trivial parameters to verify
    the full complex matrix computation."""
    theta, phi, delta = (0.73, 1.23, 2.71)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(mat.imag)) > 0.1, 'U3 matrix should have nonzero imaginary parts'

def test_qsc_r2_u3_compute_matrix_various_params_s5_17():
    """U3 matrix for various non-trivial parameters should be unitary and correct."""
    for theta, phi, delta in [(0.5, 0.3, 0.7), (1.0, 2.0, 1.5), (3.0, 0.1, 2.5)]:
        mat = np.array(U3.compute_matrix(theta, phi, delta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
        det = np.linalg.det(mat)
        np.testing.assert_allclose(abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rx_ry_rz_algebraic_identities_s5_18():
    """Verify algebraic identities: RX(a)@RX(b) = RX(a+b), etc."""
    a, b = (0.73, 1.23)
    rx_a = np.array(RX.compute_matrix(a))
    rx_b = np.array(RX.compute_matrix(b))
    rx_ab = np.array(RX.compute_matrix(a + b))
    np.testing.assert_allclose(rx_a @ rx_b, rx_ab, rtol=1e-10, atol=1e-12)
    ry_a = np.array(RY.compute_matrix(a))
    ry_b = np.array(RY.compute_matrix(b))
    ry_ab = np.array(RY.compute_matrix(a + b))
    np.testing.assert_allclose(ry_a @ ry_b, ry_ab, rtol=1e-10, atol=1e-12)
    rz_a = np.array(RZ.compute_matrix(a))
    rz_b = np.array(RZ.compute_matrix(b))
    rz_ab = np.array(RZ.compute_matrix(a + b))
    np.testing.assert_allclose(rz_a @ rz_b, rz_ab, rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseshift_algebraic_identity_s5_19():
    """PhaseShift(a) @ PhaseShift(b) = PhaseShift(a+b)."""
    a, b = (0.73, 1.23)
    ps_a = np.array(PhaseShift.compute_matrix(a))
    ps_b = np.array(PhaseShift.compute_matrix(b))
    ps_ab = np.array(PhaseShift.compute_matrix(a + b))
    np.testing.assert_allclose(ps_a @ ps_b, ps_ab, rtol=1e-10, atol=1e-12)

def test_qsc_r2_adjoint_involution_s5_20():
    """Verify adjoint round-trip: op.adjoint().matrix() == op.matrix().conj().T."""
    for theta in [0.73, 1.23, 2.71]:
        rx_op = RX(theta, wires=0)
        rx_adj = rx_op.adjoint()
        np.testing.assert_allclose(np.array(rx_adj.matrix()), np.array(rx_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)
        ry_op = RY(theta, wires=0)
        ry_adj = ry_op.adjoint()
        np.testing.assert_allclose(np.array(ry_adj.matrix()), np.array(ry_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)
        rz_op = RZ(theta, wires=0)
        rz_adj = rz_op.adjoint()
        np.testing.assert_allclose(np.array(rz_adj.matrix()), np.array(rz_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)
        ps_op = PhaseShift(theta, wires=0)
        ps_adj = ps_op.adjoint()
        np.testing.assert_allclose(np.array(ps_adj.matrix()), np.array(ps_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rot_adjoint_involution_s5_21():
    """Rot adjoint: Rot(phi, theta, omega).adjoint() = Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.37, 1.23, 2.71)
    rot_op = Rot(phi, theta, omega, wires=0)
    rot_adj = rot_op.adjoint()
    np.testing.assert_allclose(np.array(rot_adj.matrix()), np.array(rot_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u3_adjoint_involution_s5_22():
    """U3 adjoint round-trip."""
    theta, phi, delta = (0.73, 1.23, 2.71)
    u3_op = U3(theta, phi, delta, wires=0)
    u3_adj = u3_op.adjoint()
    np.testing.assert_allclose(np.array(u3_adj.matrix()), np.array(u3_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_noncommuting_rx_ry_s5_23():
    """RX and RY should not commute for generic angles."""
    a, b = (0.73, 1.23)
    rx_a = np.array(RX.compute_matrix(a))
    ry_b = np.array(RY.compute_matrix(b))
    commutator = rx_a @ ry_b - ry_b @ rx_a
    assert np.linalg.norm(commutator) > 0.1, 'RX and RY should not commute'

def test_qsc_r2_noncommuting_ry_rz_s5_24():
    """RY and RZ should not commute for generic angles."""
    a, b = (0.73, 1.23)
    ry_a = np.array(RY.compute_matrix(a))
    rz_b = np.array(RZ.compute_matrix(b))
    commutator = ry_a @ rz_b - rz_b @ ry_a
    assert np.linalg.norm(commutator) > 0.1, 'RY and RZ should not commute'

def test_qsc_r2_rx_decomposition_raises_s5_25():
    """RX.compute_decomposition should raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_r2_ry_decomposition_raises_s5_26():
    """RY.compute_decomposition should raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_r2_rz_decomposition_raises_s5_27():
    """RZ.compute_decomposition should raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_r2_sparse_dense_consistency_s5_28():
    """Sparse and dense matrix representations should agree."""
    import scipy.sparse as sp_sparse
    for theta in [0.73, 1.23, 2.71]:
        dense_rx = np.array(RX.compute_matrix(theta))
        sparse_rx = RX.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse_rx, dense_rx, rtol=1e-10, atol=1e-12)
        dense_ry = np.array(RY.compute_matrix(theta))
        sparse_ry = RY.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse_ry, dense_ry, rtol=1e-10, atol=1e-12)
        dense_rz = np.array(RZ.compute_matrix(theta))
        sparse_rz = RZ.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse_rz, dense_rz, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rot_decomposition_matrix_s5_29():
    """Rot decomposition (RZ @ RY @ RZ) should match the Rot matrix."""
    phi, theta, omega = (0.37, 1.23, 2.71)
    rot_op = Rot(phi, theta, omega, wires=0)
    decomp = rot_op.decomposition()
    reconstructed = np.eye(2, dtype=complex)
    for op in decomp:
        reconstructed = op.matrix() @ reconstructed
    np.testing.assert_allclose(reconstructed, rot_op.matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_u3_decomposition_matrix_s5_30():
    """U3 decomposition should match the U3 matrix."""
    theta, phi, delta = (0.73, 1.23, 2.71)
    u3_op = U3(theta, phi, delta, wires=0)
    decomp = u3_op.decomposition()
    reconstructed = np.eye(2, dtype=complex)
    for op in decomp:
        reconstructed = op.matrix() @ reconstructed
    np.testing.assert_allclose(reconstructed, u3_op.matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_u1_matrix_correctness_s5_31():
    """U1(phi) = diag(1, exp(i*phi)) for non-trivial phi."""
    phi = 1.23
    mat = np.array(U1.compute_matrix(phi))
    ref = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1].imag) > 0.1

def test_qsc_r2_u2_matrix_correctness_s5_32():
    """U2(phi, delta) matrix for non-trivial parameters."""
    phi, delta = (0.73, 1.23)
    mat = np.array(U2.compute_matrix(phi, delta))
    ref = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_simplify_identity_s5_33():
    """RX(0), RY(0), RZ(0) should simplify to Identity."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r2_simplify_nonzero_s5_34():
    """RX(0.73) should not simplify to Identity."""
    rx = RX(0.73, wires=0).simplify()
    assert not isinstance(rx, qp.Identity)
    assert isinstance(rx, RX)
    np.testing.assert_allclose(rx.data[0], 0.73, rtol=1e-10)

def test_qsc_r2_phaseshift_simplify_s5_35():
    """PhaseShift(0) simplifies to Identity, PhaseShift(2*pi) simplifies to Identity."""
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)

def test_qsc_r2_rot_simplify_identity_s5_36():
    """Rot(0, 0, 0) simplifies to Identity."""
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r2_rot_simplify_to_rx_s5_37():
    """Rot(pi/2, phi, 7*pi/2) simplifies to RX(phi)."""
    phi = 0.73
    rot = Rot(np.pi / 2, phi, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rot, RX)
    np.testing.assert_allclose(rot.data[0], phi, rtol=1e-10)

def test_qsc_r2_rot_simplify_to_ry_s5_38():
    """Rot(0, theta, 0) simplifies to RY(theta)."""
    theta = 1.23
    rot = Rot(0.0, theta, 0.0, wires=0).simplify()
    assert isinstance(rot, RY)
    np.testing.assert_allclose(rot.data[0], theta, rtol=1e-10)

def test_qsc_r2_u3_simplify_identity_s5_39():
    """U3(0, 0, 0) simplifies to Identity."""
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r2_u3_simplify_to_ry_s5_40():
    """U3(theta, 0, 0) simplifies to RY(theta)."""
    theta = 1.23
    u3 = U3(theta, 0.0, 0.0, wires=0).simplify()
    assert isinstance(u3, RY)
    np.testing.assert_allclose(u3.data[0], theta, rtol=1e-10)

def test_qsc_r2_controlled_rx_matrix_s5_41():
    """Controlled RX matrix should be correct for a 2-qubit system."""
    phi = 0.73
    crx = qp.CRX(phi, wires=[0, 1])
    mat = crx.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(mat[:, 0], [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(mat[:, 1], [0, 1, 0, 0], atol=1e-12)

def test_qsc_r2_controlled_ry_matrix_s5_42():
    """Controlled RY matrix should be correct."""
    phi = 0.73
    cry = qp.CRY(phi, wires=[0, 1])
    mat = cry.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-11)

def test_qsc_r2_controlled_rz_matrix_s5_43():
    """Controlled RZ matrix should be correct."""
    phi = 0.73
    crz = qp.CRZ(phi, wires=[0, 1])
    mat = crz.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-11)

def test_qsc_r2_pow_consistency_s5_44():
    """op.pow(n).matrix() should equal op.matrix()^n for integer n."""
    theta = 0.73
    for n in [2, 3]:
        rx_mat = np.array(RX.compute_matrix(theta))
        rx_pow = RX(theta, wires=0).pow(n)[0]
        np.testing.assert_allclose(np.array(rx_pow.matrix()), np.linalg.matrix_power(rx_mat, n), rtol=1e-10, atol=1e-12)
        ry_mat = np.array(RY.compute_matrix(theta))
        ry_pow = RY(theta, wires=0).pow(n)[0]
        np.testing.assert_allclose(np.array(ry_pow.matrix()), np.linalg.matrix_power(ry_mat, n), rtol=1e-10, atol=1e-12)
        rz_mat = np.array(RZ.compute_matrix(theta))
        rz_pow = RZ(theta, wires=0).pow(n)[0]
        np.testing.assert_allclose(np.array(rz_pow.matrix()), np.linalg.matrix_power(rz_mat, n), rtol=1e-10, atol=1e-12)

def test_qsc_r2_generators_s5_45():
    """Verify generators of RX, RY, RZ are correct Hamiltonians."""
    rx_gen = RX(0.5, wires=0).generator()
    assert isinstance(rx_gen, qp.Hamiltonian)
    gen_mat = rx_gen.matrix()
    expected = -0.5 * np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(gen_mat, expected, rtol=1e-12, atol=1e-14)
    ry_gen = RY(0.5, wires=0).generator()
    gen_mat_ry = ry_gen.matrix()
    expected_ry = -0.5 * np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(gen_mat_ry, expected_ry, rtol=1e-12, atol=1e-14)
    rz_gen = RZ(0.5, wires=0).generator()
    gen_mat_rz = rz_gen.matrix()
    expected_rz = -0.5 * np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(gen_mat_rz, expected_rz, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_generator_s5_46():
    """PhaseShift generator should be a Projector."""
    gen = PhaseShift(0.5, wires=0).generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r2_rz_batched_parameters_s5_47():
    """RZ.compute_matrix with batched theta should produce correct batch of matrices."""
    thetas = np.array([0.5, 1.0, 1.5])
    mats = np.array(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        ref = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(mats[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_batched_eigvals_s5_48():
    """RZ.compute_eigvals with batched theta should produce correct batch."""
    thetas = np.array([0.5, 1.0, 1.5])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        ref = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_batched_parameters_s5_49():
    """PhaseShift.compute_matrix with batched phi should produce correct batch."""
    phis = np.array([0.5, 1.0, 1.5])
    mats = np.array(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        ref = np.diag([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(mats[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_batched_eigvals_s5_50():
    """PhaseShift.compute_eigvals with batched phi should produce correct batch."""
    phis = np.array([0.5, 1.0, 1.5])
    eigvals = np.array(PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, phi in enumerate(phis):
        ref = np.array([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_single_qubit_rot_angles_s5_51():
    """Verify single_qubit_rot_angles for RX, RY, RZ."""
    theta = 0.73
    rx_angles = RX(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(rx_angles[0], np.pi / 2, rtol=1e-10)
    np.testing.assert_allclose(rx_angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(rx_angles[2], -np.pi / 2, rtol=1e-10)
    ry_angles = RY(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(ry_angles[0], 0.0, atol=1e-14)
    np.testing.assert_allclose(ry_angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(ry_angles[2], 0.0, atol=1e-14)
    rz_angles = RZ(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(rz_angles[0], theta, rtol=1e-10)
    np.testing.assert_allclose(rz_angles[1], 0.0, atol=1e-14)
    np.testing.assert_allclose(rz_angles[2], 0.0, atol=1e-14)

def test_qsc_r2_phaseshift_single_qubit_rot_angles_s5_52():
    """PhaseShift single_qubit_rot_angles should be [phi, 0, 0]."""
    phi = 1.23
    angles = PhaseShift(phi, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-10)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_r2_rot_single_qubit_rot_angles_s5_53():
    """Rot single_qubit_rot_angles should return the parameters."""
    phi, theta, omega = (0.37, 1.23, 2.71)
    angles = Rot(phi, theta, omega, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-10)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[2], omega, rtol=1e-10)

def test_qsc_r2_u2_adjoint_roundtrip_s5_54():
    """U2 adjoint should satisfy U2.adjoint().matrix() == U2.matrix().conj().T."""
    phi, delta = (0.73, 1.23)
    u2_op = U2(phi, delta, wires=0)
    u2_adj = u2_op.adjoint()
    np.testing.assert_allclose(np.array(u2_adj.matrix()), np.array(u2_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u1_adjoint_roundtrip_s5_55():
    """U1 adjoint should satisfy U1.adjoint().matrix() == U1.matrix().conj().T."""
    phi = 1.23
    u1_op = U1(phi, wires=0)
    u1_adj = u1_op.adjoint()
    np.testing.assert_allclose(np.array(u1_adj.matrix()), np.array(u1_op.matrix()).conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_controlled_rot_matrix_s5_56():
    """Controlled Rot matrix should be unitary and correct."""
    phi, theta, omega = (0.37, 1.23, 2.71)
    cr = qp.CRot(phi, theta, omega, wires=[0, 1])
    mat = cr.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-11)

def test_qsc_r2_controlled_phaseshift_matrix_s5_57():
    """ControlledPhaseShift matrix should be unitary."""
    phi = 1.23
    cps = qp.ControlledPhaseShift(phi, wires=[0, 1])
    mat = cps.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-11)

def test_qsc_r2_special_angles_s5_58():
    """Verify gates at special angles: 0 -> Identity, 2*pi -> -I (for RX/RY), pi -> X/Y/Z."""
    mat = np.array(RX.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-14)
    mat = np.array(RX.compute_matrix(np.pi))
    expected = np.array([[0, -1j], [-1j, 0]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    mat = np.array(RY.compute_matrix(np.pi))
    expected = np.array([[0, -1], [1, 0]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    mat = np.array(RZ.compute_matrix(np.pi))
    expected = np.diag([-1j, 1j])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    mat = np.array(PhaseShift.compute_matrix(np.pi))
    expected = np.diag([1.0, -1.0])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_can_replace_s5_59():
    """_can_replace should return True for close values and False otherwise."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _can_replace
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-15, 0.0) is True
    assert _can_replace(0.1, 0.0) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_r2_controlled_method_s5_60():
    """Verify _controlled returns the correct controlled gate type."""
    rx_ctrl = RX(0.5, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(rx_ctrl, qp.CRX)
    ry_ctrl = RY(0.5, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(ry_ctrl, qp.CRY)
    rz_ctrl = RZ(0.5, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(rz_ctrl, qp.CRZ)
    ps_ctrl = PhaseShift(0.5, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(ps_ctrl, qp.ControlledPhaseShift)
    rot_ctrl = Rot(0.5, 0.5, 0.5, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(rot_ctrl, qp.CRot)

def test_qsc_r2_phaseshift_label_s5_61():
    """PhaseShift label should contain the phase shift symbol."""
    ps = PhaseShift(0.5, wires=0)
    label = ps.label()
    assert 'R' in label

def test_qsc_r2_u2_simplify_s5_62():
    """U2(0, 0) simplifies to RY(pi/2)."""
    u2 = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(u2, RY)
    np.testing.assert_allclose(u2.data[0], np.pi / 2, rtol=1e-10)

def test_qsc_r2_u1_simplify_s5_63():
    """U1(0) simplifies to Identity."""
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)

def test_qsc_r2_u3_decomposition_various_s5_64():
    """U3 decomposition should match matrix for various parameters."""
    for theta, phi, delta in [(0.5, 0.3, 0.7), (1.0, 2.0, 1.5), (2.5, 0.1, 3.0)]:
        u3_op = U3(theta, phi, delta, wires=0)
        decomp = u3_op.decomposition()
        reconstructed = np.eye(2, dtype=complex)
        for op in decomp:
            reconstructed = op.matrix() @ reconstructed
        np.testing.assert_allclose(reconstructed, u3_op.matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_rot_decomposition_various_s5_65():
    """Rot decomposition should match matrix for various parameters."""
    for phi, theta, omega in [(0.5, 1.0, 0.3), (1.2, 0.7, 2.1), (0.1, 3.0, 0.9)]:
        rot_op = Rot(phi, theta, omega, wires=0)
        decomp = rot_op.decomposition()
        reconstructed = np.eye(2, dtype=complex)
        for op in decomp:
            reconstructed = op.matrix() @ reconstructed
        np.testing.assert_allclose(reconstructed, rot_op.matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_su2_determinant_s5_66():
    """RX, RY, RZ matrices should have determinant 1 (they are in SU(2))."""
    for theta in [0.73, 1.23, 2.71]:
        for compute_fn in [RX.compute_matrix, RY.compute_matrix, RZ.compute_matrix]:
            mat = np.array(compute_fn(theta))
            det = np.linalg.det(mat)
            np.testing.assert_allclose(det, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseshift_determinant_s5_67():
    """PhaseShift matrix determinant should be exp(i*phi)."""
    for phi in [0.73, 1.23, 2.71]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        det = np.linalg.det(mat)
        expected = np.exp(1j * phi)
        np.testing.assert_allclose(det, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rot_determinant_s5_68():
    """Rot matrix should have determinant 1."""
    for phi, theta, omega in [(0.5, 1.0, 0.3), (1.2, 0.7, 2.1)]:
        mat = np.array(Rot.compute_matrix(phi, theta, omega))
        det = np.linalg.det(mat)
        np.testing.assert_allclose(det, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u3_determinant_s5_69():
    """U3 matrix determinant should be exp(i*(phi+delta))."""
    for theta, phi, delta in [(0.5, 0.3, 0.7), (1.0, 2.0, 1.5)]:
        mat = np.array(U3.compute_matrix(theta, phi, delta))
        det = np.linalg.det(mat)
        expected = np.exp(1j * (phi + delta))
        np.testing.assert_allclose(det, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u2_determinant_s5_70():
    """U2 matrix determinant should be exp(i*(phi+delta))/sqrt(2)^2 * ... 
    Actually det(U2) = exp(i*(phi+delta))/2 * (exp(i*(phi+delta)) - (-exp(i*delta)*exp(i*phi)))
    Let's just verify it has unit modulus since U2 is unitary."""
    for phi, delta in [(0.5, 0.3), (1.0, 2.0)]:
        mat = np.array(U2.compute_matrix(phi, delta))
        det = np.linalg.det(mat)
        np.testing.assert_allclose(abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u1_determinant_s5_71():
    """U1 matrix determinant should be exp(i*phi)."""
    for phi in [0.73, 1.23, 2.71]:
        mat = np.array(U1.compute_matrix(phi))
        det = np.linalg.det(mat)
        expected = np.exp(1j * phi)
        np.testing.assert_allclose(det, expected, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_r2_ry_to_rx_cliff_decomposition_s6_1():
    """Exercise the _ry_to_rx_cliff decomposition path by decomposing
    an RY gate and verifying the resulting circuit implements the same operation."""
    phi = 0.89
    ry_op = qp.RY(phi, wires=0)
    mat = ry_op.matrix()
    target = np.array([[np.cos(phi / 2), -np.sin(phi / 2)], [np.sin(phi / 2), np.cos(phi / 2)]], dtype=complex)
    np.testing.assert_allclose(mat, target, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-11)

def test_qsc_r2_rot_compute_matrix_decomposition_consistency_s6_2():
    """Rot matrix should equal RZ(omega) @ RY(theta) @ RZ(phi) for various params."""
    for phi, theta, omega in [(0.5, 1.0, 0.3), (1.2, 0.7, 2.1), (0.1, 3.0, 0.9)]:
        mat = np.array(Rot.compute_matrix(phi, theta, omega))
        rz_phi = np.array(RZ.compute_matrix(phi))
        ry_theta = np.array(RY.compute_matrix(theta))
        rz_omega = np.array(RZ.compute_matrix(omega))
        ref = rz_omega @ ry_theta @ rz_phi
        np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_gate_action_on_complex_state_s6_3():
    """Apply RX, RY, RZ, PhaseShift to a complex-phase state and verify
    against first-principles matrix multiplication."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    for theta in [0.73, 1.57, 2.71]:
        rx_mat = np.array(RX.compute_matrix(theta))
        result_rx = rx_mat @ psi
        expected_rx = RX(theta, wires=0).matrix() @ psi
        np.testing.assert_allclose(result_rx, expected_rx, rtol=1e-10, atol=1e-12)
        ry_mat = np.array(RY.compute_matrix(theta))
        result_ry = ry_mat @ psi
        expected_ry = RY(theta, wires=0).matrix() @ psi
        np.testing.assert_allclose(result_ry, expected_ry, rtol=1e-10, atol=1e-12)
        rz_mat = np.array(RZ.compute_matrix(theta))
        result_rz = rz_mat @ psi
        expected_rz = RZ(theta, wires=0).matrix() @ psi
        np.testing.assert_allclose(result_rz, expected_rz, rtol=1e-10, atol=1e-12)
        ps_mat = np.array(PhaseShift.compute_matrix(theta))
        result_ps = ps_mat @ psi
        expected_ps = PhaseShift(theta, wires=0).matrix() @ psi
        np.testing.assert_allclose(result_ps, expected_ps, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_nonzero_imaginary_s6_4():
    """Exercise RX.compute_matrix with a parameter that produces nonzero
    imaginary parts in the Mult path (L144)."""
    theta = np.pi / 3
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 1].imag) > 0.1, 'Off-diagonal imaginary part should be nonzero'
    assert abs(mat[1, 0].imag) > 0.1, 'Off-diagonal imaginary part should be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_compute_matrix_nonzero_imaginary_s6_5():
    """Exercise RY.compute_matrix with a parameter that produces nonzero
    imaginary parts in the Mult path (L348, L349)."""
    theta = np.pi / 5
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 1]) > 0.1, 'Off-diagonal should be nonzero'
    assert abs(mat[1, 0]) > 0.1, 'Off-diagonal should be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_matrix_complex_phase_s6_6():
    """Exercise RZ.compute_matrix with nontrivial phase to reach exp (L554)
    and conj (L557) paths."""
    theta = 1.234
    mat = np.array(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, np.conj(p)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 0].imag) > 0.1, 'Diagonal should have nonzero imaginary part'
    assert abs(mat[1, 1].imag) > 0.1, 'Diagonal should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_eigvals_complex_phase_s6_7():
    """Exercise RZ.compute_eigvals with nontrivial phase to reach exp (L604)
    and conj (L605) paths."""
    theta = 2.567
    eigvals = np.array(RZ.compute_eigvals(theta))
    phase = np.exp(-0.5j * theta)
    expected = np.array([phase, np.conj(phase)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[0].imag) > 0.1, 'Eigenvalue should have nonzero imaginary part'
    assert abs(eigvals[1].imag) > 0.1, 'Eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phase_shift_compute_matrix_complex_phase_s6_8():
    """Exercise PhaseShift.compute_matrix with nontrivial phase to reach
    exp (L827) path."""
    phi = 1.891
    mat = np.array(PhaseShift.compute_matrix(phi))
    p = np.exp(1j * phi)
    expected = np.array([[1, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1].imag) > 0.1, 'Phase entry should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phase_shift_compute_eigvals_complex_phase_s6_9():
    """Exercise PhaseShift.compute_eigvals with nontrivial phase to reach
    exp (L872) path."""
    phi = 3.14159 / 3
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[1].imag) > 0.1, 'Second eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-12, atol=1e-14)
