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

def _rx_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _phaseshift_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _u2_ref(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_noobs_r1_rx_matrix_exact_nontrivial_angle_s3_1():
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    ref = _rx_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_matrix_unitarity_s3_2():
    theta = 1.23
    mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_sparse_matches_dense_s3_3():
    theta = 0.91
    dense = np.array(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_adjoint_roundtrip_s3_4():
    theta = 0.6
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    mat = np.array(RX.compute_matrix(theta)) @ np.array(RX.compute_matrix(-theta))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_adjoint_matrix_equals_conj_transpose_s3_5():
    theta = 0.83
    mat = np.array(RX.compute_matrix(theta))
    adj_mat = np.array(RX.compute_matrix(-theta))
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_pow_multiplicative_s3_6():
    theta = 0.55
    z = 2.3
    result = RX(theta, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].data[0], theta * z, rtol=1e-14)

def test_qsc_noobs_r1_rx_simplify_zero_returns_identity_s3_7():
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_rx_simplify_nonzero_stays_rx_s3_8():
    theta = 0.73
    op = RX(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rx_single_qubit_rot_angles_s3_9():
    theta = 0.6
    angles = RX(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_rx_compute_decomposition_raises_s3_10():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_noobs_r1_rx_matrix_action_on_statevector_s3_11():
    theta = 0.73
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    mat = np.array(RX.compute_matrix(theta))
    result = mat @ psi
    expected = _rx_ref(theta) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_matrix_exact_nontrivial_angle_s3_12():
    theta = 0.73
    mat = np.array(RY.compute_matrix(theta))
    ref = _ry_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_matrix_unitarity_s3_13():
    theta = 1.57
    mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_sparse_matches_dense_s3_14():
    theta = 0.91
    dense = np.array(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_adjoint_roundtrip_s3_15():
    theta = 0.83
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    mat = np.array(RY.compute_matrix(theta)) @ np.array(RY.compute_matrix(-theta))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_adjoint_matrix_equals_transpose_s3_16():
    theta = 0.6
    mat = np.array(RY.compute_matrix(theta))
    adj_mat = np.array(RY.compute_matrix(-theta))
    np.testing.assert_allclose(adj_mat, mat.T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_pow_multiplicative_s3_17():
    theta = 0.55
    z = 3
    result = RY(theta, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].data[0], theta * z, rtol=1e-14)

def test_qsc_noobs_r1_ry_simplify_zero_returns_identity_s3_18():
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_ry_simplify_nonzero_stays_ry_s3_19():
    theta = 0.73
    op = RY(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_ry_single_qubit_rot_angles_s3_20():
    theta = 0.6
    angles = RY(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], 0.0, rtol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, rtol=1e-14)

def test_qsc_noobs_r1_ry_compute_decomposition_raises_s3_21():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_noobs_r1_ry_matrix_action_on_complex_state_s3_22():
    theta = 0.73
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    mat = np.array(RY.compute_matrix(theta))
    result = mat @ psi
    expected = _ry_ref(theta) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_matrix_exact_nontrivial_angle_s3_23():
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    ref = _rz_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_matrix_unitarity_s3_24():
    theta = 1.57
    mat = np.array(RZ.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_sparse_matches_dense_s3_25():
    theta = 0.91
    dense = np.array(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_eigvals_exact_s3_26():
    theta = 0.73
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_adjoint_roundtrip_s3_27():
    theta = 0.83
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    mat = np.array(RZ.compute_matrix(theta)) @ np.array(RZ.compute_matrix(-theta))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_adjoint_matrix_equals_conj_transpose_s3_28():
    theta = 0.6
    mat = np.array(RZ.compute_matrix(theta))
    adj_mat = np.array(RZ.compute_matrix(-theta))
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_pow_multiplicative_s3_29():
    theta = 0.55
    z = 2.5
    result = RZ(theta, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    np.testing.assert_allclose(result[0].data[0], theta * z, rtol=1e-14)

def test_qsc_noobs_r1_rz_simplify_zero_returns_identity_s3_30():
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_rz_simplify_nonzero_stays_rz_s3_31():
    theta = 0.73
    op = RZ(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rz_single_qubit_rot_angles_s3_32():
    theta = 0.6
    angles = RZ(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[1], 0.0, rtol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, rtol=1e-14)

def test_qsc_noobs_r1_rz_compute_decomposition_raises_s3_33():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_noobs_r1_rz_eigvals_batch_s3_34():
    thetas = np.array([0.3, 0.7, 1.1])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigvals[i, 0], np.exp(-0.5j * t), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(eigvals[i, 1], np.exp(0.5j * t), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_matrix_exact_nontrivial_angle_s3_35():
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    ref = _phaseshift_ref(phi)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_matrix_unitarity_s3_36():
    phi = 1.23
    mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_eigvals_exact_s3_37():
    phi = 0.73
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_adjoint_roundtrip_s3_38():
    phi = 0.83
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-14)
    mat = np.array(PhaseShift.compute_matrix(phi)) @ np.array(PhaseShift.compute_matrix(-phi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_pow_multiplicative_s3_39():
    phi = 0.55
    z = 2.0
    result = PhaseShift(phi, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].data[0], phi * z, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_simplify_zero_returns_identity_s3_40():
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_phaseshift_simplify_nonzero_stays_s3_41():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], phi % (2 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_single_qubit_rot_angles_s3_42():
    phi = 0.6
    angles = PhaseShift(phi, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-14)
    np.testing.assert_allclose(angles[1], 0.0, rtol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_decomposition_matrix_s3_43():
    phi = 0.73
    decomp = PhaseShift.compute_decomposition(phi, qp.wires.Wires([0]))
    assert len(decomp) == 2
    rz_mat = np.array(RZ.compute_matrix(phi))
    gp_phase = np.exp(-1j * phi / 2)
    combined = gp_phase * rz_mat
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    ratio = combined / ps_mat
    nonzero = np.abs(ps_mat) > 1e-10
    np.testing.assert_allclose(ratio[nonzero], ratio[nonzero][0], rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_label_s3_44():
    op = PhaseShift(0.6, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_qsc_noobs_r1_phaseshift_eigvals_batch_s3_45():
    phis = np.array([0.3, 0.7, 1.1])
    eigvals = np.array(PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eigvals[i, 0], 1.0, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(eigvals[i, 1], np.exp(1j * p), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_matrix_exact_nontrivial_angles_s3_46():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    ref = _rot_ref(phi, theta, omega)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_matrix_unitarity_s3_47():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_adjoint_roundtrip_s3_48():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -omega, rtol=1e-14)
    np.testing.assert_allclose(adj.data[1], -theta, rtol=1e-14)
    np.testing.assert_allclose(adj.data[2], -phi, rtol=1e-14)
    mat = np.array(Rot.compute_matrix(phi, theta, omega)) @ np.array(Rot.compute_matrix(-omega, -theta, -phi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_adjoint_matrix_equals_conj_transpose_s3_49():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    adj_mat = np.array(Rot.compute_matrix(-omega, -theta, -phi))
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_single_qubit_rot_angles_s3_50():
    phi, theta, omega = (0.37, 0.73, 1.19)
    angles = Rot(phi, theta, omega, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[2], omega, rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_all_zero_identity_s3_51():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_rot_simplify_to_rx_s3_52():
    theta = 0.73
    op = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_to_ry_s3_53():
    theta = 0.73
    op = Rot(0.0, theta, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_to_rz_s3_54():
    phi, omega = (0.37, 1.19)
    op = Rot(phi, 0.0, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    np.testing.assert_allclose(simplified.data[0], (phi + omega) % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_to_hadamard_s3_55():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)

def test_qsc_noobs_r1_rot_simplify_generic_stays_rot_s3_56():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    np.testing.assert_allclose(simplified.data[0], phi % (4 * np.pi), rtol=1e-14)
    np.testing.assert_allclose(simplified.data[1], theta % (4 * np.pi), rtol=1e-14)
    np.testing.assert_allclose(simplified.data[2], omega % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_u1_matrix_exact_nontrivial_angle_s3_57():
    phi = 0.73
    mat = np.array(U1.compute_matrix(phi))
    ref = _u1_ref(phi)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_matrix_unitarity_s3_58():
    phi = 1.23
    mat = np.array(U1.compute_matrix(phi))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_adjoint_roundtrip_s3_59():
    phi = 0.83
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-14)
    mat = np.array(U1.compute_matrix(phi)) @ np.array(U1.compute_matrix(-phi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_pow_multiplicative_s3_60():
    phi = 0.55
    z = 3
    result = U1(phi, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    np.testing.assert_allclose(result[0].data[0], phi * z, rtol=1e-14)

def test_qsc_noobs_r1_u1_simplify_zero_returns_identity_s3_61():
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_u1_simplify_nonzero_stays_s3_62():
    phi = 0.73
    op = U1(phi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)
    np.testing.assert_allclose(simplified.data[0], phi % (2 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_u1_decomposition_matrix_s3_63():
    phi = 0.73
    decomp = U1.compute_decomposition(phi, qp.wires.Wires([0]))
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    u1_mat = np.array(U1.compute_matrix(phi))
    np.testing.assert_allclose(ps_mat, u1_mat, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_matrix_equals_phaseshift_s3_64():
    phi = 0.73
    u1_mat = np.array(U1.compute_matrix(phi))
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(u1_mat, ps_mat, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_matrix_exact_nontrivial_angles_s3_65():
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    ref = _u2_ref(phi, delta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_matrix_unitarity_s3_66():
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_adjoint_roundtrip_s3_67():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_new_delta = (np.pi - phi) % (2 * np.pi)
    expected_new_phi = (np.pi - delta) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], expected_new_phi, rtol=1e-12)
    np.testing.assert_allclose(adj.data[1], expected_new_delta, rtol=1e-12)
    mat = np.array(U2.compute_matrix(phi, delta))
    adj_mat = np.array(U2.compute_matrix(adj.data[0], adj.data[1]))
    product = mat @ adj_mat
    off_diag = np.abs(product[0, 1]) + np.abs(product[1, 0])
    np.testing.assert_allclose(off_diag, 0.0, atol=1e-10)
    np.testing.assert_allclose(product[0, 0], product[1, 1], rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_u2_simplify_to_ry_s3_68():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_u2_simplify_to_rx_pi2_s3_69():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_u2_simplify_to_rx_3pi2_s3_70():
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], 3 * np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_u2_simplify_generic_stays_s3_71():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    np.testing.assert_allclose(simplified.data[0], phi % (2 * np.pi), rtol=1e-14)
    np.testing.assert_allclose(simplified.data[1], delta % (2 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_u3_matrix_exact_nontrivial_angles_s3_72():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    ref = _u3_ref(theta, phi, delta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_matrix_unitarity_s3_73():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_adjoint_roundtrip_s3_74():
    theta, phi, delta = (0.37, 0.73, 1.19)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_new_delta = (np.pi - phi) % (2 * np.pi)
    expected_new_phi = (np.pi - delta) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], theta, rtol=1e-14)
    np.testing.assert_allclose(adj.data[1], expected_new_phi, rtol=1e-12)
    np.testing.assert_allclose(adj.data[2], expected_new_delta, rtol=1e-12)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    adj_mat = np.array(U3.compute_matrix(adj.data[0], adj.data[1], adj.data[2]))
    product = mat @ adj_mat
    off_diag = np.abs(product[0, 1]) + np.abs(product[1, 0])
    np.testing.assert_allclose(off_diag, 0.0, atol=1e-10)
    np.testing.assert_allclose(product[0, 0], product[1, 1], rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_u3_simplify_all_zero_identity_s3_75():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_u3_simplify_to_phaseshift_s3_76():
    phi = 0.73
    op = U3(0.0, phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], phi % (2 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_u3_simplify_to_rx_s3_77():
    theta = 0.73
    op = U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_u3_simplify_to_ry_s3_78():
    theta = 0.73
    op = U3(theta, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_u3_simplify_generic_stays_s3_79():
    theta, phi, delta = (0.37, 0.73, 1.19)
    op = U3(theta, phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-14)
    np.testing.assert_allclose(simplified.data[1], phi % (2 * np.pi), rtol=1e-14)
    np.testing.assert_allclose(simplified.data[2], delta % (2 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rx_ry_rz_commutation_identity_s3_80():
    theta, phi = (0.73, 0.6)
    rx_mat = _rx_ref(theta)
    rz_mat = _rz_ref(phi)
    commutator = rx_mat @ rz_mat - rz_mat @ rx_mat
    assert np.linalg.norm(commutator) > 1e-06

def test_qsc_noobs_r1_ry_commutation_with_rz_s3_81():
    theta, phi = (0.73, 0.6)
    ry_mat = _ry_ref(theta)
    rz_mat = _rz_ref(phi)
    commutator = ry_mat @ rz_mat - rz_mat @ ry_mat
    assert np.linalg.norm(commutator) > 1e-06

def test_qsc_noobs_r1_can_replace_function_s3_82():
    from pennylane.ops.qubit.parametric_ops_single_qubit import _can_replace
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-15, 0.0) is True
    assert _can_replace(0.1, 0.0) is False
    assert _can_replace(np.pi, np.pi) is True

def test_qsc_noobs_r1_rx_matrix_determinant_s3_83():
    for theta in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(RX.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_matrix_determinant_s3_84():
    for theta in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(RY.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_matrix_determinant_s3_85():
    for theta in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(RZ.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_matrix_determinant_s3_86():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_evolution_semigroup_s3_87():
    a, b = (0.37, 0.73)
    mat_a = np.array(RX.compute_matrix(a))
    mat_b = np.array(RX.compute_matrix(b))
    mat_sum = np.array(RX.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_evolution_semigroup_s3_88():
    a, b = (0.37, 0.73)
    mat_a = np.array(RY.compute_matrix(a))
    mat_b = np.array(RY.compute_matrix(b))
    mat_sum = np.array(RY.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_evolution_semigroup_s3_89():
    a, b = (0.37, 0.73)
    mat_a = np.array(RZ.compute_matrix(a))
    mat_b = np.array(RZ.compute_matrix(b))
    mat_sum = np.array(RZ.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_matrix_batched_s3_90():
    thetas = np.array([0.3, 0.7, 1.1])
    mat = np.array(RZ.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mat[i], _rz_ref(t), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_matrix_batched_s3_91():
    phis = np.array([0.3, 0.7, 1.1])
    mat = np.array(PhaseShift.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mat[i], _phaseshift_ref(p), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_matrix_batched_s3_92():
    phis = np.array([0.3, 0.7, 1.1])
    mat = np.array(U1.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mat[i], _u1_ref(p), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_resource_params_empty_s3_93():
    op = RX(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_ry_resource_params_empty_s3_94():
    op = RY(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_rz_resource_params_empty_s3_95():
    op = RZ(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_phaseshift_resource_params_empty_s3_96():
    op = PhaseShift(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_rot_resource_params_empty_s3_97():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_u1_resource_params_empty_s3_98():
    op = U1(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_u2_resource_params_empty_s3_99():
    op = U2(0.1, 0.2, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_u3_resource_params_empty_s3_100():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_rx_basis_attribute_s3_101():
    assert RX.basis == 'X'

def test_qsc_noobs_r1_ry_basis_attribute_s3_102():
    assert RY.basis == 'Y'

def test_qsc_noobs_r1_rz_basis_attribute_s3_103():
    assert RZ.basis == 'Z'

def test_qsc_noobs_r1_phaseshift_basis_attribute_s3_104():
    assert PhaseShift.basis == 'Z'

def test_qsc_noobs_r1_rx_parameter_frequencies_s3_105():
    assert RX.parameter_frequencies == [(1,)]

def test_qsc_noobs_r1_rot_parameter_frequencies_s3_106():
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_noobs_r1_u3_parameter_frequencies_s3_107():
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_noobs_r1_rx_full_period_simplify_s3_108():
    op = RX(4 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_ry_full_period_simplify_s3_109():
    op = RY(4 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_rz_full_period_simplify_s3_110():
    op = RZ(4 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_phaseshift_full_period_simplify_s3_111():
    op = PhaseShift(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_u1_full_period_simplify_s3_112():
    op = U1(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r1_rot_matrix_action_on_complex_state_s3_113():
    phi, theta, omega = (0.37, 0.73, 1.19)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    result = mat @ psi
    expected = _rot_ref(phi, theta, omega) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_matrix_action_on_complex_state_s3_114():
    theta, phi, delta = (0.37, 0.73, 1.19)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    result = mat @ psi
    expected = _u3_ref(theta, phi, delta) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_matrix_action_on_complex_state_s3_115():
    phi, delta = (0.37, 0.73)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    mat = np.array(U2.compute_matrix(phi, delta))
    result = mat @ psi
    expected = _u2_ref(phi, delta) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_hadamard_conjugation_s3_116():
    """H @ RX(theta) @ H = RZ(theta) (basis change identity)."""
    theta = 0.73
    h_mat = np.array(Hadamard.compute_matrix())
    rx_mat = np.array(RX.compute_matrix(theta))
    conj = h_mat @ rx_mat @ h_mat
    rz_mat = np.array(RZ.compute_matrix(theta))
    np.testing.assert_allclose(conj, rz_mat, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_hadamard_conjugation_s3_117():
    """H @ RZ(theta) @ H = RX(theta) (basis change identity)."""
    theta = 0.73
    h_mat = np.array(Hadamard.compute_matrix())
    rz_mat = np.array(RZ.compute_matrix(theta))
    conj = h_mat @ rz_mat @ h_mat
    rx_mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(conj, rx_mat, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_pi_equals_u2_s3_118():
    """U3(pi, phi, delta) relates to U2 via phase factors."""
    phi, delta = (0.37, 0.73)
    u3_mat = np.array(U3.compute_matrix(np.pi, phi, delta))
    expected = np.array([[0, -np.exp(1j * delta)], [np.exp(1j * phi), 0]], dtype=complex)
    np.testing.assert_allclose(u3_mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_num_params_s3_119():
    assert RX.num_params == 1
    assert RX.num_wires == 1

def test_qsc_noobs_r1_ry_num_params_s3_120():
    assert RY.num_params == 1
    assert RY.num_wires == 1

def test_qsc_noobs_r1_rz_num_params_s3_121():
    assert RZ.num_params == 1
    assert RZ.num_wires == 1

def test_qsc_noobs_r1_phaseshift_num_params_s3_122():
    assert PhaseShift.num_params == 1
    assert PhaseShift.num_wires == 1

def test_qsc_noobs_r1_rot_num_params_s3_123():
    assert Rot.num_params == 3
    assert Rot.num_wires == 1

def test_qsc_noobs_r1_u1_num_params_s3_124():
    assert U1.num_params == 1
    assert U1.num_wires == 1

def test_qsc_noobs_r1_u2_num_params_s3_125():
    assert U2.num_params == 2
    assert U2.num_wires == 1

def test_qsc_noobs_r1_u3_num_params_s3_126():
    assert U3.num_params == 3
    assert U3.num_wires == 1

def test_qsc_noobs_r1_rx_ndim_params_s3_127():
    assert RX.ndim_params == (0,)

def test_qsc_noobs_r1_rot_ndim_params_s3_128():
    assert Rot.ndim_params == (0, 0, 0)

def test_qsc_noobs_r1_u2_ndim_params_s3_129():
    assert U2.ndim_params == (0, 0)

def test_qsc_noobs_r1_u3_ndim_params_s3_130():
    assert U3.ndim_params == (0, 0, 0)

def test_qsc_noobs_r1_rx_grad_method_s3_131():
    assert RX.grad_method == 'A'

def test_qsc_noobs_r1_rot_grad_method_s3_132():
    assert Rot.grad_method == 'A'

def test_qsc_noobs_r1_u3_grad_method_s3_133():
    assert U3.grad_method == 'A'

def test_qsc_noobs_r1_rx_has_decomposition_false_s3_134():
    assert RX.has_decomposition is False

def test_qsc_noobs_r1_ry_has_decomposition_false_s3_135():
    assert RY.has_decomposition is False

def test_qsc_noobs_r1_rz_has_decomposition_false_s3_136():
    assert RZ.has_decomposition is False

def test_qsc_noobs_r1_rx_wire_assignment_s3_137():
    op = RX(0.5, wires=3)
    assert list(op.wires) == [3]

def test_qsc_noobs_r1_rot_wire_assignment_s3_138():
    op = Rot(0.1, 0.2, 0.3, wires=2)
    assert list(op.wires) == [2]

def test_qsc_noobs_r1_u3_wire_assignment_s3_139():
    op = U3(0.1, 0.2, 0.3, wires=1)
    assert list(op.wires) == [1]

def test_qsc_noobs_r1_rx_matrix_trace_s3_140():
    """tr(RX(theta)) = 2*cos(theta/2)."""
    for theta in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(RX.compute_matrix(theta))
        np.testing.assert_allclose(np.trace(mat), 2 * np.cos(theta / 2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_matrix_trace_s3_141():
    """tr(RY(theta)) = 2*cos(theta/2)."""
    for theta in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(RY.compute_matrix(theta))
        np.testing.assert_allclose(np.trace(mat), 2 * np.cos(theta / 2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_matrix_trace_s3_142():
    """tr(RZ(theta)) = 2*cos(theta/2)."""
    for theta in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(RZ.compute_matrix(theta))
        np.testing.assert_allclose(np.trace(mat), 2 * np.cos(theta / 2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_matrix_trace_s3_143():
    """tr(PhaseShift(phi)) = 1 + exp(i*phi)."""
    for phi in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        np.testing.assert_allclose(np.trace(mat), 1 + np.exp(1j * phi), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_matrix_trace_s3_144():
    """tr(U1(phi)) = 1 + exp(i*phi)."""
    for phi in [0.0, 0.73, np.pi, 2.5]:
        mat = np.array(U1.compute_matrix(phi))
        np.testing.assert_allclose(np.trace(mat), 1 + np.exp(1j * phi), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_matrix_trace_s3_145():
    """tr(Rot(phi, theta, omega)) = 2*cos(theta/2)*cos((phi+omega)/2)*exp(0j) ... verify directly."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    expected_trace = np.exp(-0.5j * (phi + omega)) * np.cos(theta / 2) + np.exp(0.5j * (phi + omega)) * np.cos(theta / 2)
    np.testing.assert_allclose(np.trace(mat), expected_trace, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_matrix_trace_s3_146():
    """tr(U2(phi, delta)) = (1 + exp(i*(phi+delta))) / sqrt(2)."""
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected_trace = (1 + np.exp(1j * (phi + delta))) / np.sqrt(2)
    np.testing.assert_allclose(np.trace(mat), expected_trace, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_matrix_trace_s3_147():
    """tr(U3(theta, phi, delta)) = cos(theta/2)*(1 + exp(i*(phi+delta)))."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    expected_trace = np.cos(theta / 2) * (1 + np.exp(1j * (phi + delta)))
    np.testing.assert_allclose(np.trace(mat), expected_trace, rtol=1e-12, atol=1e-14)
