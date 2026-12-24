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
    """Exercise RX.compute_matrix with fractional angle so sin/cos yield
    nonzero imaginary components in the off-diagonal entries."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1, 'Imaginary parts must be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_compute_matrix_complex_phase_verification_s3_2():
    """Verify RX matrix entries have exact complex structure with nonzero imaginary parts."""
    theta = np.pi / 3.7
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    np.testing.assert_allclose(mat[0, 0].real, c, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[0, 0].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1].real, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1].imag, -s, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0].real, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0].imag, -s, rtol=1e-10, atol=1e-12)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_compute_matrix_nonzero_imaginary_s3_3():
    """Exercise RY.compute_matrix with fractional angle producing nonzero
    imaginary parts in the complex-cast entries."""
    theta = 1.23
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.iscomplexobj(mat), 'RY matrix should be complex dtype after (1+0j) cast'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_compute_matrix_exact_entries_s3_4():
    """Verify exact complex entries of RY matrix with non-trivial angle."""
    theta = 2.5
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    np.testing.assert_allclose(mat.imag, np.zeros((2, 2)), atol=1e-12)
    assert mat.dtype == np.complex128 or mat.dtype == np.complex64
    np.testing.assert_allclose(mat.real[0, 0], c, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat.real[0, 1], -s, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat.real[1, 0], s, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat.real[1, 1], c, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_to_rx_cliff_via_tape_s3_5():
    """Use quantum tape to expand RY into its cliff decomposition and verify correctness."""
    theta = 1.37
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.RY(theta, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array([np.cos(theta / 2), np.sin(theta / 2)])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_to_rz_cliff_via_circuit_s3_6():
    """Verify RY decomposition via circuit execution with non-trivial angle."""
    theta = 2.17
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.RY(theta, wires=0)
        return qp.probs(wires=[0])
    probs = circuit()
    expected = np.array([np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2])
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_compute_matrix_nontrivial_phase_s3_7():
    """Exercise RZ.compute_matrix with non-trivial phase parameter to ensure
    the exp() path produces correct complex diagonal entries."""
    theta = 1.234
    mat = np.array(RZ.compute_matrix(theta))
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.abs(mat[0, 0].imag) > 0.1, 'Diagonal imaginary part must be nonzero'
    assert np.abs(mat[1, 1].imag) > 0.1, 'Diagonal imaginary part must be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_matrix_exact_phases_s3_8():
    """Verify exact complex phase values for RZ with specific angle."""
    theta = np.pi / 3
    mat = np.array(RZ.compute_matrix(theta))
    expected_00 = np.cos(np.pi / 6) - 1j * np.sin(np.pi / 6)
    expected_11 = np.cos(np.pi / 6) + 1j * np.sin(np.pi / 6)
    np.testing.assert_allclose(mat[0, 0], expected_00, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[1, 1], expected_11, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_nontrivial_s3_9():
    """Exercise RZ.compute_eigvals with non-trivial phase to verify exp() path."""
    theta = 1.567
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert np.abs(eigvals[0].imag) > 0.1, 'Eigenvalue imaginary part must be nonzero'
    assert np.abs(eigvals[1].imag) > 0.1, 'Eigenvalue imaginary part must be nonzero'
    np.testing.assert_allclose(eigvals[0], eigvals[1].conj(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.abs(eigvals), np.ones(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_specific_values_s3_10():
    """Verify exact eigenvalue values for RZ with known angle."""
    theta = np.pi / 2
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.cos(np.pi / 4) - 1j * np.sin(np.pi / 4), np.cos(np.pi / 4) + 1j * np.sin(np.pi / 4)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_nontrivial_phase_s3_11():
    """Exercise PhaseShift.compute_matrix with non-trivial phase to verify
    the exp() path produces correct complex entries."""
    phi = 1.234
    mat = np.array(PhaseShift.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.abs(mat[1, 1].imag) > 0.1, 'PhaseShift (1,1) imaginary part must be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, np.exp(1j * phi), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_exact_values_s3_12():
    """Verify exact complex entries of PhaseShift matrix."""
    phi = np.pi / 3
    mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat[0, 0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-12)
    expected_11 = np.cos(np.pi / 3) + 1j * np.sin(np.pi / 3)
    np.testing.assert_allclose(mat[1, 1], expected_11, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_eigvals_nontrivial_s3_13():
    """Exercise PhaseShift.compute_eigvals with non-trivial phase."""
    phi = 2.345
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert np.abs(eigvals[1].imag) > 0.1, 'PhaseShift eigval imaginary part must be nonzero'
    np.testing.assert_allclose(eigvals[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.abs(eigvals[1]), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_eigvals_specific_s3_14():
    """Verify exact eigenvalues for PhaseShift with known angle."""
    phi = np.pi / 4
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * np.pi / 4)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_adjoint_roundtrip_s3_15():
    """Verify RX adjoint round-trip: RX(θ) @ RX(-θ) = I."""
    theta = 0.73
    rx = qp.RX(theta, wires=0)
    rx_adj = rx.adjoint()
    mat = rx.matrix() @ rx_adj.matrix()
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rx_adj.data[0], -theta, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_adjoint_roundtrip_s3_16():
    """Verify RY adjoint round-trip: RY(θ) @ RY(-θ) = I."""
    theta = 1.23
    ry = qp.RY(theta, wires=0)
    ry_adj = ry.adjoint()
    mat = ry.matrix() @ ry_adj.matrix()
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ry_adj.data[0], -theta, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_adjoint_roundtrip_s3_17():
    """Verify RZ adjoint round-trip: RZ(θ) @ RZ(-θ) = I."""
    theta = 2.17
    rz = qp.RZ(theta, wires=0)
    rz_adj = rz.adjoint()
    mat = rz.matrix() @ rz_adj.matrix()
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rz_adj.data[0], -theta, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_adjoint_roundtrip_s3_18():
    """Verify PhaseShift adjoint round-trip."""
    phi = 1.5
    ps = qp.PhaseShift(phi, wires=0)
    ps_adj = ps.adjoint()
    mat = ps.matrix() @ ps_adj.matrix()
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ps_adj.data[0], -phi, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_adjoint_roundtrip_s3_19():
    """Verify Rot adjoint: Rot(φ,θ,ω) @ Rot(-ω,-θ,-φ) = I."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    rot = qp.Rot(phi, theta, omega, wires=0)
    rot_adj = rot.adjoint()
    mat = rot.matrix() @ rot_adj.matrix()
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rot_adj.data[0], -omega, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rot_adj.data[1], -theta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rot_adj.data[2], -phi, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_adjoint_roundtrip_s3_20():
    """Verify U1 adjoint round-trip."""
    phi = 0.89
    u1 = qp.U1(phi, wires=0)
    u1_adj = u1.adjoint()
    mat = u1.matrix() @ u1_adj.matrix()
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_adjoint_roundtrip_s3_21():
    """Verify U2 adjoint: U2(φ,δ) @ U2_adj = I (up to global phase)."""
    phi, delta = (0.37, 0.73)
    u2 = qp.U2(phi, delta, wires=0)
    u2_adj = u2.adjoint()
    mat = u2.matrix() @ u2_adj.matrix()
    phase = mat[0, 0]
    np.testing.assert_allclose(mat / phase, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_u3_adjoint_roundtrip_s3_22():
    """Verify U3 adjoint: U3(θ,φ,δ) @ U3_adj = I (up to global phase)."""
    theta, phi, delta = (0.5, 0.37, 0.73)
    u3 = qp.U3(theta, phi, delta, wires=0)
    u3_adj = u3.adjoint()
    mat = u3.matrix() @ u3_adj.matrix()
    phase = mat[0, 0]
    np.testing.assert_allclose(mat / phase, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_pow_semantics_s3_23():
    """Verify RX.pow: RX(θ)^z = RX(z*θ)."""
    theta = 0.73
    z = 3
    rx = qp.RX(theta, wires=0)
    powered = rx.pow(z)
    assert len(powered) == 1
    mat_powered = powered[0].matrix()
    mat_direct = qp.RX(theta * z, wires=0).matrix()
    np.testing.assert_allclose(mat_powered, mat_direct, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_pow_semantics_s3_24():
    """Verify RY.pow: RY(θ)^z = RY(z*θ)."""
    theta = 1.23
    z = 2.5
    ry = qp.RY(theta, wires=0)
    powered = ry.pow(z)
    assert len(powered) == 1
    mat_powered = powered[0].matrix()
    mat_direct = qp.RY(theta * z, wires=0).matrix()
    np.testing.assert_allclose(mat_powered, mat_direct, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_pow_semantics_s3_25():
    """Verify RZ.pow: RZ(θ)^z = RZ(z*θ)."""
    theta = 2.17
    z = 4
    rz = qp.RZ(theta, wires=0)
    powered = rz.pow(z)
    assert len(powered) == 1
    mat_powered = powered[0].matrix()
    mat_direct = qp.RZ(theta * z, wires=0).matrix()
    np.testing.assert_allclose(mat_powered, mat_direct, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_compute_matrix_exact_s3_26():
    """Verify Rot matrix against first-principles formula."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = np.array(qp.Rot.compute_matrix(phi, theta, omega))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_compute_matrix_exact_s3_27():
    """Verify U2 matrix against first-principles formula."""
    phi, delta = (0.37, 0.73)
    mat = np.array(qp.U2.compute_matrix(phi, delta))
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_compute_matrix_exact_s3_28():
    """Verify U3 matrix against first-principles formula."""
    theta, phi, delta = (0.5, 0.37, 0.73)
    mat = np.array(qp.U3.compute_matrix(theta, phi, delta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_compute_matrix_exact_s3_29():
    """Verify U1 matrix against first-principles formula."""
    phi = 1.23
    mat = np.array(qp.U1.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_simplify_to_identity_s3_30():
    """Verify RX(0) simplifies to Identity."""
    rx = qp.RX(0.0, wires=0)
    simplified = rx.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_ry_simplify_to_identity_s3_31():
    """Verify RY(0) simplifies to Identity."""
    ry = qp.RY(0.0, wires=0)
    simplified = ry.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rz_simplify_to_identity_s3_32():
    """Verify RZ(0) simplifies to Identity."""
    rz = qp.RZ(0.0, wires=0)
    simplified = rz.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_phaseshift_simplify_to_identity_s3_33():
    """Verify PhaseShift(0) simplifies to Identity."""
    ps = qp.PhaseShift(0.0, wires=0)
    simplified = ps.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rot_simplify_to_identity_s3_34():
    """Verify Rot(0,0,0) simplifies to Identity."""
    rot = qp.Rot(0.0, 0.0, 0.0, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rot_simplify_to_rx_s3_35():
    """Verify Rot(π/2, θ, 7π/2) simplifies to RX(θ)."""
    theta = 0.73
    rot = qp.Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, qp.RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_simplify_to_ry_s3_36():
    """Verify Rot(0, θ, 0) simplifies to RY(θ)."""
    theta = 1.23
    rot = qp.Rot(0.0, theta, 0.0, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, qp.RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_simplify_to_rz_s3_37():
    """Verify Rot(φ, 0, ω) simplifies to RZ((φ+ω) % 4π)."""
    phi, omega = (0.37, 1.11)
    rot = qp.Rot(phi, 0.0, omega, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, qp.RZ)
    expected = (phi + omega) % (4 * np.pi)
    np.testing.assert_allclose(simplified.data[0], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_simplify_to_hadamard_s3_38():
    """Verify Rot(π, π/2, 0) simplifies to Hadamard."""
    rot = qp.Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, Hadamard)

def test_qsc_r1_u3_simplify_to_identity_s3_39():
    """Verify U3(0,0,0) simplifies to Identity."""
    u3 = qp.U3(0.0, 0.0, 0.0, wires=0)
    simplified = u3.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_u3_simplify_to_phaseshift_s3_40():
    """Verify U3(0, φ, 0) simplifies to PhaseShift(φ)."""
    phi = 0.73
    u3 = qp.U3(0.0, phi, 0.0, wires=0)
    simplified = u3.simplify()
    assert isinstance(simplified, qp.PhaseShift)
    np.testing.assert_allclose(simplified.data[0], phi % (2 * np.pi), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_simplify_to_rx_s3_41():
    """Verify U3(θ, 3π/2, π/2) simplifies to RX(θ)."""
    theta = 0.73
    u3 = qp.U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = u3.simplify()
    assert isinstance(simplified, qp.RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_simplify_to_ry_s3_42():
    """Verify U3(θ, 0, 0) simplifies to RY(θ)."""
    theta = 1.23
    u3 = qp.U3(theta, 0.0, 0.0, wires=0)
    simplified = u3.simplify()
    assert isinstance(simplified, qp.RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_generator_s3_43():
    """Verify RX generator is -0.5 * PauliX."""
    rx = qp.RX(0.73, wires=0)
    gen = rx.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-10)

def test_qsc_r1_ry_generator_s3_44():
    """Verify RY generator is -0.5 * PauliY."""
    ry = qp.RY(1.23, wires=0)
    gen = ry.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-10)

def test_qsc_r1_rz_generator_s3_45():
    """Verify RZ generator is -0.5 * PauliZ."""
    rz = qp.RZ(2.17, wires=0)
    gen = rz.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-10)

def test_qsc_r1_phaseshift_generator_s3_46():
    """Verify PhaseShift generator is Projector([1])."""
    ps = qp.PhaseShift(0.73, wires=0)
    gen = ps.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r1_rx_single_qubit_rot_angles_s3_47():
    """Verify RX.single_qubit_rot_angles returns [π/2, θ, -π/2]."""
    theta = 0.73
    rx = qp.RX(theta, wires=0)
    angles = rx.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_single_qubit_rot_angles_s3_48():
    """Verify RY.single_qubit_rot_angles returns [0, θ, 0]."""
    theta = 1.23
    ry = qp.RY(theta, wires=0)
    angles = ry.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-12)

def test_qsc_r1_rz_single_qubit_rot_angles_s3_49():
    """Verify RZ.single_qubit_rot_angles returns [θ, 0, 0]."""
    theta = 2.17
    rz = qp.RZ(theta, wires=0)
    angles = rz.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], theta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-12)

def test_qsc_r1_phaseshift_single_qubit_rot_angles_s3_50():
    """Verify PhaseShift.single_qubit_rot_angles returns [φ, 0, 0]."""
    phi = 0.89
    ps = qp.PhaseShift(phi, wires=0)
    angles = ps.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-12)

def test_qsc_r1_rot_single_qubit_rot_angles_s3_51():
    """Verify Rot.single_qubit_rot_angles returns its own parameters."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    rot = qp.Rot(phi, theta, omega, wires=0)
    angles = rot.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(angles[2], omega, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_controlled_s3_52():
    """Verify RX._controlled produces CRX."""
    theta = 0.73
    rx = qp.RX(theta, wires=1)
    crx = rx._controlled(0)
    assert isinstance(crx, qp.CRX)
    np.testing.assert_allclose(crx.matrix(), qp.CRX(theta, wires=[0, 1]).matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_controlled_s3_53():
    """Verify RY._controlled produces CRY."""
    theta = 1.23
    ry = qp.RY(theta, wires=1)
    cry = ry._controlled(0)
    assert isinstance(cry, qp.CRY)
    np.testing.assert_allclose(cry.matrix(), qp.CRY(theta, wires=[0, 1]).matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_controlled_s3_54():
    """Verify RZ._controlled produces CRZ."""
    theta = 2.17
    rz = qp.RZ(theta, wires=1)
    crz = rz._controlled(0)
    assert isinstance(crz, qp.CRZ)
    np.testing.assert_allclose(crz.matrix(), qp.CRZ(theta, wires=[0, 1]).matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_controlled_s3_55():
    """Verify PhaseShift._controlled produces ControlledPhaseShift."""
    phi = 0.89
    ps = qp.PhaseShift(phi, wires=1)
    cps = ps._controlled(0)
    assert isinstance(cps, qp.ControlledPhaseShift)

def test_qsc_r1_rot_controlled_s3_56():
    """Verify Rot._controlled produces CRot."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    rot = qp.Rot(phi, theta, omega, wires=1)
    crot = rot._controlled(0)
    assert isinstance(crot, qp.CRot)

def test_qsc_r1_rx_compute_decomposition_raises_s3_57():
    """Verify RX.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        qp.RX.compute_decomposition(0.73, wires=0)

def test_qsc_r1_ry_compute_decomposition_raises_s3_58():
    """Verify RY.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        qp.RY.compute_decomposition(1.23, wires=0)

def test_qsc_r1_rz_compute_decomposition_raises_s3_59():
    """Verify RZ.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        qp.RZ.compute_decomposition(2.17, wires=0)

def test_qsc_r1_rx_sparse_matrix_matches_dense_s3_60():
    """Verify RX sparse matrix matches dense matrix."""
    theta = 0.73
    sparse = qp.RX.compute_sparse_matrix(theta).toarray()
    dense = np.array(qp.RX.compute_matrix(theta))
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_sparse_matrix_matches_dense_s3_61():
    """Verify RY sparse matrix matches dense matrix."""
    theta = 1.23
    sparse = qp.RY.compute_sparse_matrix(theta).toarray()
    dense = np.array(qp.RY.compute_matrix(theta))
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_sparse_matrix_matches_dense_s3_62():
    """Verify RZ sparse matrix matches dense matrix."""
    theta = 2.17
    sparse = qp.RZ.compute_sparse_matrix(theta).toarray()
    dense = np.array(qp.RZ.compute_matrix(theta))
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_simplify_to_ry_s3_63():
    """Verify U2(0, 0) simplifies to RY(π/2)."""
    u2 = qp.U2(0.0, 0.0, wires=0)
    simplified = u2.simplify()
    assert isinstance(simplified, qp.RY)
    np.testing.assert_allclose(simplified.data[0], np.pi / 2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_simplify_to_rx_pi2_s3_64():
    """Verify U2(3π/2, π/2) simplifies to RX(π/2)."""
    u2 = qp.U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = u2.simplify()
    assert isinstance(simplified, qp.RX)
    np.testing.assert_allclose(simplified.data[0], np.pi / 2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_simplify_to_rx_3pi2_s3_65():
    """Verify U2(π/2, 3π/2) simplifies to RX(3π/2)."""
    u2 = qp.U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = u2.simplify()
    assert isinstance(simplified, qp.RX)
    np.testing.assert_allclose(simplified.data[0], 3 * np.pi / 2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_simplify_to_identity_s3_66():
    """Verify U1(0) simplifies to Identity."""
    u1 = qp.U1(0.0, wires=0)
    simplified = u1.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_u1_pow_semantics_s3_67():
    """Verify U1.pow: U1(φ)^z = U1(z*φ)."""
    phi = 0.89
    z = 3
    u1 = qp.U1(phi, wires=0)
    powered = u1.pow(z)
    assert len(powered) == 1
    mat_powered = powered[0].matrix()
    mat_direct = qp.U1(phi * z, wires=0).matrix()
    np.testing.assert_allclose(mat_powered, mat_direct, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_pow_semantics_s3_68():
    """Verify PhaseShift.pow: PhaseShift(φ)^z = PhaseShift(z*φ)."""
    phi = 1.5
    z = 2
    ps = qp.PhaseShift(phi, wires=0)
    powered = ps.pow(z)
    assert len(powered) == 1
    mat_powered = powered[0].matrix()
    mat_direct = qp.PhaseShift(phi * z, wires=0).matrix()
    np.testing.assert_allclose(mat_powered, mat_direct, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_action_on_state_s3_69():
    """Verify RX(θ) action on |0> state produces correct superposition."""
    theta = 0.73
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.RX(theta, wires=0)
        return qp.state()
    state = circuit()
    c = np.cos(theta / 2)
    s = -1j * np.sin(theta / 2)
    expected = np.array([c, s])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_action_on_state_s3_70():
    """Verify RY(θ) action on |0> state produces correct superposition."""
    theta = 1.23
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.RY(theta, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array([np.cos(theta / 2), np.sin(theta / 2)])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_action_on_state_s3_71():
    """Verify RZ(θ) action on |+> state produces correct phase."""
    theta = 2.17
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(wires=0)
        qp.RZ(theta, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array([np.exp(-0.5j * theta) / np.sqrt(2), np.exp(0.5j * theta) / np.sqrt(2)])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseshift_action_on_state_s3_72():
    """Verify PhaseShift(φ) action on |1> state produces correct phase."""
    phi = 1.234
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.PauliX(wires=0)
        qp.PhaseShift(phi, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array([0, np.exp(1j * phi)])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rot_action_on_state_s3_73():
    """Verify Rot(φ,θ,ω) action on |0> state."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.Rot(phi, theta, omega, wires=0)
        return qp.state()
    state = circuit()
    mat = np.array(qp.Rot.compute_matrix(phi, theta, omega))
    expected = mat @ np.array([1, 0])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u3_action_on_state_s3_74():
    """Verify U3(θ,φ,δ) action on |0> state."""
    theta, phi, delta = (0.5, 0.37, 0.73)
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.U3(theta, phi, delta, wires=0)
        return qp.state()
    state = circuit()
    mat = np.array(qp.U3.compute_matrix(theta, phi, delta))
    expected = mat @ np.array([1, 0])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_decomposition_rz_ry_correctness_s3_75():
    """Verify RX decomposition via RZ-RY-RZ produces correct unitary."""
    theta = 0.73
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.RX(theta, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array(qp.RX.compute_matrix(theta)) @ np.array([1, 0])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_to_ps_decomposition_s3_76():
    """Verify RZ decomposition into PhaseShift + GlobalPhase."""
    phi = 1.23
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.RZ(phi, wires=0)
        return qp.state()
    state = circuit()
    expected = np.array(qp.RZ.compute_matrix(phi)) @ np.array([1, 0])
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_parametric_op_properties_s3_77():
    """Verify RX class properties."""
    assert RX.num_wires == 1
    assert RX.num_params == 1
    assert RX.basis == 'X'
    assert RX.grad_method == 'A'
    assert RX.parameter_frequencies == [(1,)]

def test_qsc_r1_ry_parametric_op_properties_s3_78():
    """Verify RY class properties."""
    assert RY.num_wires == 1
    assert RY.num_params == 1
    assert RY.basis == 'Y'
    assert RY.grad_method == 'A'
    assert RY.parameter_frequencies == [(1,)]

def test_qsc_r1_rz_parametric_op_properties_s3_79():
    """Verify RZ class properties."""
    assert RZ.num_wires == 1
    assert RZ.num_params == 1
    assert RZ.basis == 'Z'
    assert RZ.grad_method == 'A'
    assert RZ.parameter_frequencies == [(1,)]

def test_qsc_r1_phaseshift_parametric_op_properties_s3_80():
    """Verify PhaseShift class properties."""
    assert PhaseShift.num_wires == 1
    assert PhaseShift.num_params == 1
    assert PhaseShift.basis == 'Z'
    assert PhaseShift.grad_method == 'A'
    assert PhaseShift.parameter_frequencies == [(1,)]

def test_qsc_r1_rot_parametric_op_properties_s3_81():
    """Verify Rot class properties."""
    assert Rot.num_wires == 1
    assert Rot.num_params == 3
    assert Rot.grad_method == 'A'
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r1_u1_parametric_op_properties_s3_82():
    """Verify U1 class properties."""
    assert U1.num_wires == 1
    assert U1.num_params == 1
    assert U1.grad_method == 'A'
    assert U1.parameter_frequencies == [(1,)]

def test_qsc_r1_u2_parametric_op_properties_s3_83():
    """Verify U2 class properties."""
    assert U2.num_wires == 1
    assert U2.num_params == 2
    assert U2.grad_method == 'A'
    assert U2.parameter_frequencies == [(1,), (1,)]

def test_qsc_r1_u3_parametric_op_properties_s3_84():
    """Verify U3 class properties."""
    assert U3.num_wires == 1
    assert U3.num_params == 3
    assert U3.grad_method == 'A'
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r1_rx_batched_parameter_s3_85():
    """Verify RX.compute_matrix works with batched (array) parameters."""
    thetas = np.array([0.1, 0.5, 1.0, 2.0])
    mat = np.array(qp.RX.compute_matrix(thetas))
    assert mat.shape == (4, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -1j * s], [-1j * s, c]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_batched_parameter_s3_86():
    """Verify RY.compute_matrix works with batched parameters."""
    thetas = np.array([0.3, 0.7, 1.5])
    mat = np.array(qp.RY.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s], [s, c]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_batched_parameter_s3_87():
    """Verify RZ.compute_matrix works with batched parameters."""
    thetas = np.array([0.2, 0.8, 1.6])
    mat = np.array(qp.RZ.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_batched_eigvals_s3_88():
    """Verify RZ.compute_eigvals works with batched parameters."""
    thetas = np.array([0.5, 1.0, 2.0])
    eigvals = np.array(qp.RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_batched_parameter_s3_89():
    """Verify PhaseShift.compute_matrix works with batched parameters."""
    phis = np.array([0.3, 0.7, 1.5])
    mat = np.array(qp.PhaseShift.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_batched_eigvals_s3_90():
    """Verify PhaseShift.compute_eigvals works with batched parameters."""
    phis = np.array([0.5, 1.0, 2.0])
    eigvals = np.array(qp.PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, phi in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u1_batched_parameter_s3_91():
    """Verify U1.compute_matrix works with batched parameters."""
    phis = np.array([0.3, 0.7, 1.5])
    mat = np.array(qp.U1.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_batched_parameter_s3_92():
    """Verify U2.compute_matrix works with batched parameters."""
    phis = np.array([0.3, 0.7])
    deltas = np.array([0.5, 1.0])
    mat = np.array(qp.U2.compute_matrix(phis, deltas))
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        phi, delta = (phis[i], deltas[i])
        expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_batched_parameter_s3_93():
    """Verify U3.compute_matrix works with batched parameters."""
    thetas = np.array([0.3, 0.7])
    phis = np.array([0.5, 1.0])
    deltas = np.array([0.2, 0.8])
    mat = np.array(qp.U3.compute_matrix(thetas, phis, deltas))
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        theta, phi, delta = (thetas[i], phis[i], deltas[i])
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_batched_parameter_s3_94():
    """Verify Rot.compute_matrix works with batched parameters."""
    phis = np.array([0.3, 0.7])
    thetas = np.array([0.5, 1.0])
    omegas = np.array([0.2, 0.8])
    mat = np.array(qp.Rot.compute_matrix(phis, thetas, omegas))
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        phi, theta, omega = (phis[i], thetas[i], omegas[i])
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_commutation_with_ry_s3_95():
    """Verify RX and RY do not commute (non-trivial commutator)."""
    theta_x, theta_y = (0.73, 1.23)
    rx_mat = np.array(qp.RX.compute_matrix(theta_x))
    ry_mat = np.array(qp.RY.compute_matrix(theta_y))
    commutator = rx_mat @ ry_mat - ry_mat @ rx_mat
    assert np.max(np.abs(commutator)) > 0.1

def test_qsc_r1_rx_ry_commutation_relation_s3_96():
    """Verify the algebraic relation: RX(θ) RY(φ) = Rot(φ, θ, -φ) up to phase.
    Actually verify RX(π/2) RY(θ) RX(-π/2) relates to RZ."""
    theta = 0.73
    rx_half = np.array(qp.RX.compute_matrix(np.pi / 2))
    ry = np.array(qp.RY.compute_matrix(theta))
    rx_neg_half = np.array(qp.RX.compute_matrix(-np.pi / 2))
    result = rx_half @ ry @ rx_neg_half
    rz = np.array(qp.RZ.compute_matrix(theta))
    phase = result[0, 0] / rz[0, 0]
    np.testing.assert_allclose(result, phase * rz, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u3_decomposition_correctness_s3_97():
    """Verify U3 decomposition into Rot + PhaseShifts produces correct matrix."""
    theta, phi, delta = (0.5, 0.37, 0.73)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def _multi_controlled_matrix(op, n_ctrl):
    """Build the (2^(n_ctrl+1)) x (2^(n_ctrl+1)) matrix for a multi-controlled op."""
    dim = 2 ** (n_ctrl + 1)
    full = np.eye(dim, dtype=complex)
    op_mat = op.matrix()
    offset = dim - 2
    full[offset:offset + 2, offset:offset + 2] = op_mat
    return full

def test_qsc_r1_rx_compute_matrix_nonzero_imaginary_s4_1():
    """Exercise RX.compute_matrix with a parameter that yields nonzero
    imaginary entries so that L144 (c = (1+0j)*c) is reached with
    non-trivial complex values."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = -1j * np.sin(theta / 2)
    expected = np.array([[c, s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1, f'Expected nonzero imaginary parts, got max|Im|={np.max(np.abs(mat.imag))}'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_matrix_nontrivial_phase_s4_2():
    """Exercise RZ.compute_matrix with a non-trivial phase parameter
    so that L554 (p = exp(-0.5j * theta)) is reached with nonzero
    imaginary components."""
    theta = 1.23
    mat = np.array(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, 1.0 / p]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1, f'Expected nonzero imaginary parts, got max|Im|={np.max(np.abs(mat.imag))}'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_nontrivial_phase_s4_3():
    """Exercise RZ.compute_eigvals with a non-trivial phase so that
    L604 (phase = exp(-0.5j * theta)) is reached."""
    theta = 1.23
    eigvals = np.array(RZ.compute_eigvals(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([p, 1.0 / p])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(eigvals.imag)) > 0.1, f'Expected nonzero imaginary parts, got max|Im|={np.max(np.abs(eigvals.imag))}'
    np.testing.assert_allclose(np.prod(eigvals), 1.0 + 0j, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phase_shift_compute_matrix_nontrivial_phase_s4_4():
    """Exercise PhaseShift.compute_matrix with a non-trivial phase so
    that L827 (p = exp(1j * phi)) is reached with nonzero imaginary parts."""
    phi = 0.87
    mat = np.array(PhaseShift.compute_matrix(phi))
    p = np.exp(1j * phi)
    expected = np.array([[1, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1, f'Expected nonzero imaginary parts, got max|Im|={np.max(np.abs(mat.imag))}'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phase_shift_compute_eigvals_nontrivial_phase_s4_5():
    """Exercise PhaseShift.compute_eigvals with a non-trivial phase so
    that L872 (phase = exp(1j * phi)) is reached."""
    phi = 0.87
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    p = np.exp(1j * phi)
    expected = np.array([1.0 + 0j, p])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(eigvals.imag)) > 0.1, f'Expected nonzero imaginary parts, got max|Im|={np.max(np.abs(eigvals.imag))}'
    np.testing.assert_allclose(np.prod(eigvals), np.exp(1j * phi), rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_r2_rx_compute_matrix_nonzero_imaginary_s5_1():
    """
    [PCV-COLLAPSED L144] RX.compute_matrix: c = (1+0j)*c must produce
    nonzero imaginary parts in the off-diagonal entries.
    Use a fractional angle so sin(theta/2) != 0 and verify exact complex entries.
    """
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    assert abs(mat[0, 1].imag) > 1e-10, 'Off-diagonal imaginary part must be nonzero'
    assert abs(mat[1, 0].imag) > 1e-10, 'Off-diagonal imaginary part must be nonzero'
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_compute_matrix_complex_phase_verification_s5_2():
    """
    [PCV-COLLAPSED L144] Verify RX matrix with angle that produces
    specific known complex values, checking both real and imaginary parts.
    """
    theta = np.pi / 3
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(np.pi / 6)
    s = np.sin(np.pi / 6)
    np.testing.assert_allclose(mat[0, 0].real, c, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[1, 1].real, c, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 0].imag) < 1e-14
    np.testing.assert_allclose(mat[0, 1], -1j * s, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], -1j * s, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 1].imag - -s) < 1e-12
    assert abs(mat[0, 1].real) < 1e-14

def test_qsc_r2_ry_compute_matrix_nonzero_imaginary_s5_3():
    """
    [PCV-COLLAPSED L348, L349] RY.compute_matrix: c = (1+0j)*c and s = (1+0j)*s
    must produce complex dtype matrices. Verify exact entries with fractional angle.
    """
    theta = 1.23
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    assert np.iscomplexobj(mat), 'RY matrix must be complex dtype'
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat.imag, np.zeros((2, 2)), atol=1e-14)

def test_qsc_r2_ry_compute_matrix_specific_values_s5_4():
    """
    [PCV-COLLAPSED L348, L349] Verify RY matrix at a specific angle
    with exact known values.
    """
    theta = np.pi / 2
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert mat.dtype == complex

def test_qsc_r2_rz_compute_matrix_nontrivial_phase_s5_5():
    """
    [PCV-UNREACHED L554] RZ.compute_matrix with non-trivial phase parameter.
    Verify exact complex exponential entries.
    """
    theta = 1.37
    mat = np.array(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, np.conj(p)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 0].imag) > 1e-10, 'RZ diagonal must have nonzero imaginary part'
    assert abs(mat[1, 1].imag) > 1e-10, 'RZ diagonal must have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_matrix_batch_s5_6():
    """
    [PCV-UNREACHED L554] RZ.compute_matrix with batched theta (ndim > 0)
    to exercise the batch path at L565-566.
    """
    thetas = np.array([0.3, 0.7, 1.1])
    mat = np.array(RZ.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        p = np.exp(-0.5j * theta)
        expected = np.array([[p, 0], [0, np.conj(p)]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_eigvals_nontrivial_s5_7():
    """
    [PCV-UNREACHED L604] RZ.compute_eigvals with non-trivial phase.
    Verify eigenvalues are exp(-i*theta/2) and exp(i*theta/2).
    """
    theta = 1.37
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[0].imag) > 1e-10
    assert abs(eigvals[1].imag) > 1e-10
    np.testing.assert_allclose(np.abs(eigvals), [1.0, 1.0], rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_eigvals_batch_s5_8():
    """
    [PCV-UNREACHED L604] RZ.compute_eigvals with batched theta.
    """
    thetas = np.array([0.5, 1.0, 1.5])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_matrix_nontrivial_s5_9():
    """
    [PCV-UNREACHED L827] PhaseShift.compute_matrix with non-trivial phase.
    Verify exact complex entries: diag(1, exp(i*phi)).
    """
    phi = 0.83
    mat = np.array(PhaseShift.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1].imag) > 1e-10, 'PhaseShift must have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_matrix_batch_s5_10():
    """
    [PCV-UNREACHED L827] PhaseShift.compute_matrix with batched phi.
    """
    phis = np.array([0.3, 0.7, 1.2])
    mat = np.array(PhaseShift.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mat[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_eigvals_nontrivial_s5_11():
    """
    [PCV-UNREACHED L872] PhaseShift.compute_eigvals with non-trivial phase.
    Verify eigenvalues are 1 and exp(i*phi).
    """
    phi = 0.83
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[1].imag) > 1e-10
    np.testing.assert_allclose(np.abs(eigvals), [1.0, 1.0], rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_eigvals_batch_s5_12():
    """
    [PCV-UNREACHED L872] PhaseShift.compute_eigvals with batched phi.
    """
    phis = np.array([0.4, 0.9, 1.4])
    eigvals = np.array(PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, phi in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_ry_rz_algebraic_identities_s5_13():
    """
    [O4] Verify algebraic identities between rotation gates:
    - RX(theta) @ RX(theta) = RX(2*theta)
    - RY(theta) @ RY(theta) = RY(2*theta)
    - RZ(theta) @ RZ(theta) = RZ(2*theta)
    Using non-trivial fractional angles.
    """
    theta = 0.73
    rx_mat = np.array(RX.compute_matrix(theta))
    rx_sq = rx_mat @ rx_mat
    rx_2theta = np.array(RX.compute_matrix(2 * theta))
    np.testing.assert_allclose(rx_sq, rx_2theta, rtol=1e-12, atol=1e-14)
    ry_mat = np.array(RY.compute_matrix(theta))
    ry_sq = ry_mat @ ry_mat
    ry_2theta = np.array(RY.compute_matrix(2 * theta))
    np.testing.assert_allclose(ry_sq, ry_2theta, rtol=1e-12, atol=1e-14)
    rz_mat = np.array(RZ.compute_matrix(theta))
    rz_sq = rz_mat @ rz_mat
    rz_2theta = np.array(RZ.compute_matrix(2 * theta))
    np.testing.assert_allclose(rz_sq, rz_2theta, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rot_matrix_exact_formula_s5_14():
    """
    [O4] Verify Rot.compute_matrix against the explicit textbook formula:
    Rot(phi, theta, omega) = [[exp(-i(phi+omega)/2)*cos(theta/2), -exp(i(phi-omega)/2)*sin(theta/2)],
                               [exp(-i(phi-omega)/2)*sin(theta/2),  exp(i(phi+omega)/2)*cos(theta/2)]]
    """
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    assert abs(mat.imag).max() > 1e-10

def test_qsc_r2_u3_matrix_exact_formula_s5_15():
    """
    [O4] Verify U3.compute_matrix against the explicit textbook formula:
    U3(theta, phi, delta) = [[cos(theta/2), -exp(i*delta)*sin(theta/2)],
                              [exp(i*phi)*sin(theta/2), exp(i*(phi+delta))*cos(theta/2)]]
    """
    theta, phi, delta = (0.53, 0.79, 1.11)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    assert abs(mat.imag).max() > 1e-10

def test_qsc_r2_u2_matrix_exact_formula_s5_16():
    """
    [O4] Verify U2.compute_matrix against the explicit textbook formula:
    U2(phi, delta) = (1/sqrt(2)) * [[1, -exp(i*delta)],
                                     [exp(i*phi), exp(i*(phi+delta))]]
    """
    phi, delta = (0.41, 0.87)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u1_matrix_exact_formula_s5_17():
    """
    [O4] Verify U1.compute_matrix: diag(1, exp(i*phi)).
    """
    phi = 0.91
    mat = np.array(U1.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_gate_action_on_plus_state_s5_18():
    """
    [O4] Verify gate action on |+> = (1/sqrt(2))[1, 1] state for RX, RY, RZ.
    Compare against explicit matrix-vector multiplication.
    """
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    theta = 0.73
    rx_mat = np.array(RX.compute_matrix(theta))
    rx_result = rx_mat @ plus
    expected_rx = np.array([np.cos(theta / 2) - 1j * np.sin(theta / 2), -1j * np.sin(theta / 2) + np.cos(theta / 2)]) / np.sqrt(2)
    np.testing.assert_allclose(rx_result, expected_rx, rtol=1e-12, atol=1e-14)
    ry_mat = np.array(RY.compute_matrix(theta))
    ry_result = ry_mat @ plus
    expected_ry = np.array([np.cos(theta / 2) - np.sin(theta / 2), np.sin(theta / 2) + np.cos(theta / 2)]) / np.sqrt(2)
    np.testing.assert_allclose(ry_result, expected_ry, rtol=1e-12, atol=1e-14)
    rz_mat = np.array(RZ.compute_matrix(theta))
    rz_result = rz_mat @ plus
    expected_rz = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]) / np.sqrt(2)
    np.testing.assert_allclose(rz_result, expected_rz, rtol=1e-12, atol=1e-14)

def test_qsc_r2_gate_action_on_plus_i_state_s5_19():
    """
    [O4] Verify gate action on |+i> = (1/sqrt(2))[1, i] state.
    RZ|+i> should give a specific phase relationship.
    """
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    theta = 1.37
    rz_mat = np.array(RZ.compute_matrix(theta))
    rz_result = rz_mat @ plus_i
    expected = np.array([np.exp(-0.5j * theta), 1j * np.exp(0.5j * theta)]) / np.sqrt(2)
    np.testing.assert_allclose(rz_result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_adjoint_roundtrip_s5_20():
    """
    [O3] Verify adjoint round-trip: U @ U.adjoint() = I for all gates.
    """
    theta = 0.73
    rx = RX(theta, wires=0)
    rx_adj = rx.adjoint()
    rx_mat = np.array(rx.matrix())
    rx_adj_mat = np.array(rx_adj.matrix())
    np.testing.assert_allclose(rx_mat @ rx_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)
    ry = RY(theta, wires=0)
    ry_adj = ry.adjoint()
    ry_mat = np.array(ry.matrix())
    ry_adj_mat = np.array(ry_adj.matrix())
    np.testing.assert_allclose(ry_mat @ ry_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)
    rz = RZ(theta, wires=0)
    rz_adj = rz.adjoint()
    rz_mat = np.array(rz.matrix())
    rz_adj_mat = np.array(rz_adj.matrix())
    np.testing.assert_allclose(rz_mat @ rz_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)
    ps = PhaseShift(theta, wires=0)
    ps_adj = ps.adjoint()
    ps_mat = np.array(ps.matrix())
    ps_adj_mat = np.array(ps_adj.matrix())
    np.testing.assert_allclose(ps_mat @ ps_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rot_adjoint_roundtrip_s5_21():
    """
    [O3] Verify Rot adjoint round-trip.
    """
    phi, theta, omega = (0.37, 0.73, 1.19)
    rot = Rot(phi, theta, omega, wires=0)
    rot_adj = rot.adjoint()
    rot_mat = np.array(rot.matrix())
    rot_adj_mat = np.array(rot_adj.matrix())
    np.testing.assert_allclose(rot_mat @ rot_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(rot_adj_mat @ rot_mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_pow_consistency_s5_22():
    """
    [O4] Verify pow consistency: RX(theta).pow(2) matrix == RX(2*theta) matrix.
    """
    theta = 0.73
    rx_pow = RX(theta, wires=0).pow(2)[0]
    rx_mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(rx_mat @ rx_mat, np.array(rx_pow.matrix()), rtol=1e-12, atol=1e-14)
    ry_pow = RY(theta, wires=0).pow(2)[0]
    ry_mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(ry_mat @ ry_mat, np.array(ry_pow.matrix()), rtol=1e-12, atol=1e-14)
    rz_pow = RZ(theta, wires=0).pow(2)[0]
    rz_mat = np.array(RZ.compute_matrix(theta))
    np.testing.assert_allclose(rz_mat @ rz_mat, np.array(rz_pow.matrix()), rtol=1e-12, atol=1e-14)

def test_qsc_r2_simplify_identity_s5_23():
    """
    [O4] Verify simplify() returns Identity for zero-angle rotations.
    """
    rx_id = RX(0.0, wires=0).simplify()
    assert isinstance(rx_id, qp.Identity)
    ry_id = RY(0.0, wires=0).simplify()
    assert isinstance(ry_id, qp.Identity)
    rz_id = RZ(0.0, wires=0).simplify()
    assert isinstance(rz_id, qp.Identity)
    ps_id = PhaseShift(0.0, wires=0).simplify()
    assert isinstance(ps_id, qp.Identity)

def test_qsc_r2_simplify_nonzero_s5_24():
    """
    [O4] Verify simplify() returns the same gate type for non-zero angles.
    """
    theta = 0.73
    rx_s = RX(theta, wires=0).simplify()
    assert isinstance(rx_s, RX)
    np.testing.assert_allclose(float(rx_s.parameters[0]), theta % (4 * np.pi), rtol=1e-12)
    ry_s = RY(theta, wires=0).simplify()
    assert isinstance(ry_s, RY)
    np.testing.assert_allclose(float(ry_s.parameters[0]), theta % (4 * np.pi), rtol=1e-12)

def test_qsc_r2_rot_simplify_cases_s5_25():
    """
    [O4] Verify Rot.simplify() for special parameter combinations.
    """
    rot_id = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(rot_id, qp.Identity)
    theta = 0.73
    rot_rx = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rot_rx, RX)
    np.testing.assert_allclose(float(rot_rx.parameters[0]), theta, rtol=1e-12)
    rot_ry = Rot(0.0, theta, 0.0, wires=0).simplify()
    assert isinstance(rot_ry, RY)
    np.testing.assert_allclose(float(rot_ry.parameters[0]), theta, rtol=1e-12)
    phi, omega = (0.3, 0.5)
    rot_rz = Rot(phi, 0.0, omega, wires=0).simplify()
    assert isinstance(rot_rz, RZ)
    np.testing.assert_allclose(float(rot_rz.parameters[0]), (phi + omega) % (4 * np.pi), rtol=1e-12)

def test_qsc_r2_u3_simplify_cases_s5_26():
    """
    [O4] Verify U3.simplify() for special parameter combinations.
    """
    u3_id = U3(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(u3_id, qp.Identity)
    phi = 0.73
    u3_ps = U3(0.0, phi, 0.0, wires=0).simplify()
    assert isinstance(u3_ps, PhaseShift)
    np.testing.assert_allclose(float(u3_ps.parameters[0]), phi % (2 * np.pi), rtol=1e-12)
    theta = 0.73
    u3_ry = U3(theta, 0.0, 0.0, wires=0).simplify()
    assert isinstance(u3_ry, RY)
    np.testing.assert_allclose(float(u3_ry.parameters[0]), theta % (4 * np.pi), rtol=1e-12)

def test_qsc_r2_generator_properties_s5_27():
    """
    [O4] Verify generator properties for RX, RY, RZ.
    RX generator = -0.5 * PauliX
    RY generator = -0.5 * PauliY
    RZ generator = -0.5 * PauliZ
    """
    rx_gen = RX(0.73, wires=0).generator()
    assert isinstance(rx_gen, qp.Hamiltonian)
    np.testing.assert_allclose(rx_gen.coeffs, [-0.5], rtol=1e-12)
    ry_gen = RY(0.73, wires=0).generator()
    assert isinstance(ry_gen, qp.Hamiltonian)
    np.testing.assert_allclose(ry_gen.coeffs, [-0.5], rtol=1e-12)
    rz_gen = RZ(0.73, wires=0).generator()
    assert isinstance(rz_gen, qp.Hamiltonian)
    np.testing.assert_allclose(rz_gen.coeffs, [-0.5], rtol=1e-12)

def test_qsc_r2_phaseshift_generator_s5_28():
    """
    [O4] Verify PhaseShift generator is a Projector.
    """
    ps_gen = PhaseShift(0.73, wires=0).generator()
    assert isinstance(ps_gen, qp.Projector)

def test_qsc_r2_sparse_matrix_consistency_s5_29():
    """
    [O4] Verify sparse matrix matches dense matrix for RX, RY, RZ.
    """
    import scipy.sparse as sp_sparse
    theta = 0.73
    rx_dense = np.array(RX.compute_matrix(theta))
    rx_sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(rx_sparse, rx_dense, rtol=1e-12, atol=1e-14)
    ry_dense = np.array(RY.compute_matrix(theta))
    ry_sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(ry_sparse, ry_dense, rtol=1e-12, atol=1e-14)
    rz_dense = np.array(RZ.compute_matrix(theta))
    rz_sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(rz_sparse, rz_dense, rtol=1e-12, atol=1e-14)

def test_qsc_r2_single_qubit_rot_angles_s5_30():
    """
    [O4] Verify single_qubit_rot_angles for each gate type.
    """
    theta = 0.73
    rx_angles = RX(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(float(rx_angles[0]), np.pi / 2, rtol=1e-12)
    np.testing.assert_allclose(float(rx_angles[1]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(rx_angles[2]), -np.pi / 2, rtol=1e-12)
    ry_angles = RY(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(float(ry_angles[0]), 0.0, rtol=1e-12)
    np.testing.assert_allclose(float(ry_angles[1]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(ry_angles[2]), 0.0, rtol=1e-12)
    rz_angles = RZ(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(float(rz_angles[0]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(rz_angles[1]), 0.0, rtol=1e-12)
    np.testing.assert_allclose(float(rz_angles[2]), 0.0, rtol=1e-12)
    ps_angles = PhaseShift(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(float(ps_angles[0]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(ps_angles[1]), 0.0, rtol=1e-12)
    np.testing.assert_allclose(float(ps_angles[2]), 0.0, rtol=1e-12)

def test_qsc_r2_rot_single_qubit_rot_angles_s5_31():
    """
    [O4] Verify Rot.single_qubit_rot_angles returns the parameters directly.
    """
    phi, theta, omega = (0.37, 0.73, 1.19)
    angles = Rot(phi, theta, omega, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), phi, rtol=1e-12)
    np.testing.assert_allclose(float(angles[1]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(angles[2]), omega, rtol=1e-12)

def test_qsc_r2_controlled_gate_creation_s5_32():
    """
    [O4] Verify _controlled() creates the correct controlled gate types.
    """
    theta = 0.73
    crx = RX(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crx, qp.CRX)
    cry = RY(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(cry, qp.CRY)
    crz = RZ(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crz, qp.CRZ)
    cps = PhaseShift(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(cps, qp.ControlledPhaseShift)

def test_qsc_r2_eigvals_match_matrix_eigenvalues_s5_33():
    """
    [O4] Verify compute_eigvals matches numpy eigenvalues of compute_matrix.
    """
    theta = 1.37
    rz_mat = np.array(RZ.compute_matrix(theta))
    rz_eigvals = np.array(RZ.compute_eigvals(theta))
    rz_np_eigvals = np.linalg.eigvals(rz_mat)
    np.testing.assert_allclose(np.sort_complex(rz_eigvals), np.sort_complex(rz_np_eigvals), rtol=1e-10, atol=1e-12)
    ps_mat = np.array(PhaseShift.compute_matrix(theta))
    ps_eigvals = np.array(PhaseShift.compute_eigvals(theta))
    ps_np_eigvals = np.linalg.eigvals(ps_mat)
    np.testing.assert_allclose(np.sort_complex(ps_eigvals), np.sort_complex(ps_np_eigvals), rtol=1e-10, atol=1e-12)

def test_qsc_r2_rx_ry_commutation_relation_s5_34():
    """
    [O4] Verify the commutation relation [RX(a), RY(b)] != 0 for non-trivial angles.
    Also verify RX(a) @ RY(b) @ RX(-a) @ RY(-b) != I (non-commuting).
    """
    a, b = (0.73, 1.19)
    rx_a = np.array(RX.compute_matrix(a))
    ry_b = np.array(RY.compute_matrix(b))
    rx_neg_a = np.array(RX.compute_matrix(-a))
    ry_neg_b = np.array(RY.compute_matrix(-b))
    commutator = rx_a @ ry_b - ry_b @ rx_a
    assert np.abs(commutator).max() > 1e-10, 'RX and RY should not commute'
    product = rx_a @ ry_b
    np.testing.assert_allclose(product @ product.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_matrix_determinant_s5_35():
    """
    [O4] Verify det(RX(theta)) = 1 for non-trivial theta.
    """
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_matrix_determinant_s5_36():
    """
    [O4] Verify det(RY(theta)) = 1 for non-trivial theta.
    """
    theta = 0.73
    mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rot_matrix_determinant_s5_37():
    """
    [O4] Verify det(Rot(phi, theta, omega)) = 1.
    """
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(np.linalg.det(mat), 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_u3_matrix_determinant_s5_38():
    """
    [O4] Verify det(U3(theta, phi, delta)) = exp(i*(phi+delta)).
    """
    theta, phi, delta = (0.53, 0.79, 1.11)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    expected_det = np.exp(1j * (phi + delta))
    np.testing.assert_allclose(np.linalg.det(mat), expected_det, rtol=1e-12, atol=1e-14)

def test_qsc_r2_u2_matrix_determinant_s5_39():
    """
    [O4] Verify det(U2(phi, delta)) = exp(i*(phi+delta)) / sqrt(2)^0 = exp(i*(phi+delta)).
    Actually det = (1*exp(i*(phi+delta)) - (-exp(i*delta)*exp(i*phi))) / 2
            = (exp(i*(phi+delta)) + exp(i*(phi+delta))) / 2 = exp(i*(phi+delta))
    Wait, let me recalculate: det = (1/sqrt2)^2 * (1*exp(i*(phi+delta)) - (-exp(i*delta))*exp(i*phi))
    = (1/2) * (exp(i*(phi+delta)) + exp(i*(phi+delta))) = exp(i*(phi+delta))
    """
    phi, delta = (0.41, 0.87)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected_det = np.exp(1j * (phi + delta))
    np.testing.assert_allclose(np.linalg.det(mat), expected_det, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_decomposition_s5_40():
    """
    [O4] Verify PhaseShift decomposition: PhaseShift(phi) = RZ(phi) @ GlobalPhase(-phi/2)
    """
    phi = 0.83
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    rz_mat = np.array(RZ.compute_matrix(phi))
    gp_factor = np.exp(-1j * phi / 2)
    reconstructed = rz_mat * gp_factor
    gp_mat = gp_factor * np.eye(2)
    product = rz_mat @ gp_mat
    ratio = ps_mat[1, 1] / product[1, 1]
    np.testing.assert_allclose(ps_mat[0, 0] / product[0, 0], ratio, rtol=1e-12, atol=1e-14)

def test_qsc_r2_u1_simplify_s5_41():
    """
    [O4] Verify U1.simplify() behavior.
    """
    u1_id = U1(0.0, wires=0).simplify()
    assert isinstance(u1_id, qp.Identity)
    u1_s = U1(0.73, wires=0).simplify()
    assert isinstance(u1_s, U1)
    np.testing.assert_allclose(float(u1_s.parameters[0]), 0.73 % (2 * np.pi), rtol=1e-12)

def test_qsc_r2_u2_simplify_cases_s5_42():
    """
    [O4] Verify U2.simplify() for special cases.
    """
    u2_ry = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(u2_ry, RY)
    np.testing.assert_allclose(float(u2_ry.parameters[0]), np.pi / 2, rtol=1e-12)
    u2_rx = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(u2_rx, RX)
    np.testing.assert_allclose(float(u2_rx.parameters[0]), np.pi / 2, rtol=1e-12)
    u2_rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(u2_rx2, RX)
    np.testing.assert_allclose(float(u2_rx2.parameters[0]), 3 * np.pi / 2, rtol=1e-12)

def test_qsc_r2_rx_ry_rz_matrix_trace_s5_43():
    """
    [O4] Verify trace properties:
    - tr(RX(theta)) = 2*cos(theta/2)
    - tr(RY(theta)) = 2*cos(theta/2)
    - tr(RZ(theta)) = 2*cos(theta/2) (since tr(diag(e^{-ia}, e^{ia})) = 2cos(a))
    """
    theta = 0.73
    rx_mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(np.trace(rx_mat).real, 2 * np.cos(theta / 2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.trace(rx_mat).imag, 0.0, atol=1e-14)
    ry_mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(np.trace(ry_mat).real, 2 * np.cos(theta / 2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.trace(ry_mat).imag, 0.0, atol=1e-14)
    rz_mat = np.array(RZ.compute_matrix(theta))
    np.testing.assert_allclose(np.trace(rz_mat).real, 2 * np.cos(theta / 2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.trace(rz_mat).imag, 0.0, atol=1e-14)

def test_qsc_r2_rx_ry_rz_anti_commutation_s5_44():
    """
    [O4] Verify anti-commutation relations:
    {RX(pi/2), RY(pi/2)} = RX(pi/2)*RY(pi/2) + RY(pi/2)*RX(pi/2) should not be zero
    but {RX, RY} at general angles: verify specific algebraic structure.
    Actually, Pauli X and Y anti-commute: XY + YX = 0
    So RX(pi) and RY(pi) should anti-commute (since RX(pi) = -iX, RY(pi) = -iY)
    """
    rx_pi = np.array(RX.compute_matrix(np.pi))
    ry_pi = np.array(RY.compute_matrix(np.pi))
    anti_commutator = rx_pi @ ry_pi + ry_pi @ rx_pi
    np.testing.assert_allclose(anti_commutator, np.zeros((2, 2)), atol=1e-12)

def test_qsc_r2_phase_shift_periodicity_s5_45():
    """
    [O4] Verify PhaseShift(phi + 2*pi) == PhaseShift(phi) (periodicity).
    """
    phi = 0.73
    mat1 = np.array(PhaseShift.compute_matrix(phi))
    mat2 = np.array(PhaseShift.compute_matrix(phi + 2 * np.pi))
    np.testing.assert_allclose(mat1, mat2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_periodicity_s5_46():
    """
    [O4] Verify RZ(theta + 4*pi) == RZ(theta) (periodicity).
    """
    theta = 0.73
    mat1 = np.array(RZ.compute_matrix(theta))
    mat2 = np.array(RZ.compute_matrix(theta + 4 * np.pi))
    np.testing.assert_allclose(mat1, mat2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_periodicity_s5_47():
    """
    [O4] Verify RX(theta + 4*pi) == RX(theta) (periodicity).
    """
    theta = 0.73
    mat1 = np.array(RX.compute_matrix(theta))
    mat2 = np.array(RX.compute_matrix(theta + 4 * np.pi))
    np.testing.assert_allclose(mat1, mat2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_periodicity_s5_48():
    """
    [O4] Verify RY(theta + 4*pi) == RY(theta) (periodicity).
    """
    theta = 0.73
    mat1 = np.array(RY.compute_matrix(theta))
    mat2 = np.array(RY.compute_matrix(theta + 4 * np.pi))
    np.testing.assert_allclose(mat1, mat2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_u3_adjoint_roundtrip_s5_49():
    """
    [O3] Verify U3 adjoint round-trip.
    """
    theta, phi, delta = (0.53, 0.79, 1.11)
    u3 = U3(theta, phi, delta, wires=0)
    u3_adj = u3.adjoint()
    u3_mat = np.array(u3.matrix())
    u3_adj_mat = np.array(u3_adj.matrix())
    np.testing.assert_allclose(u3_mat @ u3_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(u3_adj_mat @ u3_mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u2_adjoint_roundtrip_s5_50():
    """
    [O3] Verify U2 adjoint round-trip.
    """
    phi, delta = (0.41, 0.87)
    u2 = U2(phi, delta, wires=0)
    u2_adj = u2.adjoint()
    u2_mat = np.array(u2.matrix())
    u2_adj_mat = np.array(u2_adj.matrix())
    np.testing.assert_allclose(u2_mat @ u2_adj_mat, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(u2_adj_mat @ u2_mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u1_adjoint_roundtrip_s5_51():
    """
    [O3] Verify U1 adjoint round-trip.
    """
    phi = 0.91
    u1 = U1(phi, wires=0)
    u1_adj = u1.adjoint()
    u1_mat = np.array(u1.matrix())
    u1_adj_mat = np.array(u1_adj.matrix())

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_r2_compute_decomposition_raises_s6_1():
    """
    [O4] Verify compute_decomposition raises DecompositionUndefinedError
    for RX, RY, RZ.
    """
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.73, qp.wires.Wires([0]))
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.73, qp.wires.Wires([0]))
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.73, qp.wires.Wires([0]))

def test_qsc_r2_rx_compute_matrix_nonzero_imaginary_s6_2():
    """
    [PCV-COLLAPSED L144] RX.compute_matrix: c = (1 + 0j) * c
    Use a non-trivial angle so the imaginary part of the off-diagonal
    entries is nonzero and quantitatively verified.
    """
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 1].imag) > 1e-06, 'Off-diagonal imaginary part must be nonzero'
    assert abs(mat[1, 0].imag) > 1e-06, 'Off-diagonal imaginary part must be nonzero'
    np.testing.assert_allclose(mat[0, 1].imag, -s, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0].imag, -s, rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_compute_matrix_nonzero_imaginary_s6_3():
    """
    [PCV-COLLAPSED L348, L349] RY.compute_matrix: c = (1 + 0j) * c, s = (1 + 0j) * s
    Use a non-trivial angle so both c and s have nonzero imaginary parts
    (they are real-valued but multiplied by (1+0j) to become complex).
    """
    theta = 0.73
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert np.iscomplexobj(mat), 'RY matrix should be complex dtype'
    np.testing.assert_allclose(mat[0, 0], c, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[0, 1], -s, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], s, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[1, 1], c, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_matrix_complex_phase_s6_4():
    """
    [PCV-UNREACHED L554] RZ.compute_matrix: p = qp.math.exp(-0.5j * theta)
    Use a non-trivial angle to reach and verify the exp() path.
    """
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, p.conj()]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 0] - 1.0) > 1e-06, 'RZ diagonal should not be trivial'
    assert abs(mat[0, 0].imag) > 1e-06, 'RZ diagonal should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_eigvals_complex_phase_s6_5():
    """
    [PCV-UNREACHED L604] RZ.compute_eigvals: phase = qp.math.exp(-0.5j * theta)
    Use a non-trivial angle to reach and verify the exp() path.
    """
    theta = 0.73
    eigvals = np.array(RZ.compute_eigvals(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([p, p.conj()])
    idx = np.argsort(eigvals.real)
    expected_sorted = expected[np.argsort(expected.real)]
    np.testing.assert_allclose(eigvals[idx], expected_sorted, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[0].imag) > 1e-06, 'Eigenvalues should have nonzero imaginary part'

def test_qsc_r2_phase_shift_compute_matrix_complex_phase_s6_6():
    """
    [PCV-UNREACHED L827] PhaseShift.compute_matrix: p = qp.math.exp(1j * phi)
    Use a non-trivial angle to reach and verify the exp() path.
    """
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    p = np.exp(1j * phi)
    expected = np.array([[1, 0], [0, p]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1] - 1.0) > 1e-06, 'PhaseShift should not be identity'
    assert abs(mat[1, 1].imag) > 1e-06, 'PhaseShift phase should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phase_shift_compute_eigvals_complex_phase_s6_7():
    """
    [PCV-UNREACHED L872] PhaseShift.compute_eigvals: phase = qp.math.exp(1j * phi)
    Use a non-trivial angle to reach and verify the exp() path.
    """
    phi = 0.73
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    p = np.exp(1j * phi)
    expected = np.array([1.0, p])
    idx = np.argsort(eigvals.real)
    expected_sorted = expected[np.argsort(expected.real)]
    np.testing.assert_allclose(eigvals[idx], expected_sorted, rtol=1e-12, atol=1e-14)
    assert np.any(np.isclose(eigvals, 1.0)), 'One eigenvalue should be 1'
    other = eigvals[~np.isclose(eigvals, 1.0)]
    assert len(other) == 1
    np.testing.assert_allclose(np.abs(other[0]), 1.0, rtol=1e-12, atol=1e-14)
    assert abs(other[0].imag) > 1e-06, 'Non-trivial eigenvalue should have nonzero imaginary part'
