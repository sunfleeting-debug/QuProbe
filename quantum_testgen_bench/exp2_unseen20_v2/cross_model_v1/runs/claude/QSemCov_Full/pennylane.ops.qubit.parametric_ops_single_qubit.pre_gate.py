# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp

def test_rot_simplify_all_zero_returns_identity_s0_1():
    """Rot with all angles ~0 mod 4pi simplifies to Identity."""
    op = qp.Rot(0.0, 0.0, 0.0, wires=0)
    out = op.simplify()
    assert isinstance(out, qp.Identity)
    assert out.wires == qp.wires.Wires([0])

def test_rot_simplify_all_zero_mod_4pi_returns_identity_s0_2():
    """Angles that are multiples of 4pi are treated as zero."""
    op = qp.Rot(4 * np.pi, -8 * np.pi, 8 * np.pi, wires='a')
    out = op.simplify()
    assert isinstance(out, qp.Identity)
    assert out.wires == qp.wires.Wires(['a'])

def test_rot_simplify_x_rotation_case_s0_3():
    """phi=pi/2, omega=7pi/2 (equivalent to -pi/2 mod 4pi) -> RX(theta)."""
    theta = 0.7
    op = qp.Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(op, qp.RX)
    assert np.allclose(op.parameters[0], theta)
    assert op.wires == qp.wires.Wires([0])

def test_rot_simplify_z_rotation_case_s0_4():
    """theta=0 -> RZ(phi+omega mod 4pi)."""
    phi, omega = (0.4, 1.1)
    op = qp.Rot(phi, 0.0, omega, wires=2).simplify()
    assert isinstance(op, qp.RZ)
    expected = (phi + omega) % (4 * np.pi)
    assert np.allclose(op.parameters[0], expected)

def test_rot_simplify_generic_returns_rot_with_reduced_params_s0_5():
    """Generic angles produce a new Rot with parameters reduced mod 4pi."""
    phi, theta, omega = (0.3, 0.9, -1.2)
    op = qp.Rot(phi, theta, omega, wires=0).simplify()
    assert isinstance(op, qp.Rot)
    expected = [p % (4 * np.pi) for p in (phi, theta, omega)]
    assert np.allclose(op.parameters, expected)

def test_rot_simplify_z_rotation_sum_mod_4pi_s0_6():
    """RZ angle wraps around mod 4pi."""
    op = qp.Rot(3 * np.pi, 0.0, 3 * np.pi, wires=0).simplify()
    assert isinstance(op, qp.RZ)
    assert np.allclose(op.parameters[0], 6 * np.pi % (4 * np.pi))

def test_phase_shift_compute_matrix_scalar_numpy_s0_7():
    phi = 0.5
    mat = qp.PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected, atol=1e-08)
    assert qp.math.get_interface(mat) == 'numpy'

def test_phase_shift_compute_matrix_batch_numpy_s0_8():
    """Batched phi returns shape (batch, 2, 2) diagonal matrices."""
    phis = np.array([0.1, 0.5, -0.3])
    mat = qp.PhaseShift.compute_matrix(phis)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        assert np.allclose(mat[i], np.diag([1.0, np.exp(1j * p)]), atol=1e-08)
    assert np.allclose(mat[:, 0, 1], 0.0)
    assert np.allclose(mat[:, 1, 0], 0.0)

def test_phase_shift_compute_matrix_autograd_s0_9():
    import pennylane.numpy as pnp
    phi = pnp.array(0.4, requires_grad=True)
    mat = qp.PhaseShift.compute_matrix(phi)
    assert mat.shape == (2, 2)
    assert np.allclose(np.diag(mat), [1.0, np.exp(1j * 0.4)], atol=1e-08)

def test_rz_compute_matrix_scalar_numpy_s0_10():
    theta = 0.7
    mat = qp.RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert np.allclose(mat, expected, atol=1e-08)

def test_rz_compute_matrix_batch_numpy_s0_11():
    """Batched theta returns shape (batch, 2, 2) diagonal matrices."""
    thetas = np.array([0.0, 0.5, -1.0, 2.0])
    mat = qp.RZ.compute_matrix(thetas)
    assert mat.shape == (4, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(mat[i], np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)]), atol=1e-08)
    assert np.allclose(mat[:, 0, 1], 0.0)
    assert np.allclose(mat[:, 1, 0], 0.0)

def test_rz_compute_matrix_autograd_s0_12():
    import pennylane.numpy as pnp
    theta = pnp.array(1.1, requires_grad=True)
    mat = qp.RZ.compute_matrix(theta)
    assert mat.shape == (2, 2)
    assert np.allclose(np.diag(mat), [np.exp(-0.55j), np.exp(0.55j)], atol=1e-08)

def test_phase_shift_matrix_matches_compute_matrix_s0_13():
    op = qp.PhaseShift(0.33, wires=0)
    assert np.allclose(op.matrix(), qp.PhaseShift.compute_matrix(0.33), atol=1e-08)

def test_rz_matrix_matches_compute_matrix_s0_14():
    op = qp.RZ(0.77, wires=0)
    assert np.allclose(op.matrix(), qp.RZ.compute_matrix(0.77), atol=1e-08)

def test_phase_shift_batch_unitarity_s0_15():
    phis = np.array([0.2, 1.0, 2.5])
    mat = qp.PhaseShift.compute_matrix(phis)
    for i in range(len(phis)):
        assert np.allclose(mat[i] @ mat[i].conj().T, np.eye(2), atol=1e-08)

def test_rz_batch_unitarity_s0_16():
    thetas = np.array([0.2, 1.0, 2.5])
    mat = qp.RZ.compute_matrix(thetas)
    for i in range(len(thetas)):
        assert np.allclose(mat[i] @ mat[i].conj().T, np.eye(2), atol=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp

def _allclose(a, b, atol=1e-07):
    return np.allclose(np.array(a), np.array(b), atol=atol)

def test_u1_compute_matrix_zero_angle_s1_1():
    """U1(0) must equal the 2x2 identity."""
    mat = qp.U1.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert _allclose(mat, expected)

def test_u1_compute_matrix_pi_s1_2():
    """U1(π) diagonal must be [1, -1]."""
    mat = qp.U1.compute_matrix(np.pi)
    expected = np.diag([1.0 + 0j, -1.0 + 0j])
    assert _allclose(mat, expected)

def test_u1_compute_matrix_half_pi_s1_3():
    """U1(π/2) diagonal must be [1, i]."""
    mat = qp.U1.compute_matrix(np.pi / 2)
    expected = np.diag([1.0 + 0j, 0.0 + 1j])
    assert _allclose(mat, expected)

def test_u1_compute_matrix_shape_and_dtype_s1_4():
    """Matrix must be (2,2) and complex."""
    mat = qp.U1.compute_matrix(0.3)
    assert mat.shape == (2, 2)
    assert np.issubdtype(np.array(mat).dtype, np.complexfloating)

def test_u1_compute_matrix_unitary_s1_5():
    """U1(φ) must be unitary for an arbitrary angle."""
    phi = 1.23
    mat = np.array(qp.U1.compute_matrix(phi))
    assert _allclose(mat @ mat.conj().T, np.eye(2))

def test_u1_compute_matrix_top_left_always_one_s1_6():
    """The (0,0) element of U1 is always 1 regardless of angle."""
    for phi in [0.0, 0.5, np.pi, 2 * np.pi]:
        mat = np.array(qp.U1.compute_matrix(phi))
        assert abs(mat[0, 0] - 1.0) < 1e-07, f'failed for phi={phi}'
        assert abs(mat[0, 1]) < 1e-07
        assert abs(mat[1, 0]) < 1e-07

def test_u1_compute_matrix_bottom_right_phase_s1_7():
    """The (1,1) element equals exp(i*φ)."""
    rng = np.random.default_rng(42)
    for phi in rng.uniform(-np.pi, np.pi, 5):
        mat = np.array(qp.U1.compute_matrix(phi))
        assert abs(mat[1, 1] - np.exp(1j * phi)) < 1e-07

def test_u1_compute_matrix_batched_shape_s1_8():
    """Batched input [φ1, φ2, φ3] must yield shape (3, 2, 2)."""
    phis = np.array([0.0, np.pi / 2, np.pi])
    mat = np.array(qp.U1.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)

def test_u1_compute_matrix_batched_values_s1_9():
    """Each slice of a batched result matches the scalar result."""
    phis = np.array([0.1, 0.5, 1.2])
    batch = np.array(qp.U1.compute_matrix(phis))
    for i, phi in enumerate(phis):
        single = np.array(qp.U1.compute_matrix(phi))
        assert _allclose(batch[i], single), f'mismatch at index {i}'

def test_u1_compute_matrix_batched_unitary_s1_10():
    """Every matrix in a batch must be unitary."""
    phis = np.array([0.3, 1.0, 2.5])
    batch = np.array(qp.U1.compute_matrix(phis))
    eye = np.eye(2)
    for i in range(len(phis)):
        m = batch[i]
        assert _allclose(m @ m.conj().T, eye), f'not unitary at index {i}'

def test_u1_compute_matrix_periodicity_s1_11():
    """U1(φ) == U1(φ + 2π) up to numerical precision."""
    phi = 0.7
    m1 = np.array(qp.U1.compute_matrix(phi))
    m2 = np.array(qp.U1.compute_matrix(phi + 2 * np.pi))
    assert _allclose(m1, m2)

def test_u1_via_operator_matches_static_s1_12():
    """Matrix from operator instance must equal the static compute_matrix result."""
    phi = 0.9
    op = qp.U1(phi, wires=0)
    assert _allclose(op.matrix(), qp.U1.compute_matrix(phi))

def test_u2_simplify_to_ry_at_zero_zero_s1_13():
    """U2(0, 0) simplifies to RY(π/2)."""
    op = qp.U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert _allclose(simplified.data[0], np.pi / 2)
    assert list(simplified.wires) == [0]

def test_u2_simplify_to_ry_matrix_match_s1_14():
    """The simplified RY(π/2) matrix must equal the original U2(0,0) matrix."""
    op = qp.U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert _allclose(op.matrix(), simplified.matrix())

def test_u2_simplify_to_rx_pi2_branch_s1_15():
    """U2(3π/2, π/2) simplifies to RX(π/2)."""
    op = qp.U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert _allclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_to_rx_pi2_matrix_match_s1_16():
    """Simplified RX(π/2) matrix matches original U2(3π/2, π/2) matrix up to global phase."""
    op = qp.U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    m_op = np.array(op.matrix())
    m_simp = np.array(simplified.matrix())
    ratios = m_op.ravel() / m_simp.ravel()
    ratios = ratios[np.abs(m_simp.ravel()) > 1e-09]
    assert _allclose(np.abs(ratios) - 1.0, np.zeros_like(np.abs(ratios)))

def test_u2_simplify_to_rx_3pi2_branch_s1_17():
    """U2(π/2, 3π/2) simplifies to RX(3π/2)."""
    op = qp.U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert _allclose(simplified.data[0], 3 * np.pi / 2)

def test_u2_simplify_to_rx_3pi2_matrix_match_s1_18():
    """Simplified RX(3π/2) matrix matches original U2(π/2, 3π/2) up to global phase."""
    op = qp.U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = op.simplify()
    m_op = np.array(op.matrix())
    m_simp = np.array(simplified.matrix())
    ratios = m_op.ravel() / m_simp.ravel()
    ratios = ratios[np.abs(m_simp.ravel()) > 1e-09]
    assert _allclose(np.abs(ratios) - 1.0, np.zeros_like(np.abs(ratios)))

def test_u2_simplify_fallback_returns_u2_s1_19():
    """An arbitrary U2 that matches no special case returns a U2."""
    op = qp.U2(0.4, 1.1, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.U2)

def test_u2_simplify_fallback_params_mod_2pi_s1_20():
    """Fallback simplify reduces parameters modulo 2π."""
    phi = 0.4 + 4 * np.pi
    delta = 1.1 + 2 * np.pi
    op = qp.U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.U2)
    assert _allclose(simplified.data[0], 0.4)
    assert _allclose(simplified.data[1], 1.1)

def test_u2_simplify_wires_preserved_s1_21():
    """simplify must preserve the wire label."""
    op = qp.U2(0.0, 0.0, wires=2)
    simplified = op.simplify()
    assert list(simplified.wires) == [2]

def test_u2_simplify_periodicity_ry_branch_s1_22():
    """U2(2π, 2π) reduces parameters to (0, 0) and simplifies to RY(π/2)."""
    op = qp.U2(2 * np.pi, 2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert _allclose(simplified.data[0], np.pi / 2)

def test_ry_compute_matrix_zero_s1_23():
    """RY(0) must equal the 2x2 identity."""
    mat = np.array(qp.RY.compute_matrix(0.0))
    assert _allclose(mat, np.eye(2))

def test_ry_compute_matrix_pi_s1_24():
    """RY(π) must equal [[0,-1],[1,0]] (up to sign convention)."""
    mat = np.array(qp.RY.compute_matrix(np.pi))
    expected = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert _allclose(mat, expected)

def test_ry_compute_matrix_half_pi_s1_25():
    """RY(π/2) must be the balanced Hadamard-like rotation with equal real entries."""
    mat = np.array(qp.RY.compute_matrix(np.pi / 2))
    c = np.cos(np.pi / 4)
    expected = np.array([[c, -c], [c, c]])
    assert _allclose(mat, expected)

def test_ry_compute_matrix_shape_s1_26():
    """Scalar input must yield (2, 2) shape."""
    mat = np.array(qp.RY.compute_matrix(0.7))
    assert mat.shape == (2, 2)

def test_ry_compute_matrix_real_entries_s1_27():
    """RY matrix must be purely real (no imaginary part)."""
    mat = np.array(qp.RY.compute_matrix(1.3))
    assert _allclose(mat.imag, np.zeros((2, 2)))

def test_ry_compute_matrix_unitary_s1_28():
    """RY(θ) must be unitary."""
    theta = 0.85
    mat = np.array(qp.RY.compute_matrix(theta))
    assert _allclose(mat @ mat.T, np.eye(2))

def test_ry_compute_matrix_determinant_one_s1_29():
    """det(RY(θ)) == 1 for all θ."""
    rng = np.random.default_rng(42)
    for theta in rng.uniform(-2 * np.pi, 2 * np.pi, 6):
        mat = np.array(qp.RY.compute_matrix(theta))
        assert abs(np.linalg.det(mat) - 1.0) < 1e-07, f'det != 1 for theta={theta}'

def test_ry_compute_matrix_symmetry_s1_30():
    """RY(-θ) == RY(θ).T (since RY is in SO(2))."""
    theta = 1.1
    m_neg = np.array(qp.RY.compute_matrix(-theta))
    m_pos = np.array(qp.RY.compute_matrix(theta))
    assert _allclose(m_neg, m_pos.T)

def test_ry_compute_matrix_batched_shape_s1_31():
    """Batched input must yield shape (n, 2, 2)."""
    thetas = np.array([0.0, 0.5, 1.0, 1.5])
    mat = np.array(qp.RY.compute_matrix(thetas))
    assert mat.shape == (4, 2, 2)

def test_ry_compute_matrix_batched_values_s1_32():
    """Each slice of a batched result must match the scalar compute_matrix."""
    thetas = np.array([0.2, 0.8, 1.6])
    batch = np.array(qp.RY.compute_matrix(thetas))
    for i, theta in enumerate(thetas):
        single = np.array(qp.RY.compute_matrix(theta))
        assert _allclose(batch[i], single), f'mismatch at index {i}'

def test_ry_compute_matrix_batched_unitary_s1_33():
    """Every matrix in a batch must be unitary."""
    thetas = np.array([0.1, 1.0, 2.9])
    batch = np.array(qp.RY.compute_matrix(thetas))
    for i in range(len(thetas)):
        m = batch[i]
        assert _allclose(m @ m.T, np.eye(2)), f'not unitary at index {i}'

def test_ry_compute_matrix_matches_operator_s1_34():
    """Matrix from operator instance must match compute_matrix."""
    theta = 0.6
    op = qp.RY(theta, wires=0)
    assert _allclose(op.matrix(), qp.RY.compute_matrix(theta))

def test_ry_compute_matrix_addition_formula_s1_35():
    """RY(α+β) == RY(α) @ RY(β) (rotation group property)."""
    rng = np.random.default_rng(42)
    alpha, beta = rng.uniform(0, np.pi, 2)
    m_sum = np.array(qp.RY.compute_matrix(alpha + beta))
    m_prod = np.array(qp.RY.compute_matrix(alpha)) @ np.array(qp.RY.compute_matrix(beta))
    assert _allclose(m_sum, m_prod)

# === Segment 2 ===
import numpy as np
import pennylane as qp

def _assert_allclose_complex(actual, expected, rtol=1e-12, atol=1e-12):
    np.testing.assert_allclose(np.asarray(actual, dtype=complex), np.asarray(expected, dtype=complex), rtol=rtol, atol=atol)

def test_rz_compute_eigvals_scalar_matches_diagonal_matrix_eigenvalues_s2_1():
    theta = 0.713
    eigvals = qp.RZ.compute_eigvals(theta)
    expected = np.exp(np.asarray(theta) * np.array([-0.5j, 0.5j]))
    assert np.ndim(eigvals) == 1
    assert eigvals.shape == (2,)
    _assert_allclose_complex(eigvals, expected)
    matrix = qp.RZ.compute_matrix(theta)
    _assert_allclose_complex(np.diag(matrix), eigvals)
    _assert_allclose_complex(np.abs(eigvals), np.ones(2))

def test_phaseshift_compute_eigvals_scalar_matches_expected_phase_s2_2():
    phi = 0.271
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    assert np.ndim(eigvals) == 1
    assert eigvals.shape == (2,)
    _assert_allclose_complex(eigvals, expected)
    _assert_allclose_complex(np.abs(eigvals), np.ones(2))

def test_phaseshift_compute_eigvals_vector_batched_values_and_phase_zero_s2_3():
    phis = np.array([0.0, np.pi / 3, np.pi / 2, np.pi])
    eigvals = qp.PhaseShift.compute_eigvals(phis)
    expected = np.exp(np.asarray(phis)[:, None] * np.array([0.0, 1j])[None, :])
    assert eigvals.shape == (4, 2)
    _assert_allclose_complex(eigvals, expected)
    _assert_allclose_complex(eigvals[0], np.array([1.0 + 0j, 1.0 + 0j]))
    _assert_allclose_complex(eigvals[1, 1], np.exp(1j * np.pi / 3))
    _assert_allclose_complex(eigvals[3, 1], -1.0 + 0j)
    _assert_allclose_complex(np.abs(eigvals), np.ones((4, 2)))

def test_phaseshift_compute_matrix_scalar_is_unitary_diagonal_phase_s2_4():
    phi = -0.437
    matrix = qp.PhaseShift.compute_matrix(phi)
    assert matrix.shape == (2, 2)
    expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
    _assert_allclose_complex(matrix, expected)
    _assert_allclose_complex(matrix[0, 1], 0.0)
    _assert_allclose_complex(matrix[1, 0], 0.0)
    dagger = np.conj(matrix.T)
    _assert_allclose_complex(matrix @ dagger, np.eye(2, dtype=complex), atol=1e-12)
    assert abs(np.linalg.det(matrix) - np.exp(1j * phi)) < 1e-12

def test_phaseshift_compute_matrix_vector_batch_matches_scalar_matrices_s2_5():
    phis = np.array([0.0, 0.31, -0.77, np.pi / 2])
    batched = qp.PhaseShift.compute_matrix(phis)
    assert batched.shape == (4, 2, 2)
    for phi, matrix in zip(phis, batched):
        scalar_matrix = qp.PhaseShift.compute_matrix(phi)
        _assert_allclose_complex(matrix, scalar_matrix)
        dagger = np.conj(matrix.T)
        _assert_allclose_complex(matrix @ dagger, np.eye(2, dtype=complex), atol=1e-12)
        _assert_allclose_complex(np.diag(matrix), [1.0 + 0j, np.exp(1j * phi)])
    _assert_allclose_complex(batched[0], np.eye(2, dtype=complex))
    _assert_allclose_complex(batched[3], np.array([[1.0 + 0j, 0.0], [0.0, 1j]]))

# === Segment 3 ===
import numpy as np
import pennylane as qp

def _assert_allclose_complex_s3(actual, expected, rtol=1e-12, atol=1e-12):
    np.testing.assert_allclose(np.asarray(actual, dtype=complex), np.asarray(expected, dtype=complex), rtol=rtol, atol=atol)

def test_rz_compute_eigvals_scalar_matches_diagonal_matrix_eigenvalues_s3_1():
    theta = 0.713
    eigvals = qp.RZ.compute_eigvals(theta)
    expected = np.exp(np.asarray(theta) * np.array([-0.5j, 0.5j]))
    assert np.ndim(eigvals) == 1
    assert eigvals.shape == (2,)
    _assert_allclose_complex_s3(eigvals, expected)
    matrix = qp.RZ.compute_matrix(theta)
    _assert_allclose_complex_s3(np.diag(matrix), eigvals)
    _assert_allclose_complex_s3(np.abs(eigvals), np.ones(2))

def test_rz_compute_eigvals_vector_returns_batched_outer_product_s3_2():
    angles = np.array([0.0, np.pi / 4, np.pi / 2, np.pi])
    eigvals = qp.RZ.compute_eigvals(angles)
    expected = np.exp(np.asarray(angles)[:, None] * np.array([-0.5j, 0.5j])[None, :])
    assert eigvals.shape == (4, 2)
    _assert_allclose_complex_s3(eigvals, expected)
    _assert_allclose_complex_s3(eigvals[0], np.array([1.0 + 0j, 1.0 + 0j]))
    _assert_allclose_complex_s3(eigvals[3], np.array([-1j, 1j]))
    _assert_allclose_complex_s3(np.abs(eigvals), np.ones((4, 2)))
    _assert_allclose_complex_s3(eigvals[:, 0] * eigvals[:, 1], np.ones(4))

def test_phaseshift_compute_eigvals_scalar_matches_expected_phase_s3_3():
    phi = 0.271
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    assert np.ndim(eigvals) == 1
    assert eigvals.shape == (2,)
    _assert_allclose_complex_s3(eigvals, expected)
    _assert_allclose_complex_s3(np.abs(eigvals), np.ones(2))

def test_phaseshift_compute_eigvals_vector_batched_values_and_phase_zero_s3_4():
    phis = np.array([0.0, np.pi / 3, np.pi / 2, np.pi])
    eigvals = qp.PhaseShift.compute_eigvals(phis)
    expected = np.exp(np.asarray(phis)[:, None] * np.array([0.0, 1j])[None, :])
    assert eigvals.shape == (4, 2)
    _assert_allclose_complex_s3(eigvals, expected)
    _assert_allclose_complex_s3(eigvals[0], np.array([1.0 + 0j, 1.0 + 0j]))
    _assert_allclose_complex_s3(eigvals[1, 1], np.exp(1j * np.pi / 3))
    _assert_allclose_complex_s3(eigvals[3, 1], -1.0 + 0j)
    _assert_allclose_complex_s3(np.abs(eigvals), np.ones((4, 2)))

def test_phaseshift_compute_matrix_scalar_is_unitary_diagonal_phase_s3_5():
    phi = -0.437
    matrix = qp.PhaseShift.compute_matrix(phi)
    assert matrix.shape == (2, 2)
    expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
    _assert_allclose_complex_s3(matrix, expected)
    _assert_allclose_complex_s3(matrix[0, 1], 0.0)
    _assert_allclose_complex_s3(matrix[1, 0], 0.0)
    dagger = np.conj(matrix.T)
    _assert_allclose_complex_s3(matrix @ dagger, np.eye(2, dtype=complex), atol=1e-12)
    assert abs(np.linalg.det(matrix) - np.exp(1j * phi)) < 1e-12

def test_phaseshift_compute_matrix_vector_batch_matches_scalar_matrices_s3_6():
    phis = np.array([0.0, 0.31, -0.77, np.pi / 2])
    batched = qp.PhaseShift.compute_matrix(phis)
    assert batched.shape == (4, 2, 2)
    for phi, matrix in zip(phis, batched):
        scalar_matrix = qp.PhaseShift.compute_matrix(phi)
        _assert_allclose_complex_s3(matrix, scalar_matrix)
        dagger = np.conj(matrix.T)
        _assert_allclose_complex_s3(matrix @ dagger, np.eye(2, dtype=complex), atol=1e-12)
        _assert_allclose_complex_s3(np.diag(matrix), [1.0 + 0j, np.exp(1j * phi)])
    _assert_allclose_complex_s3(batched[0], np.eye(2, dtype=complex))
    _assert_allclose_complex_s3(batched[3], np.array([[1.0 + 0j, 0.0], [0.0, 1j]]))

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp

def _matrix_allclose(a, b, atol=1e-07):
    return np.allclose(np.array(a), np.array(b), atol=atol)

def test_phaseshift_compute_matrix_zero_angle_s4_1():
    """phi=0 must give the 2x2 identity."""
    mat = qp.PhaseShift.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert _matrix_allclose(mat, expected)

def test_phaseshift_compute_matrix_scalar_pi_half_s4_2():
    """phi=pi/2 gives diag(1, i)."""
    phi = np.pi / 2
    mat = qp.PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, 1j]], dtype=complex)
    assert _matrix_allclose(mat, expected)

def test_phaseshift_compute_matrix_scalar_pi_s4_3():
    """phi=pi gives diag(1, -1), i.e. the Z gate up to global phase."""
    mat = qp.PhaseShift.compute_matrix(np.pi)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    assert _matrix_allclose(mat, expected)

def test_phaseshift_compute_matrix_scalar_negative_s4_4():
    """phi=-pi/3: matrix entry [1,1] == exp(-i*pi/3)."""
    phi = -np.pi / 3
    mat = qp.PhaseShift.compute_matrix(phi)
    assert _matrix_allclose(mat[0, 0], 1.0)
    assert _matrix_allclose(mat[0, 1], 0.0)
    assert _matrix_allclose(mat[1, 0], 0.0)
    assert _matrix_allclose(mat[1, 1], np.exp(1j * phi))

def test_phaseshift_compute_matrix_unitarity_scalar_s4_5():
    """The scalar matrix must be unitary for arbitrary phi."""
    phi = 1.23456
    mat = qp.PhaseShift.compute_matrix(phi)
    mat = np.array(mat, dtype=complex)
    assert _matrix_allclose(mat @ mat.conj().T, np.eye(2))

def test_phaseshift_compute_matrix_batched_shape_s4_6():
    """Batched input phi shape (3,) must yield output shape (3, 2, 2)."""
    phis = np.array([0.0, np.pi / 4, np.pi / 2])
    mat = qp.PhaseShift.compute_matrix(phis)
    assert np.array(mat).shape == (3, 2, 2)

def test_phaseshift_compute_matrix_batched_values_s4_7():
    """Each slice of the batched output must equal the scalar result."""
    phis = np.array([0.1, 0.5, 1.2])
    batch = np.array(qp.PhaseShift.compute_matrix(phis), dtype=complex)
    for i, phi in enumerate(phis):
        expected = np.array(qp.PhaseShift.compute_matrix(phi), dtype=complex)
        assert _matrix_allclose(batch[i], expected), f'Mismatch at index {i}'

def test_phaseshift_compute_matrix_batched_unitarity_s4_8():
    """Every matrix in a batch must be unitary."""
    phis = np.linspace(0, 2 * np.pi, 7)
    batch = np.array(qp.PhaseShift.compute_matrix(phis), dtype=complex)
    eye2 = np.eye(2, dtype=complex)
    for i in range(len(phis)):
        m = batch[i]
        assert _matrix_allclose(m @ m.conj().T, eye2), f'Not unitary at index {i}'

def test_phaseshift_compute_matrix_top_row_always_one_zero_s4_9():
    """First row of PhaseShift matrix is always [1, 0] regardless of phi."""
    for phi in [0.0, 0.3, np.pi, 2 * np.pi]:
        mat = np.array(qp.PhaseShift.compute_matrix(phi), dtype=complex)
        assert abs(mat[0, 0] - 1.0) < 1e-07
        assert abs(mat[0, 1]) < 1e-07

def test_phaseshift_compute_matrix_via_instance_s4_10():
    """Instance .matrix() must equal the static compute_matrix result."""
    phi = 0.7
    static = np.array(qp.PhaseShift.compute_matrix(phi), dtype=complex)
    instance = np.array(qp.PhaseShift(phi, wires=0).matrix(), dtype=complex)
    assert _matrix_allclose(static, instance)

def test_rx_simplify_zero_returns_identity_s4_11():
    """RX(0) simplifies to Identity."""
    op = qp.RX(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert list(result.wires) == [0]

def test_rx_simplify_4pi_returns_identity_s4_12():
    """RX(4*pi) is equivalent to identity and must simplify accordingly."""
    op = qp.RX(4 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_rx_simplify_8pi_returns_identity_s4_13():
    """RX(8*pi) reduced mod 4*pi is 0 -> Identity."""
    op = qp.RX(8 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_rx_simplify_nonzero_returns_rx_with_reduced_angle_s4_14():
    """RX(pi) has no simplification to identity; angle stays in [0, 4*pi)."""
    op = qp.RX(np.pi, wires=1)
    result = op.simplify()
    assert isinstance(result, qp.RX)
    theta = result.data[0]
    assert 0 <= float(theta) < 4 * np.pi

def test_rx_simplify_angle_beyond_4pi_reduces_s4_15():
    """RX(5*pi) simplifies to RX(pi) because 5*pi mod 4*pi = pi."""
    op = qp.RX(5 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.RX)
    assert abs(float(result.data[0]) - np.pi) < 1e-07

def test_rx_simplify_preserves_wire_s4_16():
    """Simplified RX keeps the original wire label."""
    op = qp.RX(np.pi / 3, wires=2)
    result = op.simplify()
    assert list(result.wires) == [2]

def test_rx_simplify_identity_matrix_matches_s4_17():
    """When RX simplifies to Identity, its matrix equals the 2x2 identity."""
    result = qp.RX(0.0, wires=0).simplify()
    mat = np.array(result.matrix(), dtype=complex)
    assert _matrix_allclose(mat, np.eye(2, dtype=complex))

def test_rx_simplify_reduced_angle_matrix_matches_original_s4_18():
    """Matrix of simplified RX must match the matrix of the original RX."""
    phi = 7 * np.pi
    original_mat = np.array(qp.RX(phi, wires=0).matrix(), dtype=complex)
    simplified_mat = np.array(qp.RX(phi, wires=0).simplify().matrix(), dtype=complex)
    assert _matrix_allclose(original_mat, simplified_mat)

def test_rx_simplify_small_positive_angle_stays_rx_s4_19():
    """A small positive angle that is not effectively zero stays as RX."""
    op = qp.RX(0.01, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.RX)
    assert abs(float(result.data[0]) - 0.01) < 1e-10

def test_ry_simplify_zero_returns_identity_s4_20():
    """RY(0) simplifies to Identity."""
    op = qp.RY(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert list(result.wires) == [0]

def test_ry_simplify_4pi_returns_identity_s4_21():
    """RY(4*pi) is equivalent to identity and must simplify accordingly."""
    op = qp.RY(4 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_ry_simplify_8pi_returns_identity_s4_22():
    """RY(8*pi) reduced mod 4*pi is 0 -> Identity."""
    op = qp.RY(8 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_ry_simplify_nonzero_returns_ry_with_reduced_angle_s4_23():
    """RY(pi) has no simplification to identity; angle stays in [0, 4*pi)."""
    op = qp.RY(np.pi, wires=1)
    result = op.simplify()
    assert isinstance(result, qp.RY)
    theta = result.data[0]
    assert 0 <= float(theta) < 4 * np.pi

def test_ry_simplify_angle_beyond_4pi_reduces_s4_24():
    """RY(5*pi) simplifies to RY(pi) because 5*pi mod 4*pi = pi."""
    op = qp.RY(5 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.RY)
    assert abs(float(result.data[0]) - np.pi) < 1e-07

def test_ry_simplify_preserves_wire_s4_25():
    """Simplified RY keeps the original wire label."""
    op = qp.RY(np.pi / 5, wires=3)
    result = op.simplify()
    assert list(result.wires) == [3]

def test_ry_simplify_identity_matrix_matches_s4_26():
    """When RY simplifies to Identity, its matrix equals the 2x2 identity."""
    result = qp.RY(0.0, wires=0).simplify()
    mat = np.array(result.matrix(), dtype=complex)
    assert _matrix_allclose(mat, np.eye(2, dtype=complex))

def test_ry_simplify_reduced_angle_matrix_matches_original_s4_27():
    """Matrix of simplified RY must match the matrix of the original RY."""
    phi = 9 * np.pi
    original_mat = np.array(qp.RY(phi, wires=0).matrix(), dtype=complex)
    simplified_mat = np.array(qp.RY(phi, wires=0).simplify().matrix(), dtype=complex)
    assert _matrix_allclose(original_mat, simplified_mat)

def test_ry_simplify_small_positive_angle_stays_ry_s4_28():
    """A small positive angle that is not effectively zero stays as RY."""
    op = qp.RY(0.01, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.RY)
    assert abs(float(result.data[0]) - 0.01) < 1e-10

def test_ry_simplify_real_matrix_s4_29():
    """RY matrix must be real for all angles (Y-rotation has only real entries)."""
    for phi in [0.3, np.pi / 2, np.pi]:
        mat = np.array(qp.RY(phi, wires=0).simplify().matrix(), dtype=complex)
        assert np.allclose(mat.imag, 0, atol=1e-07), f'Non-real entries at phi={phi}'

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
RTOL = 1e-07
ATOL = 1e-08

def _queued_matrix(build_operations, wire_order):
    with qp.queuing.AnnotatedQueue() as queue:
        build_operations()
    tape = qp.tape.QuantumScript.from_queue(queue)
    return np.asarray(qp.matrix(tape, wire_order=wire_order), dtype=complex)

def _assert_unitaries_equal_up_to_global_phase(actual, expected):
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    overlap = abs(np.trace(expected.conj().T @ actual)) / actual.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=RTOL, atol=ATOL)

def test_qsc_r1_rx_complex_dense_and_sparse_matrices_have_nonzero_imaginary_components_s5_1():
    theta = 0.73 + 0.41j
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    dense = np.asarray(mod.RX.compute_matrix(theta))
    sparse_csr = mod.RX.compute_sparse_matrix(theta, format='csr')
    sparse_csc = mod.RX.compute_sparse_matrix(theta, format='csc')
    assert abs(c.imag) > 0.05
    assert abs(expected[0, 1].imag) > 0.1
    np.testing.assert_allclose(dense, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(sparse_csr.toarray(), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(sparse_csc.toarray(), expected, rtol=RTOL, atol=ATOL)
    assert sparse_csr.format == 'csr'
    assert sparse_csc.format == 'csc'

def test_qsc_r1_ry_complex_dense_and_sparse_matrices_have_nonzero_imaginary_components_s5_2():
    theta = 0.73 + 0.41j
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    dense = np.asarray(mod.RY.compute_matrix(theta))
    sparse = mod.RY.compute_sparse_matrix(theta, format='coo')
    assert abs(c.imag) > 0.05
    assert abs(s.imag) > 0.1
    np.testing.assert_allclose(dense, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(sparse.toarray(), expected, rtol=RTOL, atol=ATOL)
    assert sparse.format == 'coo'

def test_qsc_r1_rz_complex_dense_sparse_and_eigenvalue_semantics_s5_3():
    theta = 0.67 + 0.38j
    expected_eigvals = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=complex)
    expected_matrix = np.diag(expected_eigvals)
    dense = np.asarray(mod.RZ.compute_matrix(theta))
    sparse = mod.RZ.compute_sparse_matrix(theta, format='csc')
    eigvals = np.asarray(mod.RZ.compute_eigvals(theta))
    assert abs(expected_eigvals[0].imag) > 0.1
    assert not np.isclose(abs(expected_eigvals[0]), abs(expected_eigvals[1]))
    np.testing.assert_allclose(dense, expected_matrix, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(sparse.toarray(), expected_matrix, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(eigvals, expected_eigvals, rtol=RTOL, atol=ATOL)
    assert sparse.format == 'csc'

def test_qsc_r1_u2_fractional_phases_are_quantitatively_preserved_s5_4():
    phi = 0.37
    delta = -0.83
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    actual = np.asarray(mod.U2.compute_matrix(phi, delta))
    assert abs(expected[1, 0].imag) > 0.2
    assert abs(expected[1, 1].imag) > 0.2
    np.testing.assert_allclose(actual.real, expected.real, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), rtol=RTOL, atol=ATOL)

def test_qsc_r1_multicontrolled_rx_decomposition_executes_both_hadamards_s5_5():
    theta = 0.731 + 0.19j
    actual = _queued_matrix(lambda: mod._controlled_rx_decomp(theta, wires=[0, 1, 2], control_wires=[0, 1], work_wires=[], work_wire_type='borrowed'), [0, 1, 2])
    expected_op = qp.ctrl(mod.RX(theta, wires=2), control=[0, 1])
    expected = np.asarray(qp.matrix(expected_op, wire_order=[0, 1, 2]))
    assert np.max(np.abs(actual.imag)) > 0.1
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    with qp.queuing.AnnotatedQueue() as queue:
        mod._controlled_rx_decomp(theta, wires=[0, 1, 2], control_wires=[0, 1], work_wires=[], work_wire_type='borrowed')
    names = [op.name for op in queue.queue]
    assert names.count('Hadamard') == 2
    assert names.count('RZ') == 2
    assert names.count('MultiControlledX') == 2

def test_qsc_r1_ry_to_rx_clifford_decomposition_uses_nontrivial_adjoint_s_s5_6():
    phi = 0.731
    actual = _queued_matrix(lambda: mod._ry_to_rx_cliff(phi, wires=0), [0])
    expected = np.asarray(mod.RY.compute_matrix(phi))
    s_matrix = np.asarray(qp.matrix(qp.S(0)))
    s_adjoint_matrix = np.asarray(qp.matrix(qp.adjoint(qp.S(0))))
    np.testing.assert_allclose(s_adjoint_matrix, np.array([[1, 0], [0, -1j]], dtype=complex), rtol=RTOL, atol=ATOL)
    assert not np.allclose(s_adjoint_matrix, s_matrix)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    assert abs(actual[0, 1]) > 0.3
    assert abs(actual[1, 0]) > 0.3

def test_qsc_r1_ry_to_rz_clifford_decomposition_has_exact_target_semantics_s5_7():
    phi = -0.617
    actual = _queued_matrix(lambda: mod._ry_to_rz_cliff(phi, wires=0), [0])
    expected = np.asarray(mod.RY.compute_matrix(phi))
    left_basis = np.asarray(qp.matrix(qp.Hadamard(0) @ qp.adjoint(qp.S(0))))
    right_basis = np.asarray(qp.matrix(qp.S(0) @ qp.Hadamard(0)))
    assert not np.allclose(left_basis, right_basis)
    np.testing.assert_allclose(left_basis.conj().T, right_basis, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)

def test_qsc_r1_batched_rz_and_phase_shift_matrices_and_eigenvalues_s5_8():
    angles = np.array([0.23, -0.71, 1.19])
    rz_expected = np.stack([np.diag([np.exp(-0.5j * x), np.exp(0.5j * x)]) for x in angles])
    phase_expected = np.stack([np.diag([1, np.exp(1j * x)]) for x in angles])
    np.testing.assert_allclose(np.asarray(mod.RZ.compute_matrix(angles)), rz_expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.asarray(mod.RZ.compute_eigvals(angles)), np.stack([np.diag(matrix) for matrix in rz_expected]), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.asarray(mod.PhaseShift.compute_matrix(angles)), phase_expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.asarray(mod.PhaseShift.compute_eigvals(angles)), np.stack([np.diag(matrix) for matrix in phase_expected]), rtol=RTOL, atol=ATOL)

def test_qsc_r1_rotation_generators_angles_adjoint_pow_and_controlled_semantics_s5_9():
    theta = 0.47
    paulis = {mod.RX: np.array([[0, 1], [1, 0]], dtype=complex), mod.RY: np.array([[0, -1j], [1j, 0]], dtype=complex), mod.RZ: np.array([[1, 0], [0, -1]], dtype=complex)}
    for rotation, pauli in paulis.items():
        op = rotation(theta, wires=1)
        matrix = np.asarray(qp.matrix(op))
        adjoint_matrix = np.asarray(qp.matrix(op.adjoint()))
        powered_matrix = np.asarray(qp.matrix(op.pow(-0.7)[0]))
        expected_power = np.asarray(rotation.compute_matrix(-0.7 * theta))
        generator_matrix = np.asarray(qp.matrix(op.generator(), wire_order=[1]))
        assert op.resource_params == {}
        assert not np.allclose(matrix, adjoint_matrix)
        np.testing.assert_allclose(adjoint_matrix, matrix.conj().T, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(adjoint_matrix @ matrix, np.eye(2), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(powered_matrix, expected_power, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(generator_matrix, -0.5 * pauli, rtol=RTOL, atol=ATOL)
        controlled = op._controlled(qp.wires.Wires([0]))
        controlled_matrix = np.asarray(qp.matrix(controlled, wire_order=[0, 1]))
        expected_controlled = np.eye(4, dtype=complex)
        expected_controlled[2:, 2:] = matrix
        np.testing.assert_allclose(controlled_matrix, expected_controlled, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(mod.RX(theta, 0).single_qubit_rot_angles(), [np.pi / 2, theta, -np.pi / 2], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(mod.RY(theta, 0).single_qubit_rot_angles(), [0, theta, 0], atol=ATOL)
    np.testing.assert_allclose(mod.RZ(theta, 0).single_qubit_rot_angles(), [theta, 0, 0], atol=ATOL)

def test_qsc_r1_primitive_rotation_decomposition_contract_is_undefined_s5_10():
    for rotation in (mod.RX, mod.RY, mod.RZ):
        with pytest.raises(DecompositionUndefinedError):
            rotation.compute_decomposition(0.37, wires=[0])

def test_qsc_r1_rotation_simplification_preserves_exact_periodic_matrices_s5_11():
    for rotation in (mod.RX, mod.RY, mod.RZ):
        identity = rotation(4 * np.pi, wires=0).simplify()
        assert isinstance(identity, qp.Identity)
        np.testing.assert_allclose(qp.matrix(identity), np.eye(2), rtol=RTOL, atol=ATOL)
        original = rotation(4 * np.pi + 0.37, wires=0)
        simplified = original.simplify()
        assert isinstance(simplified, rotation)
        np.testing.assert_allclose(qp.matrix(simplified), qp.matrix(original), rtol=RTOL, atol=ATOL)

def test_qsc_r1_phase_shift_generator_decomposition_adjoint_pow_and_control_s5_12():
    phi = 0.61
    op = mod.PhaseShift(phi, wires=1)
    expected = np.diag([1, np.exp(1j * phi)])
    np.testing.assert_allclose(qp.matrix(op), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.generator(), wire_order=[1]), np.diag([0, 1]), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), expected.conj().T, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.pow(-1.3)[0]), np.diag([1, np.exp(-1.3j * phi)]), rtol=RTOL, atol=ATOL)
    decomposed = _queued_matrix(lambda: mod.PhaseShift.compute_decomposition(phi, wires=[1]), [1])
    np.testing.assert_allclose(decomposed, expected, rtol=RTOL, atol=ATOL)
    controlled = op._controlled(qp.wires.Wires([0]))
    controlled_expected = np.diag([1, 1, 1, np.exp(1j * phi)])
    np.testing.assert_allclose(qp.matrix(controlled, wire_order=[0, 1]), controlled_expected, rtol=RTOL, atol=ATOL)
    assert isinstance(mod.PhaseShift(2 * np.pi, 0).simplify(), qp.Identity)
    simplified = mod.PhaseShift(2 * np.pi + phi, 0).simplify()
    np.testing.assert_allclose(qp.matrix(simplified), expected, rtol=RTOL, atol=ATOL)

def test_qsc_r1_multicontrolled_phase_decomposition_has_only_final_basis_phase_s5_13():
    theta = 0.73
    actual = _queued_matrix(lambda: mod._cphase_to_ppr(theta, wires=[0, 1, 2]), [0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[-1, -1] = np.exp(1j * theta)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    assert abs(actual[-1, -1].imag) > 0.6
    np.testing.assert_allclose(actual[:-1, :-1], np.eye(7), rtol=RTOL, atol=ATOL)

def test_qsc_r1_rot_matrix_decomposition_adjoint_and_simplification_branches_s5_14():
    phi, theta, omega = (0.37, -0.82, 1.13)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    op = mod.Rot(phi, theta, omega, wires=0)
    actual = np.asarray(qp.matrix(op))
    decomposed = _queued_matrix(lambda: mod.Rot.compute_decomposition(phi, theta, omega, wires=[0]), [0])
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(decomposed, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), expected.conj().T, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [phi, theta, omega], rtol=RTOL, atol=ATOL)
    simplification_cases = [(mod.Rot(0, 0, 0, 0), qp.Identity), (mod.Rot(np.pi / 2, 0.41, 7 * np.pi / 2, 0), mod.RX), (mod.Rot(0, -0.52, 0, 0), mod.RY), (mod.Rot(0.29, 0, 0.43, 0), mod.RZ), (mod.Rot(np.pi, np.pi / 2, 0, 0), qp.Hadamard)]
    for original, expected_type in simplification_cases:
        simplified = original.simplify()
        assert isinstance(simplified, expected_type)
        _assert_unitaries_equal_up_to_global_phase(qp.matrix(simplified), qp.matrix(original))

def test_qsc_r1_u1_exact_phase_semantics_decomposition_and_simplification_s5_15():
    phi = -0.79
    expected = np.diag([1, np.exp(1j * phi)])
    op = mod.U1(phi, wires=0)
    np.testing.assert_allclose(qp.matrix(op), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.generator()), np.diag([0, 1]), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), expected.conj().T, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.pow(0.4)[0]), np.diag([1, np.exp(0.4j * phi)]), rtol=RTOL, atol=ATOL)
    decomposed = _queued_matrix(lambda: mod.U1.compute_decomposition(phi, wires=[0]), [0])
    np.testing.assert_allclose(decomposed, expected, rtol=RTOL, atol=ATOL)
    assert isinstance(mod.U1(2 * np.pi, 0).simplify(), qp.Identity)
    simplified = mod.U1(2 * np.pi + 0.31, 0).simplify()
    np.testing.assert_allclose(qp.matrix(simplified), np.diag([1, np.exp(0.31j)]), rtol=RTOL, atol=ATOL)

def test_qsc_r1_u2_decomposition_adjoint_and_all_simplification_branches_s5_16():
    phi, delta = (0.37, -0.83)
    op = mod.U2(phi, delta, wires=0)
    matrix = np.asarray(qp.matrix(op))
    decomposed = _queued_matrix(lambda: mod.U2.compute_decomposition(phi, delta, wires=[0]), [0])
    np.testing.assert_allclose(decomposed, matrix, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), matrix.conj().T, rtol=RTOL, atol=ATOL)
    assert not np.allclose(qp.matrix(op.adjoint()), matrix)
    simplification_cases = [(mod.U2(0, 0, 0), mod.RY), (mod.U2(3 * np.pi / 2, np.pi / 2, 0), mod.RX), (mod.U2(np.pi / 2, 3 * np.pi / 2, 0), mod.RX), (mod.U2(0.41, 0.72, 0), mod.U2)]
    for original, expected_type in simplification_cases:
        simplified = original.simplify()
        assert isinstance(simplified, expected_type)
        _assert_unitaries_equal_up_to_global_phase(qp.matrix(simplified), qp.matrix(original))

def test_qsc_r1_u3_matrix_decomposition_adjoint_and_simplification_branches_s5_17():
    theta, phi, delta = (0.91, -0.47, 1.23)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    op = mod.U3(theta, phi, delta, wires=0)
    decomposed = _queued_matrix(lambda: mod.U3.compute_decomposition(theta, phi, delta, wires=[0]), [0])
    np.testing.assert_allclose(qp.matrix(op), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(decomposed, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), expected.conj().T, rtol=RTOL, atol=ATOL)
    assert not np.allclose(qp.matrix(op.adjoint()), expected)
    simplification_cases = [(mod.U3(0, 0, 0, 0), qp.Identity), (mod.U3(0, 0.43, 0, 0), mod.PhaseShift), (mod.U3(0.67, 3 * np.pi / 2, np.pi / 2, 0), mod.RX), (mod.U3(-0.52, 0, 0, 0), mod.RY), (mod.U3(0.61, 0.29, 0.83, 0), mod.U3)]
    for original, expected_type in simplification_cases:
        simplified = original.simplify()
        assert isinstance(simplified, expected_type)
        _assert_unitaries_equal_up_to_global_phase(qp.matrix(simplified), qp.matrix(original))

def test_qsc_r1_multicontrolled_ry_rz_and_rot_decompositions_match_exact_controls_s5_18():
    cases = [(lambda: mod._controlled_ry_decomp(0.61, wires=[0, 1, 2], control_wires=[0, 1], work_wires=[], work_wire_type='borrowed'), qp.ctrl(mod.RY(0.61, wires=2), control=[0, 1])), (lambda: mod._controlled_rz_decomp(-0.73, wires=[0, 1, 2], control_wires=[0, 1], work_wires=[], work_wire_type='borrowed'), qp.ctrl(mod.RZ(-0.73, wires=2), control=[0, 1])), (lambda: mod._controlled_rot_decomp(0.31, -0.57, 0.89, wires=[0, 1, 2], control_wires=[0, 1], work_wires=[], work_wire_type='borrowed'), qp.ctrl(mod.Rot(0.31, -0.57, 0.89, wires=2), control=[0, 1]))]
    for build, expected_op in cases:
        actual = _queued_matrix(build, [0, 1, 2])
        expected = np.asarray(qp.matrix(expected_op, wire_order=[0, 1, 2]))
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)

def test_qsc_r1_single_control_decomposition_paths_match_native_controlled_gates_s5_19():
    cases = [(lambda: mod._controlled_rx_decomp(0.31, wires=[0, 1], control_wires=[0], work_wires=[], work_wire_type='borrowed'), qp.CRX(0.31, wires=[0, 1])), (lambda: mod._controlled_ry_decomp(-0.47, wires=[0, 1], control_wires=[0], work_wires=[], work_wire_type='borrowed'), qp.CRY(-0.47, wires=[0, 1])), (lambda: mod._controlled_rz_decomp(0.83, wires=[0, 1], control_wires=[0], work_wires=[], work_wire_type='borrowed'), qp.CRZ(0.83, wires=[0, 1])), (lambda: mod._controlled_rot_decomp(0.31, -0.47, 0.83, wires=[0, 1], control_wires=[0], work_wires=[], work_wire_type='borrowed'), qp.CRot(0.31, -0.47, 0.83, wires=[0, 1]))]
    for build, expected_op in cases:
        actual = _queued_matrix(build, [0, 1])
        expected = np.asarray(qp.matrix(expected_op, wire_order=[0, 1]))
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)

def test_qsc_r1_resource_functions_distinguish_single_and_multiple_controls_s5_20():
    common = {'num_work_wires': 1, 'work_wire_type': 'borrowed'}
    assert mod._controlled_rx_resource(num_control_wires=1, **common) == {qp.CRX: 1}
    assert mod._controlled_ry_resource(num_control_wires=1, **common) == {qp.CRY: 1}
    assert mod._controlled_rz_resource(num_control_wires=1, **common) == {qp.CRZ: 1}
    assert mod._controlled_rot_resource(num_control_wires=1, **common) == {qp.CRot: 1}
    rx_resources = mod._controlled_rx_resource(num_control_wires=2, **common)
    ry_resources = mod._controlled_ry_resource(num_control_wires=2, **common)
    rz_resources = mod._controlled_rz_resource(num_control_wires=2, **common)
    rot_resources = mod._controlled_rot_resource(num_control_wires=2, **common)
    assert rx_resources[qp.H] == 2
    assert rx_resources[qp.RZ] == 2
    assert sorted(rx_resources.values()) == [2, 2, 2]
    assert ry_resources[qp.RY] == 2
    assert sorted(ry_resources.values()) == [2, 2]
    assert rz_resources[qp.RZ] == 2
    assert sorted(rz_resources.values()) == [2, 2]
    assert rot_resources[qp.RZ] == 3
    assert rot_resources[qp.RY] == 2
    assert sorted(rot_resources.values()) == [2, 2, 3]
    cphase_resources = mod._cphase_to_ppr_resource(num_control_wires=2)
    assert sorted(cphase_resources.values()) == [1, 1, 3, 3]

def test_qsc_r1_can_replace_rejects_trainable_values_and_accepts_exact_constants_s5_21():
    assert mod._can_replace(0.0, 0.0)
    assert mod._can_replace(2 * np.pi, 2 * np.pi)
    assert not mod._can_replace(0.37, 0.38)
    trainable = qp.numpy.array(0.0, requires_grad=True)
    assert not mod._can_replace(trainable, 0.0)

# === Segment 6 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
RTOL = 1e-07
ATOL = 1e-08

def test_qsc_r1_rz_tensorflow_specific_exp_path_with_complex_phase_s6_1(monkeypatch):
    theta = np.array(0.67 + 0.38j)
    cast_calls = []

    def numpy_cast_like(value, like):
        cast_calls.append((value, like))
        return np.asarray(value, dtype=np.asarray(like).dtype)
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args: 'tensorflow')
    monkeypatch.setattr(qp.math, 'cast_like', numpy_cast_like)
    actual = np.asarray(mod.RZ.compute_matrix(theta), dtype=complex)
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, np.conj(p)]], dtype=complex)
    assert cast_calls
    assert abs(p.imag) > 0.1
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    assert abs(actual[1, 1] - np.exp(0.5j * theta)) > 0.1

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U3, _rz_to_ry_cliff

def _force_tensorflow_branch(monkeypatch, target_args):
    original_get_interface = qp.math.get_interface
    original_asarray = qp.math.asarray
    original_cast_like = qp.math.cast_like

    def selective_get_interface(*args):
        if len(args) == len(target_args) and all((arg is target for arg, target in zip(args, target_args))):
            return 'tensorflow'
        return original_get_interface(*args)

    def numpy_asarray_for_tensorflow(value, like=None, **kwargs):
        if like == 'tensorflow':
            return np.asarray(value, dtype=kwargs.get('dtype'))
        return original_asarray(value, like=like, **kwargs)

    def numpy_cast_like(value, like):
        like_array = np.asarray(like)
        if like_array.ndim == 0 and np.iscomplexobj(like_array):
            dtype = np.result_type(np.asarray(value).dtype, like_array.dtype)
            return np.asarray(value, dtype=dtype)
        return original_cast_like(value, like)
    monkeypatch.setattr(qp.math, 'get_interface', selective_get_interface)
    monkeypatch.setattr(qp.math, 'asarray', numpy_asarray_for_tensorflow)
    monkeypatch.setattr(qp.math, 'cast_like', numpy_cast_like)

def _compose_decomposition(operations):
    result = np.eye(2, dtype=complex)
    for operation in operations:
        result = np.asarray(qp.matrix(operation), dtype=complex) @ result
    return result

def test_qsc_r2_rz_tensorflow_eigvals_use_exp_and_conjugate_s7_1(monkeypatch):
    theta = np.array([0.37, -1.11, 2.03], dtype=np.float64)
    _force_tensorflow_branch(monkeypatch, (theta,))
    eigvals = np.asarray(RZ.compute_eigvals(theta))
    matrices = np.asarray(RZ.compute_matrix(theta))
    negative_phase = np.exp(-0.5j * theta)
    positive_phase = np.exp(0.5j * theta)
    expected_eigvals = np.stack([negative_phase, positive_phase], axis=-1)
    expected_matrices = np.zeros((theta.size, 2, 2), dtype=complex)
    expected_matrices[:, 0, 0] = negative_phase
    expected_matrices[:, 1, 1] = positive_phase
    np.testing.assert_allclose(eigvals, expected_eigvals, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(eigvals[:, 1], np.conjugate(eigvals[:, 0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(matrices, expected_matrices, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diagonal(matrices, axis1=-2, axis2=-1), eigvals, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(np.imag(eigvals))) > 0.4

def test_qsc_r2_phaseshift_tensorflow_matrix_and_eigvals_on_complex_state_s7_2(monkeypatch):
    phi = np.array([0.73, -1.27, 2.19], dtype=np.float64)
    _force_tensorflow_branch(monkeypatch, (phi,))
    matrices = np.asarray(PhaseShift.compute_matrix(phi))
    eigvals = np.asarray(PhaseShift.compute_eigvals(phi))
    phases = np.exp(1j * phi)
    expected_matrices = np.zeros((phi.size, 2, 2), dtype=complex)
    expected_matrices[:, 0, 0] = 1.0
    expected_matrices[:, 1, 1] = phases
    expected_eigvals = np.stack([np.ones_like(phases), phases], axis=-1)
    np.testing.assert_allclose(matrices, expected_matrices, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(eigvals, expected_eigvals, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diagonal(matrices, axis1=-2, axis2=-1), eigvals, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    for index, phase in enumerate(phases):
        expected_state = np.array([psi[0], phase * psi[1]])
        actual_state = matrices[index] @ psi
        actual_rho = matrices[index] @ rho @ matrices[index].conj().T
        np.testing.assert_allclose(actual_state, expected_state, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual_rho, np.outer(expected_state, expected_state.conj()), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(matrices[index].conj().T @ matrices[index], np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_to_ry_cliff_executes_complex_adjoint_basis_change_s7_3(monkeypatch):
    captured = {}
    original_change_op_basis = qp.change_op_basis

    def capture_change_op_basis(*args, **kwargs):
        captured['args'] = args
        captured['result'] = original_change_op_basis(*args, **kwargs)
        return captured['result']
    monkeypatch.setattr(qp, 'change_op_basis', capture_change_op_basis)
    phi = 0.731
    _rz_to_ry_cliff(phi, wires=0)
    assert len(captured['args']) == 3
    initial_basis, target, final_basis = captured['args']
    initial_matrix = np.asarray(qp.matrix(initial_basis), dtype=complex)
    target_matrix = np.asarray(qp.matrix(target), dtype=complex)
    final_matrix = np.asarray(qp.matrix(final_basis), dtype=complex)
    result_matrix = np.asarray(qp.matrix(captured['result']), dtype=complex)
    expected_initial = np.array([[1, 1], [1j, -1j]], dtype=complex) / np.sqrt(2)
    expected_final = np.array([[1, -1j], [1, 1j]], dtype=complex) / np.sqrt(2)
    expected_rz = np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)])
    manual_basis_change = final_matrix @ target_matrix @ initial_matrix
    np.testing.assert_allclose(initial_matrix, expected_initial, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(final_matrix, expected_final, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(final_matrix, initial_matrix.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(manual_basis_change, expected_rz, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result_matrix, expected_rz, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(result_matrix @ psi, expected_rz @ psi, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(np.imag(final_matrix)) > 0.9

def test_qsc_r2_rot_tensorflow_branch_matches_formula_and_decomposition_s7_4(monkeypatch):
    phi = np.array([0.37, -0.83, 1.41], dtype=np.float64)
    theta = np.array([0.73, 1.19, -0.47], dtype=np.float64)
    omega = np.array([-1.07, 0.29, 2.13], dtype=np.float64)
    _force_tensorflow_branch(monkeypatch, (phi, theta, omega))
    matrices = np.asarray(Rot.compute_matrix(phi, theta, omega))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.empty((theta.size, 2, 2), dtype=complex)
    expected[:, 0, 0] = np.exp(-0.5j * (phi + omega)) * c
    expected[:, 0, 1] = -np.exp(0.5j * (phi - omega)) * s
    expected[:, 1, 0] = np.exp(-0.5j * (phi - omega)) * s
    expected[:, 1, 1] = np.exp(0.5j * (phi + omega)) * c
    np.testing.assert_allclose(matrices, expected, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    for index in range(theta.size):
        decomposition = Rot.compute_decomposition(float(phi[index]), float(theta[index]), float(omega[index]), wires=0)
        reconstructed = _compose_decomposition(decomposition)
        np.testing.assert_allclose(reconstructed, expected[index], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(matrices[index].conj().T @ matrices[index], np.eye(2), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(matrices[index] @ psi, reconstructed @ psi, rtol=1e-12, atol=1e-12)
    operation = Rot(0.37, 0.73, -1.07, wires=0)
    unitary = np.asarray(qp.matrix(operation))
    adjoint = np.asarray(qp.matrix(operation.adjoint()))
    np.testing.assert_allclose(adjoint @ unitary, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_tensorflow_branch_matches_formula_and_decomposition_s7_5(monkeypatch):
    theta = np.array([0.41, 1.23, -0.67], dtype=np.float64)
    phi = np.array([0.79, -1.31, 2.17], dtype=np.float64)
    delta = np.array([-0.53, 1.07, 0.31], dtype=np.float64)
    _force_tensorflow_branch(monkeypatch, (theta, phi, delta))
    matrices = np.asarray(U3.compute_matrix(theta, phi, delta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.empty((theta.size, 2, 2), dtype=complex)
    expected[:, 0, 0] = c
    expected[:, 0, 1] = -s * np.exp(1j * delta)
    expected[:, 1, 0] = s * np.exp(1j * phi)
    expected[:, 1, 1] = c * np.exp(1j * (phi + delta))
    np.testing.assert_allclose(matrices, expected, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    for index in range(theta.size):
        decomposition = U3.compute_decomposition(float(theta[index]), float(phi[index]), float(delta[index]), wires=0)
        reconstructed = _compose_decomposition(decomposition)
        np.testing.assert_allclose(reconstructed, expected[index], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(matrices[index].conj().T @ matrices[index], np.eye(2), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(matrices[index] @ psi, reconstructed @ psi, rtol=1e-12, atol=1e-12)
    operation = U3(0.41, 0.79, -0.53, wires=0)
    unitary = np.asarray(qp.matrix(operation))
    adjoint = np.asarray(qp.matrix(operation.adjoint()))
    np.testing.assert_allclose(adjoint @ unitary, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rotation_sparse_dense_and_state_action_agree_s7_6():
    theta = 0.731
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    for gate in (RX, RY, RZ):
        dense = np.asarray(gate.compute_matrix(theta), dtype=complex)
        sparse = gate.compute_sparse_matrix(theta, format='csc')
        assert sparse.getformat() == 'csc'
        np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sparse @ psi, dense @ psi, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(dense.conj().T @ dense, np.eye(2), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(dense), 1.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_primitive_rotation_decomposition_contract_is_undefined_s7_7():
    for gate in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            gate.compute_decomposition(0.731, wires=0)
