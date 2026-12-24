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
