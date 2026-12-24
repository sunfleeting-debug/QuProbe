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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, Rot, PhaseShift, U1, U2, U3
import scipy as sp

def _rx_matrix(theta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_matrix(theta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_matrix(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _rot_matrix(phi, theta, omega):
    return _rz_matrix(phi) @ _ry_matrix(theta) @ _rz_matrix(omega)

def _u2_matrix(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_matrix(theta, phi, delta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_r2_rx_compute_matrix_complex_phase_nonzero_imaginary_s5_1():
    """L144: c = (1+0j)*c — the complex multiplication must yield nonzero Im part
    when theta is not a multiple of pi."""
    theta = np.pi / 3
    result = RX.compute_matrix(theta)
    expected = _rx_matrix(theta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert abs(result[0, 1].imag) > 0.4, f'Expected nonzero Im, got {result[0, 1].imag}'
    assert abs(result[1, 0].imag) > 0.4, f'Expected nonzero Im, got {result[1, 0].imag}'

def test_qsc_r2_rx_compute_matrix_fractional_angle_imaginary_parts_s5_2():
    """Verify exact complex entries for theta=pi/5 to ensure imaginary coverage."""
    theta = np.pi / 5
    result = RX.compute_matrix(theta)
    expected = _rx_matrix(theta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert abs(result[0, 1].real) < 1e-12
    assert abs(result[0, 1].imag) > 0.1

def test_qsc_r2_rx_compute_matrix_batched_complex_s5_3():
    """Batched theta values including non-trivial angles exercise the complex multiplication path."""
    thetas = np.array([np.pi / 7, np.pi / 3, 2 * np.pi / 5])
    result = RX.compute_matrix(thetas)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(result[i], _rx_matrix(t), rtol=1e-06, atol=1e-07)
        assert abs(result[i, 0, 1].imag) > 1e-06

def test_qsc_r2_ry_compute_matrix_complex_phase_nonzero_s5_4():
    """L348-349: c,s get (1+0j)* multiplied — verify complex matrix is correct
    for a non-trivial angle with nonzero c and s values."""
    theta = np.pi / 4
    result = RY.compute_matrix(theta)
    expected = _ry_matrix(theta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    assert abs(c) > 0.1 and abs(s) > 0.1
    assert result.dtype == complex or np.issubdtype(result.dtype, np.complexfloating)

def test_qsc_r2_ry_compute_matrix_pi_over_3_s5_5():
    """Non-trivial angle pi/3 — c and s are both non-trivial, ensuring
    the (1+0j)*c and (1+0j)*s lines run with meaningful values."""
    theta = np.pi / 3
    result = RY.compute_matrix(theta)
    expected = _ry_matrix(theta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    c_exp = np.cos(np.pi / 6)
    s_exp = np.sin(np.pi / 6)
    np.testing.assert_allclose(result[0, 0].real, c_exp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[1, 0].real, s_exp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[0, 1].real, -s_exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_compute_matrix_batched_s5_6():
    """Batched RY matrix with non-trivial angles."""
    thetas = np.array([np.pi / 6, np.pi / 3, 3 * np.pi / 4])
    result = RY.compute_matrix(thetas)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(result[i], _ry_matrix(t), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_compute_matrix_nonzero_phase_s5_7():
    """L1445: exp(1j*phi) and exp(1j*(phi+delta)) must have nonzero imaginary parts."""
    phi = np.pi / 3
    delta = np.pi / 4
    result = U2.compute_matrix(phi, delta)
    expected = _u2_matrix(phi, delta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert abs(np.exp(1j * phi).imag) > 0.4
    assert abs(np.exp(1j * (phi + delta)).imag) > 0.1
    assert abs(result[1, 0].imag) > 0.1
    assert abs(result[1, 1].imag) > 0.1

def test_qsc_r2_u2_compute_matrix_all_entries_quantitative_s5_8():
    """Verify every matrix entry of U2 against reference for incommensurate angles."""
    phi = 0.37 * np.pi
    delta = 0.73 * np.pi
    result = U2.compute_matrix(phi, delta)
    expected = _u2_matrix(phi, delta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    prod = result @ result.conj().T
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_compute_matrix_unitary_and_imaginary_nonzero_s5_9():
    """Different incommensurate phi, delta — confirm unitarity and nonzero Im entries."""
    phi = np.pi / 7
    delta = 3 * np.pi / 5
    result = U2.compute_matrix(phi, delta)
    expected = _u2_matrix(phi, delta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-06, atol=1e-06)
    assert abs(result[1, 0].imag) > 0.0001
    assert abs(result[1, 1].imag) > 0.0001

def test_qsc_r2_rx_compute_sparse_matrix_nontrivial_angle_s5_10():
    """L152-153: sparse matrix construction path with complex off-diagonal entries."""
    theta = np.pi / 3
    sparse = RX.compute_sparse_matrix(theta)
    dense = sparse.toarray()
    expected = _rx_matrix(theta)
    np.testing.assert_allclose(dense, expected, rtol=1e-06, atol=1e-07)
    assert abs(dense[0, 1].imag) > 0.4
    assert abs(dense[1, 0].imag) > 0.4

def test_qsc_r2_rx_compute_sparse_matrix_format_csc_s5_11():
    """Sparse matrix in csc format, non-trivial theta."""
    theta = 2 * np.pi / 5
    sparse = RX.compute_sparse_matrix(theta, format='csc')
    assert sparse.format == 'csc'
    dense = sparse.toarray()
    expected = _rx_matrix(theta)
    np.testing.assert_allclose(dense, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rx_sparse_dense_consistency_s5_12():
    """Dense and sparse RX matrices agree on the same non-trivial theta (O4 cross-path)."""
    theta = np.pi / 5
    dense = RX.compute_matrix(theta)
    sparse_dense = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse_dense, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_compute_matrix_nontrivial_angle_s5_13():
    """L554: exp(-0.5j*theta) path — verify exact complex diagonal entries."""
    theta = np.pi / 4
    result = RZ.compute_matrix(theta)
    expected = _rz_matrix(theta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert abs(result[0, 0].imag) > 0.1
    assert abs(result[1, 1].imag) > 0.1

def test_qsc_r2_rz_compute_matrix_phase_values_s5_14():
    """RZ(pi/3) diagonal entries equal exp(-i*pi/6) and exp(i*pi/6)."""
    theta = np.pi / 3
    result = RZ.compute_matrix(theta)
    np.testing.assert_allclose(result[0, 0], np.exp(-1j * np.pi / 6), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[1, 1], np.exp(1j * np.pi / 6), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[0, 1], 0.0, atol=1e-10)
    np.testing.assert_allclose(result[1, 0], 0.0, atol=1e-10)

def test_qsc_r2_rz_compute_sparse_matrix_nontrivial_s5_15():
    """L571: np.exp(-1j*theta/2) and np.exp(1j*theta/2) must be nonzero imaginary."""
    theta = np.pi / 4
    sparse = RZ.compute_sparse_matrix(theta)
    dense = sparse.toarray()
    expected = _rz_matrix(theta)
    np.testing.assert_allclose(dense, expected, rtol=1e-06, atol=1e-07)
    assert abs(dense[0, 0].imag) > 0.1
    assert abs(dense[1, 1].imag) > 0.1

def test_qsc_r2_rz_sparse_dense_consistency_s5_16():
    """O4 cross-path: sparse and dense RZ agree for non-trivial theta."""
    theta = 2 * np.pi / 7
    dense = RZ.compute_matrix(theta)
    sparse_dense = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse_dense, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_sparse_format_lil_s5_17():
    """Sparse RZ in lil format, non-trivial theta."""
    theta = np.pi / 6
    sparse = RZ.compute_sparse_matrix(theta, format='lil')
    assert sparse.format == 'lil'
    dense = sparse.toarray()
    np.testing.assert_allclose(dense, _rz_matrix(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_rx_decomp_multi_control_executes_s5_18():
    """L254, L259: H gates in multi-control RX decomposition path.
    Use 2 control wires so len(control_wires) > 1."""
    theta = np.pi / 3
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def circuit_rx():
        qp.X(wires=0)
        qp.X(wires=1)
        qp.ctrl(qp.RX, control=[0, 1])(theta, wires=2)
        return qp.state()
    state = circuit_rx()
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.zeros(8, dtype=complex)
    expected[6] = c
    expected[7] = -1j * s
    np.testing.assert_allclose(np.abs(state), np.abs(expected), atol=1e-06)
    ratio = state[7] / state[6]
    np.testing.assert_allclose(ratio, -1j * np.tan(theta / 2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_rx_decomp_multi_control_unitary_s5_19():
    """Verify multi-controlled RX gate matrix is correct for 2-control wires."""
    theta = np.pi / 5
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def circuit_identity():
        qp.X(wires=0)
        qp.X(wires=1)
        qp.ctrl(qp.RX, control=[0, 1])(theta, wires=2)
        qp.ctrl(qp.RX, control=[0, 1])(-theta, wires=2)
        qp.X(wires=0)
        qp.X(wires=1)
        return qp.state()
    state = circuit_identity()
    expected = np.zeros(8, dtype=complex)
    expected[0] = 1.0
    np.testing.assert_allclose(state, expected, atol=1e-06)

def test_qsc_r2_ry_to_rx_cliff_executes_s5_20():
    """L409: qp.change_op_basis(qp.adjoint(qp.S(...)), RX, S) — verify this decomp
    produces the same unitary as RY directly.

    The decomposition queues adjoint(S), then RX(phi), then S, so the total
    circuit unitary is S @ RX(phi) @ S^dagger, which must equal RY(phi).
    """
    phi = np.pi / 3
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit_ry():
        qp.RY(phi, wires=0)
        return qp.state()

    @qp.qnode(dev)
    def circuit_decomp():
        qp.adjoint(qp.S)(wires=0)
        qp.RX(phi, wires=0)
        qp.S(wires=0)
        return qp.state()
    state_ry = circuit_ry()
    state_decomp = circuit_decomp()
    np.testing.assert_allclose(state_ry, state_decomp, atol=1e-06)

def test_qsc_r2_ry_to_rx_cliff_matrix_equivalence_s5_21():
    """Matrix proof: S @ RX(phi) @ S^dagger = RY(phi).

    S X S^dagger = Y, so conjugating exp(-i phi X / 2) by S yields
    exp(-i phi Y / 2) = RY(phi).
    """
    phi = np.pi / 4
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    Sdagger = S.conj().T
    rx = _rx_matrix(phi)
    ry = _ry_matrix(phi)
    result = S @ rx @ Sdagger
    np.testing.assert_allclose(result, ry, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_to_rz_cliff_executes_s5_22():
    """L431: total unitary (S @ H) @ RZ(phi) @ (H @ S^dagger) must equal RY(phi).

    The decomposition's before-op is H @ adjoint(S) (matrix H @ S^dagger) and
    after-op is S @ H (matrix S @ H). To realize the matrix product
    S H RZ H S^dagger on the state, the gates must be queued so that the
    applied matrix sequence is: S^dagger first, then H, then RZ, then H,
    then S last.
    """
    phi = np.pi / 3
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit_ry():
        qp.RY(phi, wires=0)
        return qp.state()

    @qp.qnode(dev)
    def circuit_decomp():
        qp.adjoint(qp.S)(wires=0)
        qp.Hadamard(wires=0)
        qp.RZ(phi, wires=0)
        qp.Hadamard(wires=0)
        qp.S(wires=0)
        return qp.state()
    state_ry = circuit_ry()
    state_decomp = circuit_decomp()
    np.testing.assert_allclose(state_ry, state_decomp, atol=1e-06)

def test_qsc_r2_ry_to_rz_cliff_matrix_equivalence_s5_23():
    """Matrix proof: (S @ H) @ RZ(phi) @ (H @ S^dagger) = RY(phi).

    H Z H = X, so H RZ H = RX(phi); then S RX(phi) S^dagger = RY(phi).
    """
    phi = np.pi / 5
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    Sdagger = S.conj().T
    rz = _rz_matrix(phi)
    ry = _ry_matrix(phi)
    result = S @ H @ rz @ (H @ Sdagger)
    np.testing.assert_allclose(result, ry, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rot_compute_matrix_exact_entries_s5_24():
    """Verify every entry of Rot matrix against explicit formula."""
    phi, theta, omega = (np.pi / 4, np.pi / 3, np.pi / 6)
    result = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_rot_compute_matrix_all_imaginary_nonzero_s5_25():
    """Rot entries have nontrivial imaginary parts for generic angles."""
    phi, theta, omega = (np.pi / 7, np.pi / 5, np.pi / 3)
    result = Rot.compute_matrix(phi, theta, omega)
    assert abs(result[0, 0].imag) > 0.0001
    assert abs(result[1, 1].imag) > 0.0001

def test_qsc_r2_rot_compute_matrix_unitary_s5_26():
    """Rot matrix is unitary for arbitrary parameters."""
    phi, theta, omega = (1.23, 0.57, 2.34)
    result = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-06, atol=1e-06)
    np.testing.assert_allclose(result.conj().T @ result, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_rot_simplify_to_rx_s5_27():
    """Rot(pi/2, p1, 7pi/2) simplifies to RX(p1)."""
    p1 = np.pi / 3
    rot = Rot(np.pi / 2, p1, 7 * np.pi / 2, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], p1, atol=1e-10)

def test_qsc_r2_rot_simplify_to_ry_s5_28():
    """Rot(0, p1, 0) simplifies to RY(p1)."""
    p1 = np.pi / 4
    rot = Rot(0.0, p1, 0.0, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], p1, atol=1e-10)

def test_qsc_r2_rot_simplify_to_rz_s5_29():
    """Rot(p0, 0, p2) simplifies to RZ((p0+p2) % 4pi)."""
    p0, p2 = (np.pi / 4, np.pi / 3)
    rot = Rot(p0, 0.0, p2, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, RZ)
    np.testing.assert_allclose(simplified.data[0], (p0 + p2) % (4 * np.pi), atol=1e-10)

def test_qsc_r2_rot_simplify_to_hadamard_s5_30():
    """Rot(pi, pi/2, 0) simplifies to Hadamard."""
    rot = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = rot.simplify()
    from pennylane.ops.qubit.non_parametric_ops import Hadamard
    assert isinstance(simplified, Hadamard)

def test_qsc_r2_rot_simplify_to_identity_s5_31():
    """Rot(0, 0, 0) simplifies to Identity."""
    rot = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = rot.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_rot_adjoint_round_trip_s5_32():
    """Rot @ Rot.adjoint = Identity as matrices."""
    phi, theta, omega = (0.37, np.pi / 3, 0.73)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    M = Rot.compute_matrix(phi, theta, omega)
    M_adj = Rot.compute_matrix(*adj.data)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_u3_compute_matrix_nontrivial_s5_33():
    """Lines 1620-1644: execute U3.compute_matrix with incommensurate angles."""
    theta, phi, delta = (np.pi / 3, np.pi / 4, np.pi / 5)
    result = U3.compute_matrix(theta, phi, delta)
    expected = _u3_matrix(theta, phi, delta)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_compute_matrix_exact_entries_s5_34():
    """Verify exact complex entries of U3 matrix."""
    theta, phi, delta = (0.37, 0.73, 1.21)
    result = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    np.testing.assert_allclose(result[0, 0], c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[0, 1], -s * np.exp(1j * delta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[1, 0], s * np.exp(1j * phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result[1, 1], c * np.exp(1j * (phi + delta)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_compute_matrix_unitary_s5_35():
    """U3 matrix is unitary for arbitrary angles."""
    theta, phi, delta = (1.1, 0.5, 2.3)
    result = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_u3_compute_matrix_imaginary_nonzero_s5_36():
    """U3 matrix entries have nonzero imaginary parts for generic angles."""
    theta, phi, delta = (np.pi / 7, np.pi / 5, 3 * np.pi / 7)
    result = U3.compute_matrix(theta, phi, delta)
    assert abs(result[1, 0].imag) > 0.0001
    assert abs(result[0, 1].imag) > 0.0001
    assert abs(result[1, 1].imag) > 0.0001

def test_qsc_r2_u3_compute_matrix_batched_s5_37():
    """Batched U3.compute_matrix exercises the ones_like broadcasting path (L1635-1637)."""
    thetas = np.array([0.2, 0.7, 1.3])
    phis = np.array([0.3, 0.8, 1.4])
    deltas = np.array([0.4, 0.9, 1.5])
    result = U3.compute_matrix(thetas, phis, deltas)
    assert result.shape == (3, 2, 2)
    for i in range(3):
        np.testing.assert_allclose(result[i], _u3_matrix(thetas[i], phis[i], deltas[i]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_simplify_to_identity_s5_38():
    """U3(0, 0, 0) simplifies to Identity."""
    op = qp.U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_u3_simplify_to_phaseshift_s5_39():
    """U3(0, phi, 0) with nonzero phi simplifies to PhaseShift(phi)."""
    phi = np.pi / 4
    op = qp.U3(0.0, phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], phi, atol=1e-10)

def test_qsc_r2_u3_simplify_to_rx_s5_40():
    """U3(theta, 3pi/2, pi/2) simplifies to RX(theta)."""
    theta = np.pi / 3
    op = qp.U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), atol=1e-10)

def test_qsc_r2_u3_simplify_to_ry_s5_41():
    """U3(theta, 0, 0) with nonzero theta simplifies to RY(theta)."""
    theta = np.pi / 5
    op = qp.U3(theta, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], theta % (4 * np.pi), atol=1e-10)

def test_qsc_r2_u3_simplify_generic_returns_u3_s5_42():
    """U3 with generic angles that don't match any special case returns U3."""
    op = qp.U3(0.37, 0.73, 1.21, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.U3)

def test_qsc_r2_u3_simplify_modular_reduction_s5_43():
    """U3(0+4pi, 0, 0) reduces to Identity after modular arithmetic."""
    op = qp.U3(4 * np.pi, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_u3_simplify_phaseshift_modular_s5_44():
    """U3(0, 2pi+phi, 0) correctly reduces phi before returning PhaseShift."""
    phi = np.pi / 6
    op = qp.U3(0.0, 2 * np.pi + phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], phi, atol=1e-10)

def test_qsc_r2_rx_sparse_vs_dense_crosspath_multiple_angles_s5_45():
    """O4: dense and sparse RX matrices agree for several non-trivial angles."""
    for theta in [np.pi / 6, np.pi / 4, 2 * np.pi / 3, 1.23]:
        dense = RX.compute_matrix(theta)
        sparse = RX.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-07, err_msg=f'Mismatch at theta={theta}')

def test_qsc_r2_ry_sparse_vs_dense_crosspath_s5_46():
    """O4: dense and sparse RY matrices agree for non-trivial angles."""
    for theta in [np.pi / 5, np.pi / 3, 0.77, 1.54]:
        dense = RY.compute_matrix(theta)
        sparse = RY.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-07, err_msg=f'Mismatch at theta={theta}')

def test_qsc_r2_rz_sparse_vs_dense_crosspath_s5_47():
    """O4: dense and sparse RZ matrices agree for non-trivial angles."""
    for theta in [np.pi / 8, np.pi / 3, 1.1, 2.3]:
        dense = RZ.compute_matrix(theta)
        sparse = RZ.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-07, err_msg=f'Mismatch at theta={theta}')

def test_qsc_r2_rx_adjoint_round_trip_s5_48():
    """RX @ RX(-theta) = Identity."""
    theta = np.pi / 3
    M = RX.compute_matrix(theta)
    M_adj = RX.compute_matrix(-theta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_ry_adjoint_round_trip_s5_49():
    """RY @ RY(-theta) = Identity."""
    theta = np.pi / 5
    M = RY.compute_matrix(theta)
    M_adj = RY.compute_matrix(-theta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_rz_adjoint_round_trip_s5_50():
    """RZ @ RZ(-theta) = Identity."""
    theta = 2 * np.pi / 7
    M = RZ.compute_matrix(theta)
    M_adj = RZ.compute_matrix(-theta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_u3_adjoint_round_trip_matrix_s5_51():
    """U3 adjoint parameters produce conjugate-transpose matrix."""
    theta, phi, delta = (np.pi / 4, np.pi / 3, np.pi / 6)
    op = qp.U3(theta, phi, delta, wires=0)
    adj_op = op.adjoint()
    M = U3.compute_matrix(theta, phi, delta)
    M_adj = U3.compute_matrix(*adj_op.data)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-06, atol=1e-06)

def test_qsc_r2_rx_action_on_plus_state_s5_52():
    """RX(pi/2)|+> verified quantitatively."""
    theta = np.pi / 2
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    result = RX.compute_matrix(theta) @ plus
    expected = _rx_matrix(theta) @ plus
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-10)

def test_qsc_r2_ry_action_on_plus_i_state_s5_53():
    """RY(pi/3)|+i> verified quantitatively."""
    theta = np.pi / 3
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    result = RY.compute_matrix(theta) @ plus_i
    expected = _ry_matrix(theta) @ plus_i
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-10)

def test_qsc_r2_rz_action_on_plus_state_s5_54():
    """RZ(pi/4)|+> gives expected state with nonzero imaginary parts."""
    theta = np.pi / 4
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    result = RZ.compute_matrix(theta) @ plus
    expected = _rz_matrix(theta) @ plus
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert abs(result[0].imag) > 0.1
    assert abs(result[1].imag) > 0.1

def test_qsc_r2_u2_action_on_zero_state_s5_55():
    """U2|0> matches analytical formula."""
    phi, delta = (np.pi / 3, np.pi / 4)
    zero = np.array([1, 0], dtype=complex)
    result = U2.compute_matrix(phi, delta) @ zero
    expected = np.array([1, np.exp(1j * phi)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_action_on_zero_state_s5_56():
    """U3|0> = [cos(theta/2), sin(theta/2)*exp(i*phi)]."""
    theta, phi, delta = (np.pi / 3, np.pi / 4, np.pi / 5)
    zero = np.array([1, 0], dtype=complex)
    result = U3.compute_matrix(theta, phi, delta) @ zero
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([c, s * np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rx_ry_noncommuting_s5_57():
    """RX and RY do not commute for non-trivial angles (I5)."""
    theta = np.pi / 4
    rx = _rx_matrix(theta)
    ry = _ry_matrix(theta)
    commutator = rx @ ry - ry @ rx
    assert np.linalg.norm(commutator) > 1e-06

def test_qsc_r2_rot_asymmetric_under_parameter_swap_s5_58():
    """Rot(phi, theta, omega) != Rot(omega, theta, phi) for generic parameters (I5)."""
    phi, theta, omega = (0.37, np.pi / 3, 0.73)
    m1 = Rot.compute_matrix(phi, theta, omega)
    m2 = Rot.compute_matrix(omega, theta, phi)
    assert not np.allclose(m1, m2, atol=1e-08)

def test_qsc_r2_u3_asymmetric_under_phi_delta_swap_s5_59():
    """U3(theta, phi, delta) != U3(theta, delta, phi) for generic angles (I5)."""
    theta, phi, delta = (np.pi / 3, np.pi / 4, np.pi / 5)
    m1 = U3.compute_matrix(theta, phi, delta)
    m2 = U3.compute_matrix(theta, delta, phi)
    assert not np.allclose(m1, m2, atol=1e-08)

def test_qsc_r2_rx_complex_statevector_action_s5_60():
    """Apply RX to I1-type complex statevector and verify norm + exact output (O1)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = np.pi / 4
    result = RX.compute_matrix(theta) @ psi
    expected = _rx_matrix(theta) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-10)
    assert abs(result[0].imag) > 1e-06 or abs(result[1].imag) > 1e-06

def test_qsc_r2_u3_complex_statevector_action_s5_61():
    """Apply U3 to I1-type complex statevector and verify exact output (O1)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta, phi, delta = (np.pi / 5, np.pi / 4, np.pi / 3)
    result = U3.compute_matrix(theta, phi, delta) @ psi
    expected = _u3_matrix(theta, phi, delta) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-10)

def test_qsc_r2_rz_eigvals_match_matrix_spectrum_s5_62():
    """RZ eigvals from compute_eigvals match eigenvalues of compute_matrix."""
    theta = np.pi / 3
    eigvals = RZ.compute_eigvals(theta)
    M = RZ.compute_matrix(theta)
    spectrum = np.linalg.eigvals(M)
    eigvals_sorted = np.sort_complex(eigvals)
    spectrum_sorted = np.sort_complex(spectrum)
    np.testing.assert_allclose(eigvals_sorted, spectrum_sorted, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_eigvals_nonzero_imaginary_s5_63():
    """RZ eigenvalues have nonzero imaginary parts for non-trivial theta."""
    theta = np.pi / 4
    eigvals = RZ.compute_eigvals(theta)
    assert abs(eigvals[0].imag) > 0.1
    assert abs(eigvals[1].imag) > 0.1
    np.testing.assert_allclose(eigvals[0], np.conj(eigvals[1]), atol=1e-10)
