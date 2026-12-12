import warnings

import numpy as np
import pytest

import cirq
from cirq.qis import measures
from cirq.qis.states import quantum_state

# scipy emits LinAlgWarning for singular density matrices; these are expected
# in tests that intentionally use rank-deficient states.
pytestmark = pytest.mark.filterwarnings("ignore::scipy.linalg.LinAlgWarning")


# ---------------------------------------------------------------------------
# fidelity: two ints
# ---------------------------------------------------------------------------
def test_fidelity_two_ints():
    assert measures.fidelity(0, 0) == 1.0
    assert measures.fidelity(0, 1) == 0.0
    assert measures.fidelity(3, 3) == 1.0
    assert measures.fidelity(2, 5) == 0.0


def test_fidelity_two_ints_validation():
    with pytest.raises(ValueError, match='non-negative'):
        measures.fidelity(-1, 0)
    with pytest.raises(ValueError, match='non-negative'):
        measures.fidelity(0, -2)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 0, qid_shape=(2, 2))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(0, 4, qid_shape=(2, 2))


def test_fidelity_two_ints_no_validate():
    # With validate=False, out-of-range ints are allowed.
    assert measures.fidelity(5, 5, qid_shape=(2,), validate=False) == 1.0
    assert measures.fidelity(-1, -1, validate=False) == 1.0
    assert measures.fidelity(-1, 0, validate=False) == 0.0


def test_fidelity_two_ints_qid_shape_boundary():
    # Largest valid state for qid_shape (2, 2) is 3.
    assert measures.fidelity(3, 3, qid_shape=(2, 2)) == 1.0


# ---------------------------------------------------------------------------
# fidelity: product states
# ---------------------------------------------------------------------------
def test_fidelity_product_states():
    q0, q1 = cirq.LineQubit.range(2)
    ps1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    ps2 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures.fidelity(ps1, ps2) == pytest.approx(1.0)
    ps3 = cirq.ProductState({q0: cirq.KET_ONE, q1: cirq.KET_ZERO})
    assert measures.fidelity(ps1, ps3) == pytest.approx(0.0)


def test_fidelity_product_states_partial_overlap():
    q0 = cirq.LineQubit(0)
    ps1 = cirq.ProductState({q0: cirq.KET_ZERO})
    ps2 = cirq.ProductState({q0: cirq.KET_PLUS})
    # |<0|+>|^2 = 1/2
    assert measures.fidelity(ps1, ps2) == pytest.approx(0.5)


def test_fidelity_product_states_mismatched_qubits():
    q0, q1 = cirq.LineQubit.range(2)
    ps1 = cirq.ProductState({q0: cirq.KET_ZERO})
    ps2 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(ps1, ps2)


def test_fidelity_product_states_qid_shape_validation():
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures.fidelity(ps, ps, qid_shape=(3,))


def test_fidelity_product_states_qid_shape_ok():
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.KET_ZERO})
    assert measures.fidelity(ps, ps, qid_shape=(2,)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fidelity: numpy arrays
# ---------------------------------------------------------------------------
def test_fidelity_state_vectors():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 0], dtype=complex)
    assert measures.fidelity(a, b) == pytest.approx(1.0)
    c = np.array([0, 1], dtype=complex)
    assert measures.fidelity(a, c) == pytest.approx(0.0)
    d = np.array([1, 1], dtype=complex) / np.sqrt(2)
    assert measures.fidelity(a, d) == pytest.approx(0.5)


def test_fidelity_state_vector_global_phase():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1j, 0], dtype=complex)
    assert measures.fidelity(a, b) == pytest.approx(1.0)


def test_fidelity_density_matrices():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    sigma = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert measures.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(0.5)
    assert measures.fidelity(sigma, rho, qid_shape=(2,)) == pytest.approx(0.5)


def test_fidelity_density_matrix_maximally_mixed():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    mixed = np.eye(2, dtype=complex) / 2
    assert measures.fidelity(rho, mixed, qid_shape=(2,)) == pytest.approx(0.5)


def test_fidelity_vector_density_matrix_mixed():
    vec = np.array([1, 0], dtype=complex)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert measures.fidelity(vec, rho, qid_shape=(2,)) == pytest.approx(0.5)
    assert measures.fidelity(rho, vec, qid_shape=(2,)) == pytest.approx(0.5)


def test_fidelity_ambiguous_qid_shape():
    a = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(a, a)


def test_fidelity_mismatched_dimensions():
    a = np.array([1, 0, 0], dtype=complex)
    b = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(a, b)


def test_fidelity_invalid_dimension_for_qid_shape():
    a = np.array([1, 0, 0], dtype=complex)
    b = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(a, b, qid_shape=(2,))


def test_fidelity_infer_failure():
    class Foo:
        pass

    with pytest.raises(ValueError, match='Failed to infer'):
        measures.fidelity(Foo(), Foo())


def test_fidelity_state_tensor():
    # 2x2 state tensor for two qubits.
    tensor = np.zeros((2, 2), dtype=complex)
    tensor[0, 0] = 1.0
    vec = np.array([1, 0, 0, 0], dtype=complex)
    assert measures.fidelity(tensor, vec, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_fidelity_state_tensor_vs_density_matrix():
    # state1 is a 2x2 state tensor, state2 is a 4x4 density matrix.
    tensor = np.zeros((2, 2), dtype=complex)
    tensor[0, 0] = 1.0
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    assert measures.fidelity(tensor, rho) == pytest.approx(1.0)
    assert measures.fidelity(rho, tensor) == pytest.approx(1.0)


def test_fidelity_no_validate_skips_checks():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 0], dtype=complex)
    assert measures.fidelity(a, b, validate=False) == pytest.approx(1.0)


def test_fidelity_quantum_state_objects():
    qs1 = quantum_state(np.array([1, 0], dtype=complex))
    qs2 = quantum_state(np.array([1, 0], dtype=complex))
    assert measures.fidelity(qs1, qs2) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# von_neumann_entropy
# ---------------------------------------------------------------------------
def test_von_neumann_entropy_pure_state():
    a = np.array([1, 0], dtype=complex)
    assert measures.von_neumann_entropy(a) == pytest.approx(0.0)


def test_von_neumann_entropy_maximally_mixed():
    rho = np.eye(2, dtype=complex) / 2
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)


def test_von_neumann_entropy_density_matrix():
    rho = np.diag([0.5, 0.5]).astype(complex)
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)


def test_von_neumann_entropy_quantum_state_vector():
    qs = quantum_state(np.array([1, 0], dtype=complex))
    assert measures.von_neumann_entropy(qs) == pytest.approx(0.0)


def test_von_neumann_entropy_quantum_state_density_matrix():
    qs = quantum_state(np.eye(2, dtype=complex) / 2, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == pytest.approx(1.0)


def test_von_neumann_entropy_qid_shape():
    rho = np.eye(4, dtype=complex) / 4
    assert measures.von_neumann_entropy(rho, qid_shape=(4,)) == pytest.approx(2.0)


def test_von_neumann_entropy_invalid_density_matrix():
    rho = np.array([[2, 0], [0, -1]], dtype=complex)
    with pytest.raises(ValueError):
        measures.von_neumann_entropy(rho)


def test_von_neumann_entropy_no_validate():
    rho = np.array([[2, 0], [0, -1]], dtype=complex)
    # With validate=False, no error is raised.
    val = measures.von_neumann_entropy(rho, validate=False)
    assert np.isfinite(val)


def test_von_neumann_entropy_product_state():
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.KET_ZERO})
    assert measures.von_neumann_entropy(ps) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# entanglement_fidelity
# ---------------------------------------------------------------------------
def test_entanglement_fidelity_identity():
    q = cirq.LineQubit.range(1)
    op = cirq.IdentityGate(1).on(*q)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)


def test_entanglement_fidelity_depolarizing_zero():
    q = cirq.LineQubit.range(1)
    op = cirq.depolarize(0.0).on(q[0])
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)


def test_entanglement_fidelity_depolarizing_full():
    q = cirq.LineQubit.range(1)
    op = cirq.depolarize(1.0).on(q[0])
    # Fully depolarizing channel: entanglement fidelity = 0.
    assert measures.entanglement_fidelity(op) == pytest.approx(0.0)


def test_entanglement_fidelity_depolarizing_linear():
    q = cirq.LineQubit(0)
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        op = cirq.depolarize(p).on(q)
        assert measures.entanglement_fidelity(op) == pytest.approx(1.0 - p)


def test_entanglement_fidelity_two_qubit_identity():
    q = cirq.LineQubit.range(2)
    op = cirq.IdentityGate(2).on(*q)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)


def test_entanglement_fidelity_bit_flip():
    q = cirq.LineQubit.range(1)
    op = cirq.bit_flip(0.0).on(q[0])
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------
def test_sqrt_positive_semidefinite_matrix():
    mat = np.array([[4.0, 0.0], [0.0, 9.0]])
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    assert np.allclose(root @ root, mat)


def test_validate_int_state_ok():
    measures._validate_int_state(0, None)
    measures._validate_int_state(3, (2, 2))


def test_validate_int_state_negative():
    with pytest.raises(ValueError, match='non-negative'):
        measures._validate_int_state(-1, None)


def test_validate_int_state_too_large():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))


def test_validate_product_state_ok():
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.KET_ZERO})
    measures._validate_product_state(ps, (2,))
    measures._validate_product_state(ps, None)


def test_validate_product_state_bad_shape():
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures._validate_product_state(ps, (3,))


# ---------------------------------------------------------------------------
# Additional edge cases / refinement
# ---------------------------------------------------------------------------
def test_fidelity_state_tensor_vs_vector_prod_match():
    tensor = np.zeros((2, 2), dtype=complex)
    tensor[0, 0] = 1.0
    vec = np.array([1, 0, 0, 0], dtype=complex)
    assert measures.fidelity(tensor, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, tensor) == pytest.approx(1.0)


def test_fidelity_square_matrix_vs_vector_no_validate():
    mat = np.eye(2, dtype=complex)
    vec = np.array([1, 0], dtype=complex)
    # With validate=False the square matrix is treated as a state tensor.
    assert measures.fidelity(mat, vec, validate=False) == pytest.approx(1.0)


def test_fidelity_three_dimensional_tensor():
    tensor = np.zeros((2, 2, 2), dtype=complex)
    tensor[0, 0, 0] = 1.0
    vec = np.zeros(8, dtype=complex)
    vec[0] = 1.0
    assert measures.fidelity(tensor, vec, qid_shape=(2, 2, 2)) == pytest.approx(1.0)


def test_fidelity_orthogonal_density_matrices():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    sigma = np.array([[0, 0], [0, 1]], dtype=complex)
    assert measures.fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(0.0)


def test_fidelity_symmetry():
    a = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    b = np.array([1, -1j], dtype=complex) / np.sqrt(2)
    assert measures.fidelity(a, b) == pytest.approx(measures.fidelity(b, a))


def test_fidelity_self_is_one():
    a = np.array([1, 1j, 0], dtype=complex) / np.sqrt(2)
    assert measures.fidelity(a, a) == pytest.approx(1.0)


def test_fidelity_returns_float():
    a = np.array([1, 0], dtype=complex)
    result = measures.fidelity(a, a)
    assert isinstance(result, float)


def test_fidelity_int_returns_float():
    assert isinstance(measures.fidelity(0, 0), float)


def test_von_neumann_entropy_returns_float():
    rho = np.eye(2, dtype=complex) / 2
    assert isinstance(measures.von_neumann_entropy(rho), float)


def test_von_neumann_entropy_three_level():
    rho = np.eye(3, dtype=complex) / 3
    assert measures.von_neumann_entropy(rho) == pytest.approx(np.log2(3))


def test_von_neumann_entropy_non_square_matrix():
    # Non-square 2D array is treated as a state tensor (pure state).
    tensor = np.zeros((2, 2), dtype=complex)
    tensor[0, 0] = 1.0
    assert measures.von_neumann_entropy(tensor) == pytest.approx(0.0)


def test_von_neumann_entropy_mixed_density_matrix():
    rho = np.diag([0.25, 0.75]).astype(complex)
    expected = -0.25 * np.log2(0.25) - 0.75 * np.log2(0.75)
    assert measures.von_neumann_entropy(rho) == pytest.approx(expected)


def test_entanglement_fidelity_returns_float():
    q = cirq.LineQubit(0)
    op = cirq.IdentityGate(1).on(q)
    assert isinstance(measures.entanglement_fidelity(op), float)


def test_entanglement_fidelity_amplitude_damping():
    q = cirq.LineQubit(0)
    op = cirq.amplitude_damp(0.0).on(q)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)


def test_entanglement_fidelity_phase_damping():
    q = cirq.LineQubit(0)
    op = cirq.phase_damp(0.0).on(q)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)


def test_entanglement_fidelity_range():
    q = cirq.LineQubit(0)
    for p in np.linspace(0.0, 1.0, 5):
        op = cirq.depolarize(float(p)).on(q)
        f = measures.entanglement_fidelity(op)
        assert 0.0 <= f <= 1.0


def test_sqrt_positive_semidefinite_matrix_rank_deficient():
    mat = np.array([[1.0, 1.0], [1.0, 1.0]])
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    assert np.allclose(root @ root, mat, atol=1e-6)


def test_sqrt_positive_semidefinite_matrix_identity():
    mat = np.eye(3)
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    assert np.allclose(root, np.eye(3))


def test_validate_int_state_zero_shape():
    # qid_shape with a single element.
    measures._validate_int_state(1, (2,))
    with pytest.raises(ValueError):
        measures._validate_int_state(2, (2,))


def test_validate_product_state_two_qubits():
    q0, q1 = cirq.LineQubit.range(2)
    ps = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    measures._validate_product_state(ps, (2, 2))
    with pytest.raises(ValueError):
        measures._validate_product_state(ps, (2,))
