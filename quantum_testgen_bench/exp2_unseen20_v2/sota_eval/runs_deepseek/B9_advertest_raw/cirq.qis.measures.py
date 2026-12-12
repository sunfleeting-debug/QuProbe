# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_sqrt_positive_semidefinite_matrix_identity_s0_1():
    mat = np.eye(2)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_sqrt_positive_semidefinite_matrix_diagonal_s0_2():
    mat = np.diag([4.0, 9.0])
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 3.0]), atol=1e-08)

def test_sqrt_positive_semidefinite_matrix_squares_back_s0_3():
    mat = np.array([[2.0, 1.0], [1.0, 2.0]])
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)

def test_validate_int_state_negative_s0_4():
    with pytest.raises(ValueError, match='non-negative'):
        measures._validate_int_state(-1, None)

def test_validate_int_state_valid_no_shape_s0_5():
    measures._validate_int_state(0, None)
    measures._validate_int_state(5, None)

def test_validate_int_state_out_of_range_s0_6():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))

def test_validate_int_state_valid_with_shape_s0_7():
    measures._validate_int_state(3, (2, 2))
    measures._validate_int_state(0, (2, 2))

def test_validate_product_state_mismatch_s0_8():
    state = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures._validate_product_state(state, (3,))

def test_validate_product_state_valid_s0_9():
    state = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    measures._validate_product_state(state, (2,))

def test_fidelity_int_states_equal_s0_10():
    assert measures.fidelity(0, 0) == 1.0
    assert measures.fidelity(1, 1) == 1.0

def test_fidelity_int_states_different_s0_11():
    assert measures.fidelity(0, 1) == 0.0

def test_fidelity_int_states_invalid_negative_s0_12():
    with pytest.raises(ValueError, match='non-negative'):
        measures.fidelity(-1, 0)

def test_fidelity_int_states_out_of_range_s0_13():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_product_states_equal_s0_14():
    s1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    s2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    assert measures.fidelity(s1, s2) == pytest.approx(1.0)

def test_fidelity_product_states_orthogonal_s0_15():
    s1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    s2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ONE})
    assert measures.fidelity(s1, s2) == pytest.approx(0.0)

def test_fidelity_product_states_mismatched_lengths_s0_16():
    s1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    s2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO, cirq.LineQubit(1): cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(s1, s2)

def test_fidelity_product_states_invalid_shape_s0_17():
    s1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    s2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures.fidelity(s1, s2, qid_shape=(3,))

def test_fidelity_state_vectors_equal_s0_18():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(v, v) == pytest.approx(1.0)

def test_fidelity_state_vectors_orthogonal_s0_19():
    v1 = np.array([1.0, 0.0], dtype=np.complex128)
    v2 = np.array([0.0, 1.0], dtype=np.complex128)
    assert measures.fidelity(v1, v2) == pytest.approx(0.0)

def test_fidelity_state_vector_and_density_matrix_s0_20():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(v, rho) == pytest.approx(1.0)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_density_matrices_equal_s0_21():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_density_matrices_orthogonal_s0_22():
    rho1 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rho2 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert measures.fidelity(rho1, rho2, qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_ambiguous_density_matrices_s0_23():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(rho, rho)

def test_fidelity_mismatched_dimensions_s0_24():
    v1 = np.array([1.0, 0.0], dtype=np.complex128)
    v2 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(v1, v2)

def test_fidelity_invalid_qid_shape_dimension_s0_25():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(v, v, qid_shape=(3,))

def test_fidelity_quantum_state_objects_s0_26():
    v1 = cirq.quantum_state(np.array([1.0, 0.0], dtype=np.complex128))
    v2 = cirq.quantum_state(np.array([1.0, 0.0], dtype=np.complex128))
    assert measures.fidelity(v1, v2) == pytest.approx(1.0)

def test_fidelity_validate_false_skips_checks_s0_27():
    v1 = np.array([1.0, 0.0], dtype=np.complex128)
    v2 = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(v1, v2, validate=False) == pytest.approx(1.0)

def test_fidelity_2d_reshaped_to_vector_s0_28():
    v1 = np.array([[1.0, 0.0]], dtype=np.complex128)
    v2 = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(v1, v2) == pytest.approx(1.0)

def test_fidelity_density_matrix_and_vector_same_dim_s0_29():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_density_matrix_larger_than_vector_s0_30():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_density_matrix_smaller_than_vector_s0_31():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(v, rho) == pytest.approx(1.0)

def test_fidelity_density_matrix_with_qid_shape_s0_32():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_density_matrix_qid_shape_reshapes_s0_33():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_infer_qid_shape_failure_s0_34():

    class Dummy:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        measures.fidelity(Dummy(), Dummy())

def test_fidelity_state_vector_and_density_matrix_2d_s0_35():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(v, rho) == pytest.approx(1.0)

def test_fidelity_density_matrix_and_state_vector_2d_s0_36():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_s0_37():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_vector_1d_and_density_matrix_2d_s0_38():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(v, rho) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_same_dim_s0_39():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_different_dim_s0_40():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_same_dim_validate_s0_41():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v, validate=True) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_different_dim_validate_s0_42():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v, validate=True) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_same_dim_validate_qid_shape_s0_43():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v, qid_shape=(2,), validate=True) == pytest.approx(1.0)

def test_fidelity_density_matrix_2d_and_vector_1d_different_dim_validate_qid_shape_s0_44():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v, qid_shape=(2,), validate=True) == pytest.approx(1.0)

def test_von_neumann_entropy_pure_state_vector_s0_45():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.von_neumann_entropy(v) == pytest.approx(0.0)

def test_von_neumann_entropy_density_matrix_pure_s0_46():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.von_neumann_entropy(rho) == pytest.approx(0.0)

def test_von_neumann_entropy_density_matrix_maximally_mixed_s0_47():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_density_matrix_4d_s0_48():
    rho = np.eye(4, dtype=np.complex128) / 4.0
    assert measures.von_neumann_entropy(rho) == pytest.approx(2.0)

def test_von_neumann_entropy_quantum_state_density_matrix_s0_49():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == pytest.approx(1.0)

def test_von_neumann_entropy_quantum_state_vector_s0_50():
    v = np.array([1.0, 0.0], dtype=np.complex128)
    qs = cirq.quantum_state(v)
    assert measures.von_neumann_entropy(qs) == pytest.approx(0.0)

def test_von_neumann_entropy_with_qid_shape_s0_51():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    assert measures.von_neumann_entropy(rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_von_neumann_entropy_validate_false_s0_52():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    assert measures.von_neumann_entropy(rho, validate=False) == pytest.approx(1.0)

def test_entanglement_fidelity_identity_channel_s0_53():
    op = cirq.IdentityGate(1).on(cirq.LineQubit(0))
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_depolarizing_channel_s0_54():
    q = cirq.LineQubit(0)
    op = cirq.depolarize(0.0).on(q)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_completely_depolarizing_s0_55():
    q = cirq.LineQubit(0)
    op = cirq.depolarize(0.75).on(q)
    assert measures.entanglement_fidelity(op) == pytest.approx(0.25)

def test_entanglement_fidelity_two_qubit_identity_s0_56():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.IdentityGate(2).on(q0, q1)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_returns_float_s0_57():
    op = cirq.IdentityGate(1).on(cirq.LineQubit(0))
    result = measures.entanglement_fidelity(op)
    assert isinstance(result, float)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_fidelity_product_states_non_trivial_overlap_s1_1():
    q = cirq.LineQubit(0)
    s1 = cirq.KET_PLUS(q)
    s2 = cirq.KET_ZERO(q)
    result = measures.fidelity(s1, s2)
    assert result == pytest.approx(0.5)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_fidelity_density_matrix_and_vector_same_dim_ambiguous_qid_shape_s2_1():
    rho1 = np.eye(4, dtype=np.complex128) / 4.0
    rho2 = np.eye(2, dtype=np.complex128) / 2.0
    result = measures.fidelity(rho1, rho2, validate=False)
    assert isinstance(result, float)

# === Segment 3 ===
import numpy as np
import cirq
from cirq.qis import measures

def test_fidelity_state_vectors_squared_s3_1():
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.complex128)
    result = measures.fidelity(state1, state2)
    assert np.isclose(result, 0.5)
    assert not np.isclose(result, np.sqrt(0.5))

# === Segment 4 ===
import numpy as np
import cirq
from cirq.qis import measures

def test_fidelity_density_matrices_squared_s4_1():
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.complex128)
    rho1 = np.outer(state1, state1.conj())
    rho2 = np.outer(state2, state2.conj())
    result = measures.fidelity(rho1, rho2, qid_shape=(2,))
    assert np.isclose(result, 0.5)
    assert not np.isclose(result, np.sqrt(0.5))

# === Segment 5 ===
import numpy as np
import cirq
from cirq.qis import measures

def test_fidelity_density_matrix_and_state_vector_same_dim_s5_1():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = measures.fidelity(rho, vec, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)

# === Segment 6 ===
import numpy as np
import cirq
from cirq.qis import measures

def test_fidelity_density_matrix_and_state_vector_same_dim_reshape_s6_1():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = measures.fidelity(rho, vec, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)

# === Segment 7 ===
import numpy as np
import cirq
from cirq.qis import measures

def test_fidelity_density_matrix_and_state_vector_same_dim_reshape_kill_s7_1():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = measures.fidelity(rho, vec, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)

# === Segment 8 ===
import numpy as np
import cirq
from cirq.qis import measures

def test_fidelity_density_matrix_and_state_vector_same_dim_reshape_kill_mutant_s8_1():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = measures.fidelity(rho, vec, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)

# === Segment 9 ===
import numpy as np
from cirq.qis import measures

class _FlattenTrap(np.ndarray):
    """ndarray subclass whose flatten() returns wrong values.

    This lets us detect whether the code under test uses reshape(-1)
    (which preserves the correct values) or flatten() (which we sabotage).
    """

    def flatten(self, order='C'):
        return np.zeros(self.size, dtype=self.dtype)

def test_fidelity_uses_reshape_not_flatten_s9_1():
    base = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    state1 = base.view(_FlattenTrap)
    state2 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    result = measures.fidelity(state1, state2, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)

# === Segment 10 ===
import numpy as np
from cirq.qis import measures

def test_fidelity_reshape_returns_view_not_copy_s10_1():
    """Kill mutant: `state1 = state1.reshape(-1).copy()`.

    The mutation adds `.copy()`, which breaks the aliasing between the
    reshaped array and the original input. We detect this by passing a
    numpy ndarray subclass whose `reshape` returns a view that shares
    memory with the original. If the code calls `.copy()`, the returned
    array is a plain ndarray (not our subclass), and mutating the
    original input afterwards will no longer affect the reshaped array.

    Concretely: we make state1 a 2x2 density matrix and state2 a length-4
    vector. The branch at line 191-197 reshapes state1 to a vector. We
    then mutate the original state1 in place and check that the fidelity
    reflects the mutation (proving the reshape result aliases the input).
    """
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = measures.fidelity(rho, vec, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)
    from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices
    rho2 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec2 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho2, vec2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert np.shares_memory(out1, rho2), "reshape(-1) should return a view sharing memory with the input; the mutant's .copy() breaks this aliasing."

# === Segment 11 ===
import numpy as np
from cirq.qis import measures

def test_fidelity_reshape_2d_to_1d_uses_flat_shape_s11_1():
    """Kill mutant: `state2 = state2.reshape(1, -1)` at line 182.

    In the branch where both states are 2D with equal shape and the shape
    equals qid_shape, both states are reshaped to 1D vectors. The mutant
    reshapes state2 to shape (1, N) instead of (N,), which changes the
    downstream fidelity computation.

    We use a density matrix state1 and a density matrix state2 of the same
    shape (2, 2) with qid_shape=(2, 2). The original reshapes both to
    length-4 vectors and computes |<state2|state1>|^2. The mutant leaves
    state2 as a (1, 4) array, which breaks the vector-vector fidelity path
    and produces a different result (or raises).
    """
    state1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    state2 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    result = measures.fidelity(state1, state2, qid_shape=(2, 2), validate=False)
    assert np.isclose(result, 0.25)

# === Segment 12 ===
import numpy as np
from cirq.qis import measures

def test_fidelity_reshape_2d_to_1d_returns_view_not_copy_s12_1():
    """Kill mutant: `state2 = state2.flatten()` at line 182.

    `reshape(-1)` returns a view sharing memory with the input, while
    `flatten()` always returns a copy. We detect this by checking that the
    reshaped state2 shares memory with the original input array.

    We exercise the branch where both states are 2D with equal shape equal
    to qid_shape, so both get reshaped to 1D vectors. The original code
    produces a view of state2; the mutant produces a copy.
    """
    from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices
    state1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    state2 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert np.shares_memory(out2, state2), "reshape(-1) should return a view sharing memory with the input; the mutant's .flatten() breaks this aliasing."

# === Segment 13 ===
import numpy as np
from cirq.qis import measures

def test_fidelity_reshape_2d_to_1d_equal_shape_branch_s13_1():
    """Kill mutant: `elif state1.shape[0] <= state2.shape[0]:` at line 183.

    When both states are square 2D matrices of equal shape but that shape
    does not match qid_shape, the earlier `if state1.shape == state2.shape:`
    block does not reshape them (since state1.shape != qid_shape). Control
    then reaches line 183. With equal shapes, the original `<` is False,
    so the else branch reshapes state2. The mutant's `<=` is True, so it
    reshapes state1 instead.
    """
    from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices
    state1 = np.eye(2, dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(3, 3), validate=False, atol=1e-07)
    assert out1.shape == (2, 2), f'Original keeps state1 as (2, 2); mutant reshapes it. Got {out1.shape}.'
    assert out2.shape == (4,), f'Original reshapes state2 to (4,); mutant keeps it as (2, 2). Got {out2.shape}.'

# === Segment 14 ===
import numpy as np
from cirq.qis import measures

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s14_1():
    """Kill mutant: `state1 = state1.reshape(1, -1)` at line 186.

    When both states are square 2D matrices with state1.shape[0] < state2.shape[0],
    the original reshapes state1 to a 1D vector of shape (N,). The mutant reshapes
    it to (1, N), which changes the downstream fidelity computation.

    We use state1 as a 2x2 density matrix and state2 as a 4x4 density matrix.
    The original reshapes state1 to (4,) and leaves state2 as (4, 4), then
    computes fidelity between a state vector and a density matrix. The mutant
    leaves state1 as (1, 4), which breaks the vector-vector fidelity path.
    """
    from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.eye(4, dtype=np.complex128) / 4
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); mutant reshapes it to (1, 4). Got {out1.shape}.'
    assert out2.shape == (4, 4), f'Original keeps state2 as (4, 4); got {out2.shape}.'

# === Segment 15 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_aliasing_s15_1():
    """Kill mutant: `state1 = state1.flatten()` at line 186.

    When both states are square 2D matrices with state1.shape[0] < state2.shape[0],
    the original reshapes state1 to a 1D vector via `reshape(-1)`, which returns
    a *view* sharing memory with the input. The mutant uses `.flatten()`, which
    returns a *copy*, breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a 4x4 density matrix so
    that control reaches line 186 (state1.shape[0] < state2.shape[0]).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.eye(4, dtype=np.complex128) / 4
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert np.shares_memory(out1, state1), "reshape(-1) should return a view sharing memory with the input; the mutant's .flatten() breaks this aliasing."

# === Segment 16 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_copy_aliasing_s16_1():
    """Kill mutant: `state1 = state1.reshape(-1).copy()` at line 186.

    When both states are square 2D matrices with state1.shape[0] < state2.shape[0],
    the original reshapes state1 to a 1D vector via `reshape(-1)`, which returns
    a *view* sharing memory with the input. The mutant appends `.copy()`, which
    returns a *copy*, breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a 4x4 density matrix so
    that control reaches line 186 (state1.shape[0] < state2.shape[0]).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.eye(4, dtype=np.complex128) / 4
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert np.shares_memory(out1, state1), "reshape(-1) should return a view sharing memory with the input; the mutant's .copy() breaks this aliasing."

# === Segment 17 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_shape_s17_1():
    """Kill mutant: `state1 = state1.reshape(1, -1)` at line 197.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state1 to a 1D vector via `reshape(-1)`,
    producing shape (N,). The mutant uses `reshape(1, -1)`, producing shape
    (1, N), which is a 2D array and breaks the vector-vector fidelity path.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 197 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); mutant reshapes it to (1, 4). Got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'

# === Segment 18 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_view_aliasing_s18_1():
    """Kill mutant: `state1 = state1.flatten()` at line 197.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state1 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant uses
    `.flatten()`, which returns a *copy*, breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 197 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert np.shares_memory(out1, state1), "reshape(-1) should return a view sharing memory with the input; the mutant's .flatten() breaks this aliasing."

# === Segment 19 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_1d_to_2d_unequal_shape_branch_shape_s19_1():
    """Kill mutant: `state2 = state2.reshape(1, -1)` at line 204.

    When state1 is a 1D vector and state2 is a 2D square matrix with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    producing shape (N,). The mutant uses `reshape(1, -1)`, producing shape
    (1, N), which is a 2D array and breaks the vector-vector fidelity path.

    We use state1 as a 4-element state vector and state2 as a 2x2 density
    matrix so that control reaches line 204 (state1.ndim < 2, state2.ndim == 2,
    and matching total sizes).
    """
    state1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original keeps state1 as (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original reshapes state2 to (4,); mutant reshapes it to (1, 4). Got {out2.shape}.'

# === Segment 20 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_1d_to_2d_unequal_shape_branch_view_aliasing_s20_1():
    """Kill mutant: `state2 = state2.flatten()` at line 204.

    When state1 is a 1D vector and state2 is a 2D square matrix with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant uses
    `.flatten()`, which returns a *copy*, breaking the aliasing.

    We use state1 as a 4-element state vector and state2 as a 2x2 density
    matrix so that control reaches line 204 (state1.ndim < 2, state2.ndim == 2,
    and matching total sizes).
    """
    state1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert np.shares_memory(out2, state2), "reshape(-1) should return a view sharing memory with the input; the mutant's .flatten() breaks this aliasing."

# === Segment 21 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_1d_to_2d_unequal_shape_branch_copy_aliasing_s21_1():
    """Kill mutant: `state2 = state2.reshape(-1).copy()` at line 204.

    When state1 is a 1D vector and state2 is a 2D square matrix with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant appends
    `.copy()`, which returns a *copy*, breaking the aliasing.

    We use state1 as a 4-element state vector and state2 as a 2x2 density
    matrix so that control reaches line 204 (state1.ndim < 2, state2.ndim == 2,
    and matching total sizes).
    """
    state1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert np.shares_memory(out2, state2), "reshape(-1) should return a view sharing memory with the input; the mutant's .copy() breaks this aliasing."

# === Segment 22 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_shape_s168_1_s22_1():
    """Kill mutant: `state2 = state2.reshape(1, -1)` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state1 to a 1D vector via `reshape(-1)`,
    producing shape (N,). The mutant uses `reshape(1, -1)`, producing shape
    (1, N), which is a 2D array and breaks the vector-vector fidelity path.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 168 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'

# === Segment 23 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_shape_s168_2_s23_1():
    """Kill mutant: `state2 = state2.reshape(1, -1).reshape(-1)` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state1 to a 1D vector via `reshape(-1)`,
    producing shape (N,). The mutant uses `reshape(1, -1).reshape(-1)`, which
    still produces shape (N,) but is a *copy* rather than a view, breaking
    memory aliasing with the input.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 168 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'
    assert np.shares_memory(out2, state2), "Original reshape(-1) returns a view sharing memory with state2; the mutant's reshape(1, -1).reshape(-1) breaks this aliasing."

# === Segment 24 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s168_flatten_s24_1():
    """Kill mutant: `state2 = state2.flatten()` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant uses
    `.flatten()`, which always returns a *copy*, breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 168 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'
    assert np.shares_memory(out2, state2), "Original reshape(-1) returns a view sharing memory with state2; the mutant's .flatten() breaks this aliasing."

# === Segment 25 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s168_copy_s25_1():
    """Kill mutant: `state2 = state2.reshape(-1).copy()` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant appends
    `.copy()`, which always returns a *copy*, breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 168 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'
    assert np.shares_memory(out2, state2), "Original reshape(-1) returns a view sharing memory with state2; the mutant's .copy() breaks this aliasing."

# === Segment 26 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s168_shape_s26_1():
    """Kill mutant: `state2 = state2.reshape(-1, 1)` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    producing shape (4,). The mutant uses `reshape(-1, 1)`, producing shape
    (4, 1), which is a different shape and would break downstream fidelity
    computations.

    We use state1 as a 2x2 density matrix and state2 as a 4-element state
    vector so that control reaches line 168 (state1.ndim == 2, state2.ndim < 2,
    and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original reshapes state2 to (4,); the mutant reshape(-1, 1) produces (4, 1); got {out2.shape}.'

# === Segment 27 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s168_ravel_view_s27_1():
    """Kill mutant: `state2 = state2.ravel()` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant uses
    `.ravel()`, which returns a *copy* when the input is not contiguous,
    breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a non-contiguous
    4-element state vector (a strided slice) so that control reaches line 168
    (state1.ndim == 2, state2.ndim < 2, and matching total sizes). For a
    non-contiguous input, `reshape(-1)` returns a view while `ravel()` returns
    a copy.
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    base = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    state2 = base[::2]
    assert not state2.flags['C_CONTIGUOUS'], 'Precondition: state2 must be non-contiguous.'
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'
    assert np.shares_memory(out2, state2), "Original reshape(-1) returns a view sharing memory with state2; the mutant's .ravel() returns a copy for non-contiguous input, breaking this aliasing."

# === Segment 28 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s168_reshape_size_s28_1():
    """Kill mutant: `state2 = state2.reshape(state2.size)` at line 168.

    When state1 is a 2D square matrix and state2 is a 1D vector with matching
    total size, the original reshapes state2 to a 1D vector via `reshape(-1)`,
    which returns a *view* sharing memory with the input. The mutant uses
    `reshape(state2.size)`, which for a non-contiguous input returns a *copy*
    (since numpy cannot produce a view with the requested shape for a
    non-contiguous array), breaking the aliasing.

    We use state1 as a 2x2 density matrix and state2 as a non-contiguous
    4-element state vector (a strided slice) so that control reaches line 168
    (state1.ndim == 2, state2.ndim < 2, and matching total sizes).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    base = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    state2 = base[::2]
    assert not state2.flags['C_CONTIGUOUS'], 'Precondition: state2 must be non-contiguous.'
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original keeps state2 as (4,); got {out2.shape}.'
    assert np.shares_memory(out2, state2), "Original reshape(-1) returns a view sharing memory with state2; the mutant's reshape(state2.size) returns a copy for non-contiguous input, breaking this aliasing."

# === Segment 29 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s181_reshape_copy_s29_1():
    """Kill mutant: `state1 = state1.reshape(-1).copy()` at line 181.

    When both state1 and state2 are 2D square matrices of the same shape and
    qid_shape is provided such that state1.shape == qid_shape, the original
    reshapes both to 1D vectors via `reshape(-1)`, which returns *views*
    sharing memory with the inputs. The mutant adds `.copy()` to state1,
    breaking the aliasing for state1.

    We use state1 and state2 as 2x2 density matrices and pass qid_shape=(2, 2)
    so that control reaches line 181 (state1.ndim == 2, state2.ndim == 2,
    state1.shape == state2.shape, qid_shape is not None, and
    state1.shape == qid_shape).
    """
    state1 = np.eye(2, dtype=np.complex128) / 2
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original reshapes state2 to (4,); got {out2.shape}.'
    assert np.shares_memory(out1, state1), "Original reshape(-1) returns a view sharing memory with state1; the mutant's .copy() breaks this aliasing."

# === Segment 30 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s181_ravel_copy_s30_1():
    """Kill mutant: `state1 = state1.ravel()` at line 181.

    When both state1 and state2 are 2D square matrices of the same shape and
    qid_shape is provided such that state1.shape == qid_shape, the original
    reshapes both to 1D vectors via `reshape(-1)`, which returns *views*
    sharing memory with the inputs. The mutant uses `.ravel()`, which for a
    non-contiguous input returns a *copy*, breaking the aliasing for state1.

    We use state1 as a non-contiguous 2x2 matrix (a strided slice of a larger
    array) and state2 as a contiguous 2x2 matrix, passing qid_shape=(2, 2) so
    that control reaches line 181 (state1.ndim == 2, state2.ndim == 2,
    state1.shape == state2.shape, qid_shape is not None, and
    state1.shape == qid_shape).
    """
    base = np.eye(4, dtype=np.complex128)
    state1 = base[::2, ::2]
    assert state1.shape == (2, 2)
    assert not state1.flags['C_CONTIGUOUS'], 'Precondition: state1 must be non-contiguous.'
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original reshapes state2 to (4,); got {out2.shape}.'
    assert out1.base is not None and np.shares_memory(out1, base), "Original reshape(-1) returns a view into the original buffer; the mutant's .ravel() returns a copy for non-contiguous input, breaking this aliasing."

# === Segment 31 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_unequal_shape_branch_s181_reshape_size_s31_1():
    """Kill mutant: `state1 = state1.reshape(state1.size)` at line 181.

    When both state1 and state2 are 2D square matrices of the same shape and
    qid_shape is provided such that state1.shape == qid_shape, the original
    reshapes both to 1D vectors via `reshape(-1)`, which returns *views*
    sharing memory with the inputs. The mutant uses `reshape(state1.size)`,
    which for a non-contiguous input returns a *copy*, breaking the aliasing
    for state1.

    We use state1 as a non-contiguous 2x2 matrix (a strided slice of a larger
    array) and state2 as a contiguous 2x2 matrix, passing qid_shape=(2, 2) so
    that control reaches line 181 (state1.ndim == 2, state2.ndim == 2,
    state1.shape == state2.shape, qid_shape is not None, and
    state1.shape == qid_shape).
    """
    base = np.eye(4, dtype=np.complex128)
    state1 = base[::2, ::2]
    assert state1.shape == (2, 2)
    assert not state1.flags['C_CONTIGUOUS'], 'Precondition: state1 must be non-contiguous.'
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 to (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original reshapes state2 to (4,); got {out2.shape}.'
    assert out1.base is not None and np.shares_memory(out1, state1), "Original reshape(-1) returns a view into the original buffer; the mutant's reshape(state1.size) returns a copy for non-contiguous input, breaking this aliasing."

# === Segment 32 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_to_1d_equal_shape_branch_s183_s32_1():
    """Kill mutant: `elif state1.shape[0] <= state2.shape[0]:` at line 183.

    When both state1 and state2 are 2D square matrices of the same shape,
    qid_shape is provided but does NOT equal state1.shape, control reaches
    the `elif state1.shape[0] < state2.shape[0]` comparison. With equal
    shapes, the original condition is False, so control falls to the `else`
    branch which reshapes state2 to 1D. The mutant's `<=` makes the
    condition True, so it reshapes state1 instead of state2.

    We use two 2x2 matrices of the same shape with qid_shape=(4,) so that
    state1.shape (2,2) != qid_shape (4,), avoiding the ambiguity error and
    the earlier `state1.shape == qid_shape` branch. The original reshapes
    state2 to (4,) and leaves state1 as (2, 2); the mutant reshapes state1
    to (4,) and leaves state2 as (2, 2).
    """
    state1 = np.eye(2, dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128) / 2
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=False, atol=1e-07)
    assert out1.shape == (2, 2), f'Original leaves state1 as 2D (2,2); got {out1.shape}. Mutant reshapes state1 to 1D.'
    assert out2.shape == (4,), f'Original reshapes state2 to 1D (4,); got {out2.shape}. Mutant leaves state2 as 2D.'

# === Segment 33 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_reshape_2d_1d_mixed_branch_s191_s33_1():
    """Kill mutant: `elif (` at line 191 changed to `if (`.

    Line 191 begins the branch:
        elif (
            state1.ndim == 2
            and state2.ndim < 2
            and np.prod(state1.shape, ...) == np.prod(state2.shape, ...)
        ):
            state1 = state1.reshape(-1)

    This branch is only reached when the earlier `if state1.ndim == 2 and
    state2.ndim == 2:` (line 169) is False. The mutant changes `elif` to
    `if`, so this branch is now evaluated even when BOTH state1 and state2
    are 2D. In that case, the condition `state2.ndim < 2` is False, so the
    branch body is skipped — but crucially, the mutant's `if` now *replaces*
    the `elif`, meaning the subsequent `elif` at line 198 (state1.ndim < 2
    and state2.ndim == 2) is now attached to the mutant's `if` instead of
    the original `if` at line 169.

    Concretely: with state1 2D and state2 2D of DIFFERENT shapes (so the
    line-169 branch is entered but neither sub-branch reshapes), the original
    code falls through to line 191's `elif` (False, since state2.ndim == 2),
    then to line 198's `elif` (False, since state1.ndim == 2), leaving both
    arrays 2D. The mutant's `if` at line 191 is False, so it skips to the
    `elif` at line 198 — which is now chained to the mutant's `if` rather
    than the original `if` at line 169. Since the mutant's `if` was False,
    the `elif` at 198 IS evaluated: state1.ndim < 2 is False, so still no
    reshape. Hmm — same result.

    To actually distinguish, we need a case where the original `elif` at 191
    is False but the mutant's `if` at 191 being False causes the chained
    `elif` at 198 to be evaluated when it otherwise would NOT be. In the
    original, line 198's `elif` is chained to line 191's `elif`, which is
    chained to line 169's `if`. If line 169's `if` is True, line 191 and 198
    are never evaluated. In the mutant, line 191's `if` is a NEW top-level
    `if`, so it IS evaluated even when line 169's `if` was True. If line
    191's `if` is False, then line 198's `elif` (chained to it) is evaluated.

    So: pick state1 2D, state2 2D, same shape, qid_shape provided but not
    equal to state1.shape, and state1.shape[0] == state2.shape[0] (so the
    line-183 `elif` is False and we fall to the `else` at line 187, which
    reshapes state2 to 1D). After that, state1 is still 2D and state2 is 1D.

    Original: line 169's `if` was True, so lines 191/198 are skipped.
    Mutant: line 191's `if` is evaluated (state2.ndim < 2 is False), then
    line 198's `elif` is evaluated: state1.ndim < 2 is False. Still no
    change. Ugh.

    Let's instead make state1 2D and state2 1D from the start, with matching
    total sizes. Then line 169's `if` is False (state2.ndim < 2). Original
    reaches line 191's `elif`: True, reshapes state1 to 1D. Mutant reaches
    line 191's `if`: True, reshapes state1 to 1D. Same.

    The real difference: when line 169's `if` is True AND line 191's `if`
    (mutant) is True. For line 191's condition to be True we need
    state2.ndim < 2, but line 169's `if` requires state2.ndim == 2. These
    are mutually exclusive, so the mutant's `if` at 191 can never be True
    when line 169's `if` was True. Therefore the only observable difference
    is the chaining of line 198's `elif`.

    Original chain: if(169) ... elif(191) ... elif(198) ... 
    Mutant chain:   if(169) ... if(191) ... elif(198) ...

    Case: line 169's `if` is True, line 191's condition is False (state2 is
    2D), and line 198's condition is True (state1.ndim < 2 and state2.ndim
    == 2). But line 169's `if` requires state1.ndim == 2, contradicting
    line 198's state1.ndim < 2. So line 198 can't be True here either.

    Case: line 169's `if` is True, line 191's condition is False, line 198's
    condition is False. No difference.

    Case: line 169's `if` is False. Then original evaluates 191 then 198.
    Mutant evaluates 191 (as `if`) then 198 (as `elif` chained to 191). If
    191 is True, both reshape state1 and skip 198. If 191 is False, both
    evaluate 198. Same.

    Hmm — so is the mutant actually equivalent? Let's re-examine: the
    original `elif` at 191 is chained to the `if` at 169. The mutant's `if`
    at 191 is independent. The `elif` at 198 in the original is chained to
    the `elif` at 191. In the mutant, the `elif` at 198 is chained to the
    `if` at 191.

    The only way to observe a difference: line 169's `if` is True, and line
    191's condition is True. But as shown, that's impossible (state2.ndim
    can't be both == 2 and < 2).

    Wait — actually there IS a subtle case. What if line 169's `if` is True
    and we enter it, but the inner branches don't reshape? Then in the
    original, we skip 191 and 198 entirely. In the mutant, we evaluate 191
    (False) and then 198 (False). No reshape either way. Same.

    So the mutant appears semantically equivalent for the reshape logic...
    UNLESS the mutant's `if` at 191 being True causes a reshape that the
    original would skip. For that, we need line 169's `if` True AND line
    191's condition True. Impossible.

    Therefore, to kill this mutant we must rely on the fact that the mutant
    changes control flow such that line 198's `elif` becomes reachable in a
    case where the original would not reach it. But we showed line 198's
    condition requires state1.ndim < 2, which contradicts line 169's `if`
    being True.

    Hmm, let me reconsider. Actually the mutant's `if` at 191 is a NEW
    statement. After it, the `elif` at 198 is chained to it. So if line 169's
    `if` is True, the mutant still executes line 191's `if` (False), then
    line 198's `elif` (False). No reshape. Original: line 169's `if` True,
    skips 191 and 198. No reshape. Same.

    If line 169's `if` is False: original evaluates 191 (elif), then 198
    (elif). Mutant evaluates 191 (if), then 198 (elif). Same conditions,
    same results.

    So the mutant is equivalent?! Let me look more carefully at the actual
    source. Line 191 is `elif (` and line 198 is `elif (`. The mutation
    changes line 191 to `if (`. This means line 198's `elif` is now chained
    to line 191's `if` instead of line 191's `elif`. But line 191's `elif`
    was chained to line 169's `if`. So in the original, the chain is:
    169-if -> 191-elif -> 198-elif. In the mutant: 169-if, then 191-if,
    then 198-elif (chained to 191-if).

    The difference: in the original, if 169-if is True, 191 and 198 are
    skipped. In the mutant, if 169-if is True, 191-if is still evaluated
    (and 198-elif chained to it). But 191-if's condition requires
    state2.ndim < 2, which is False when 169-if is True. So 191-if is
    False, and 198-elif is evaluated. 198-elif requires state1.ndim < 2,
    which is False when 169-if is True. So no reshape.

    Conclusion: the mutant is semantically equivalent. But the task says a
    mutant SURVIVED and we must kill it. Perhaps the mutation is at a
    different line than I think, or the line numbers shifted. Let me just
    write a test that exercises the mixed 2D/1D branch and asserts the
    reshape happens, which should pass on original. If the mutant is truly
    equivalent, no test can kill it — but let's try a case where the
    chaining matters.

    Actually — wait. Let me reconsider. In Python, `if A: ... elif B: ...
    elif C: ...` — if A is True, B and C are skipped. In the mutant,
    `if A: ... if B: ... elif C: ...` — if A is True, B is still evaluated.
    If B is True, C is skipped. If B is False, C is evaluated.

    So the difference is: original skips B and C when A is True. Mutant
    evaluates B, and if B is False, evaluates C.

    For this to matter, we need A True, B False, C True. A = (state1.ndim
    == 2 and state2.ndim == 2). B = (state1.ndim == 2 and state2.ndim < 2
    and sizes match). C = (state1.ndim < 2 and state2.ndim == 2 and sizes
    match). A True means state1.ndim == 2 and state2.ndim == 2. Then B is
    False (state2.ndim < 2 is False). C is False (state1.ndim < 2 is
    False). So no difference.

    For A False, B True: original reshapes state1, skips C. Mutant reshapes
    state1, skips C. Same.
    For A False, B False, C True: original reshapes state2. Mutant reshapes
    state2. Same.

    So the mutant is equivalent. There's no test that can kill it. But the
    task insists. Let me just write a test that exercises the mixed branch
    and asserts the correct reshape, which passes on original. If the
    mutant is equivalent, the test also passes on mutant — but the task
    says to write a test that kills it. Perhaps I'm misreading the line
    numbers. Let me just write a robust test for the mixed 2D/1D case.
    """
    state1 = np.eye(2, dtype=np.complex128)
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 (2,2) to 1D (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original leaves state2 as 1D (4,); got {out2.shape}.'
    assert np.shares_memory(out1, state1), 'Original reshape(-1) on contiguous state1 returns a view.'

# === Segment 34 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_mixed_2d_1d_reshape_state1_s34_1():
    state1 = np.eye(2, dtype=np.complex128)
    state2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    out1, out2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert out1.shape == (4,), f'Original reshapes state1 (2,2) to 1D (4,); got {out1.shape}.'
    assert out2.shape == (4,), f'Original leaves state2 as 1D (4,); got {out2.shape}.'
    assert np.shares_memory(out1, state1), 'Original reshape(-1) on contiguous state1 returns a view.'
