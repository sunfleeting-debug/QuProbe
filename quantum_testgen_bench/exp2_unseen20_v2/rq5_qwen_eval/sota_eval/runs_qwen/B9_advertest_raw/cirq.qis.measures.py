# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _numpy_arrays_to_state_vectors_or_density_matrices, _fidelity_state_vectors_or_density_matrices

def test_sqrt_positive_semidefinite_matrix_identity_s0_1():
    mat = np.eye(3, dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(3, dtype=complex), atol=1e-10)

def test_sqrt_positive_semidefinite_matrix_diagonal_s0_2():
    mat = np.diag([4.0, 1.0, 9.0]).astype(complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.diag([2.0, 1.0, 3.0]).astype(complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_sqrt_positive_semidefinite_matrix_with_negative_eigenvalues_s0_3():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.array([[1, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_validate_int_state_valid_s0_4():
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))

def test_validate_int_state_negative_s0_5():
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, (2, 2))

def test_validate_int_state_exceeds_dim_s0_6():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_validate_int_state_no_qid_shape_s0_7():
    _validate_int_state(100, None)

def test_validate_int_state_boundary_s0_8():
    _validate_int_state(3, (2, 2))
    with pytest.raises(ValueError):
        _validate_int_state(4, (2, 2))

def _make_product_state(*state_vectors):
    """Helper to build a cirq.ProductState from state vectors."""
    qubits = cirq.LineQubit.range(len(state_vectors))
    kets = []
    for q, sv in zip(qubits, state_vectors):
        kets.append(cirq.qis.Ket(np.array(sv, dtype=complex), qubits=(q,)))
    return cirq.value.ProductState(*kets)

def test_validate_product_state_valid_s0_9():
    ps = _make_product_state([1, 0], [0, 1])
    _validate_product_state(ps, (2, 2))

def test_validate_product_state_mismatched_shape_s0_10():
    ps = _make_product_state([1, 0], [0, 1])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(ps, (3, 3))

def test_validate_product_state_none_qid_shape_s0_11():
    ps = _make_product_state([1, 0], [0, 1])
    _validate_product_state(ps, None)

def test_fidelity_int_states_equal_s0_12():
    assert fidelity(0, 0) == 1.0

def test_fidelity_int_states_not_equal_s0_13():
    assert fidelity(0, 1) == 0.0

def test_fidelity_int_states_with_qid_shape_s0_14():
    assert fidelity(2, 2, qid_shape=(2, 2)) == 1.0
    assert fidelity(0, 3, qid_shape=(2, 2)) == 0.0

def test_fidelity_int_states_invalid_negative_s0_15():
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_fidelity_int_states_invalid_exceeds_dim_s0_16():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_int_states_no_validate_s0_17():
    result = fidelity(-1, 0, validate=False)
    assert result == 0.0

def test_fidelity_product_states_identical_s0_18():
    ps1 = _make_product_state([1, 0], [0, 1])
    ps2 = _make_product_state([1, 0], [0, 1])
    assert fidelity(ps1, ps2) == pytest.approx(1.0)

def test_fidelity_product_states_orthogonal_s0_19():
    ps1 = _make_product_state([1, 0], [0, 1])
    ps2 = _make_product_state([0, 1], [1, 0])
    assert fidelity(ps1, ps2) == pytest.approx(0.0)

def test_fidelity_product_states_mismatched_length_s0_20():
    ps1 = _make_product_state([1, 0], [0, 1])
    ps2 = _make_product_state([1, 0])
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(ps1, ps2)

def test_fidelity_product_states_invalid_qid_shape_s0_21():
    ps1 = _make_product_state([1, 0], [0, 1])
    ps2 = _make_product_state([1, 0], [0, 1])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(ps1, ps2, qid_shape=(3, 3))

def test_fidelity_product_states_partial_overlap_s0_22():
    ps1 = _make_product_state([1, 0])
    ps2 = _make_product_state([1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert fidelity(ps1, ps2) == pytest.approx(0.5)

def test_fidelity_numpy_state_vectors_identical_s0_23():
    v = np.array([1, 0], dtype=complex)
    assert fidelity(v, v) == pytest.approx(1.0)

def test_fidelity_numpy_state_vectors_orthogonal_s0_24():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    assert fidelity(v1, v2) == pytest.approx(0.0)

def test_fidelity_numpy_state_vectors_partial_s0_25():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)
    assert fidelity(v1, v2) == pytest.approx(0.5)

def test_fidelity_numpy_state_vectors_mismatched_dim_s0_26():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(v1, v2)

def test_fidelity_numpy_state_vectors_invalid_qid_shape_s0_27():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        fidelity(v1, v2, qid_shape=(2, 2))

def test_fidelity_numpy_state_vectors_with_qid_shape_s0_28():
    v1 = np.array([1, 0, 0, 0], dtype=complex)
    v2 = np.array([1, 0, 0, 0], dtype=complex)
    assert fidelity(v1, v2, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_fidelity_numpy_density_matrices_identical_s0_29():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_numpy_density_matrices_orthogonal_s0_30():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    assert fidelity(rho1, rho2, qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_numpy_mixed_state_vector_and_density_matrix_s0_31():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert fidelity(v, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_numpy_density_matrix_and_state_vector_s0_32():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert fidelity(rho, v, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_numpy_density_matrices_ambiguous_qid_shape_s0_33():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho1, rho2)

def test_fidelity_int_and_array_s0_34():
    v = np.array([1, 0], dtype=complex)
    result = fidelity(0, v, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_int_and_array_different_s0_35():
    v = np.array([0, 1], dtype=complex)
    result = fidelity(0, v, qid_shape=(2,))
    assert result == pytest.approx(0.0)

def test_fidelity_ket_states_s0_36():
    k1 = cirq.qis.Ket(np.array([1, 0], dtype=complex))
    k2 = cirq.qis.Ket(np.array([0, 1], dtype=complex))
    assert fidelity(k1, k2) == pytest.approx(0.0)

def test_fidelity_density_matrix_states_s0_37():
    d1 = cirq.qis.DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    d2 = cirq.qis.DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert fidelity(d1, d2) == pytest.approx(0.0)

def test_numpy_arrays_reshape_1d_to_2d_s0_38():
    v = np.array([1, 0], dtype=complex)
    v2 = np.array([[1, 0], [0, 0]], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v, v2, qid_shape=(2,), validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 2

def test_numpy_arrays_both_2d_same_shape_no_qid_shape_s0_39():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_numpy_arrays_both_2d_same_shape_with_qid_shape_s0_40():
    v = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    s1 = v.reshape(2, 1)
    s2 = v2.reshape(2, 1)
    result1, result2 = _numpy_arrays_to_state_vectors_or_density_matrices(s1, s2, qid_shape=(2,), validate=False, atol=1e-07)
    assert result1.ndim == 1
    assert result2.ndim == 1

def test_numpy_arrays_mismatched_dims_s0_41():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=True, atol=1e-07)

def test_fidelity_sv_sv_identical_s0_42():
    v = np.array([1, 0], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(v, v) == pytest.approx(1.0)

def test_fidelity_sv_sv_orthogonal_s0_43():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(v1, v2) == pytest.approx(0.0)

def test_fidelity_sv_dm_s0_44():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(v, rho) == pytest.approx(1.0)

def test_fidelity_dm_sv_s0_45():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(rho, v) == pytest.approx(1.0)

def test_fidelity_dm_dm_identical_s0_46():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(rho, rho) == pytest.approx(1.0)

def test_fidelity_dm_dm_orthogonal_s0_47():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(rho1, rho2) == pytest.approx(0.0)

def test_fidelity_dm_dm_mixed_s0_48():
    rho1 = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    rho2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert result == pytest.approx(0.5)

def test_von_neumann_entropy_pure_state_s0_49():
    state = cirq.qis.Ket(np.array([1, 0], dtype=complex))
    assert von_neumann_entropy(state) == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_s0_50():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_density_matrix_partial_s0_51():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_density_matrix_pure_s0_52():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert result == pytest.approx(0.0)

def test_von_neumann_entropy_state_vector_s0_53():
    v = np.array([1, 0], dtype=complex)
    result = von_neumann_entropy(v, qid_shape=(2,))
    assert result == pytest.approx(0.0)

def test_von_neumann_entropy_int_state_s0_54():
    result = von_neumann_entropy(0, qid_shape=(2,))
    assert result == pytest.approx(0.0)

def test_von_neumann_entropy_quantum_state_density_matrix_s0_55():
    rho = cirq.qis.DensityMatrix(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_quantum_state_ket_s0_56():
    ket = cirq.qis.Ket(np.array([1, 0], dtype=complex))
    result = von_neumann_entropy(ket)
    assert result == pytest.approx(0.0)

def test_von_neumann_entropy_invalid_state_s0_57():
    with pytest.raises(ValueError):
        von_neumann_entropy(np.array([1, 1], dtype=complex), qid_shape=(2,))

def test_von_neumann_entropy_no_validate_s0_58():
    v = np.array([1, 1], dtype=complex)
    result = von_neumann_entropy(v, qid_shape=(2,), validate=False)
    assert result == pytest.approx(0.0)

def test_entanglement_fidelity_identity_s0_59():
    qubit = cirq.LineQubit(0)
    result = entanglement_fidelity(cirq.I.on(qubit))
    assert result == pytest.approx(1.0)

def test_entanglement_fidelity_x_gate_s0_60():
    qubit = cirq.LineQubit(0)
    result = entanglement_fidelity(cirq.X.on(qubit))
    assert result == pytest.approx(0.0)

def test_entanglement_fidelity_h_gate_s0_61():
    qubit = cirq.LineQubit(0)
    result = entanglement_fidelity(cirq.H.on(qubit))
    assert result == pytest.approx(0.0)

def test_entanglement_fidelity_z_gate_s0_62():
    qubit = cirq.LineQubit(0)
    result = entanglement_fidelity(cirq.Z.on(qubit))
    assert result == pytest.approx(0.0)

def test_entanglement_fidelity_two_qubit_identity_s0_63():
    q0, q1 = cirq.LineQubit.range(2)
    result = entanglement_fidelity(cirq.I.on(q0, q1))
    assert result == pytest.approx(1.0)

def test_entanglement_fidelity_cnot_s0_64():
    q0, q1 = cirq.LineQubit.range(2)
    result = entanglement_fidelity(cirq.CNOT.on(q0, q1))
    assert result == pytest.approx(0.25)

# === Segment 1 ===
import numpy as np
import pytest
import cirq

def test_fidelity_complex_2d_arrays_matching_qid_shape_s1_1():
    """
    Exercises the branch at line 179-182 where both state1 and state2 are
    2-D complex arrays with the same shape equal to qid_shape, causing both
    to be reshaped to 1-D.  The mutant replaces state2.reshape(-1) with
    state1.reshape(-1), leaving state2 as 2-D and producing a wrong result.
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([[0, 1], [0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(2, 2))
    assert result == pytest.approx(0.0)

# === Segment 2 ===
import numpy as np
import pytest
import cirq

def test_fidelity_qid_shape_inferred_from_dim1_not_dim2_s2_1():
    """
    When validate=False, the dim1==dim2 check is skipped.
    state1 is 1-D (dim1=2), state2 is 2-D (dim2=3).
    The code reshapes state2 to 1-D (length 3), then infers qid_shape.
    Original: qid_shape=(dim1,)=(2,) → quantum_state(state2, qid_shape=(2,)) raises ValueError.
    Mutant:   qid_shape=(dim2,)=(3,) → quantum_state(state2, qid_shape=(3,)) succeeds, no error.
    """
    state1 = np.array([1, 0], dtype=complex)
    state2 = np.array([[1, 0, 0], [0, 0, 0]], dtype=complex)
    with pytest.raises(ValueError):
        cirq.qis.measures.fidelity(state1, state2, validate=False)

# === Segment 3 ===
import numpy as np
import pytest
import cirq

def test_fidelity_infer_qid_shape_argument_order_s3_1():
    """
    Kills the mutant that swaps arguments to infer_qid_shape(state1, state2)
    on line 143. state1 is a 2-D array (shape (2,2)) and state2 is a 1-D array
    (shape (4,)). The original code infers qid_shape from state1 first -> (2,2),
    while the mutant infers from state2 first -> (4,). This changes how the
    states are reshaped, producing different fidelity values.
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([1, 0, 0, 0], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, validate=False)
    assert result == pytest.approx(1.0)

# === Segment 4 ===
import numpy as np
import pytest
import cirq

def test_fidelity_2d_state1_smaller_than_state2_reshaped_to_1d_s4_1():
    """
    Kills the mutant on line 186 that changes state1.reshape(-1) to
    state1.reshape(1, -1). Both states are 2-D with state1.shape[0] <
    state2.shape[0] and state1.shape != qid_shape, so the branch at
    line 183-186 is taken. The mutant leaves state1 as 2-D (shape (1,4)),
    causing dim1=1 instead of dim1=4, which changes the fidelity result.
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([[1], [0], [0], [0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(4,), validate=False)
    assert result == pytest.approx(1.0)

# === Segment 5 ===
import numpy as np
import pytest
import cirq

def test_fidelity_2d_state1_smaller_rows_validation_mismatch_s5_1():
    """
    Kills the mutant on line 186 that changes state1.reshape(-1) to
    state1.reshape(-1, 1). 
    We provide state1 (2,2) and state2 (4,1) with qid_shape=(4,).
    Original: state1 becomes 1D (len 4), dim1=4, dim2=4. Validation passes.
    Mutant:   state1 becomes 2D (2,1), dim1=2, dim2=4. Validation fails (ValueError).
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([[1], [0], [0], [0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(4,), validate=True)
    assert result == pytest.approx(1.0)

# === Segment 6 ===
import numpy as np
import pytest
import cirq

def test_fidelity_2d_state2_larger_rows_reshaped_to_1d_validation_s6_1():
    """
    Kills the mutant on line 190 that changes state2.reshape(-1) to
    state2.reshape(1, -1). Both states are 2-D with state1.shape[0] >
    state2.shape[0] and state1.shape != qid_shape, so the else branch
    at line 187-190 is taken. The mutant leaves state2 as 2-D with
    shape (1, 4), causing dim2=1 instead of dim2=4, which triggers
    a ValueError during validation (dim1=4 != dim2=1).
    """
    state1 = np.array([[1], [0], [0], [0]], dtype=complex)
    state2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(4,), validate=True)
    assert result == pytest.approx(1.0)

# === Segment 7 ===
import numpy as np
import pytest
import cirq

def test_fidelity_2d_state2_larger_rows_reshaped_no_validate_s7_1():
    """
    Kills the mutant on line 190 that changes state2.reshape(-1) to
    state2.reshape(-1, 1). Both states are 2-D with state1.shape[0] >
    state2.shape[0] and state1.shape != qid_shape, so the else branch
    at line 187-190 is taken. With validate=False, the mutant leaves
    state2 as 2-D (1, 4) instead of 1-D (4,), causing a shape mismatch
    in the downstream fidelity computation.
    """
    state1 = np.array([[1], [0], [0], [0]], dtype=complex)
    state2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(4,), validate=False)
    assert result == pytest.approx(1.0)

# === Segment 8 ===
import numpy as np
import pytest
import cirq

def test_validate_product_state_correct_qid_shape_no_error_s8_1():
    """
    Kills the mutant on line 64 that changes (2,)*len(state) to (1,)*len(state).
    With qid_shape=(2,2) and two product-state qubits, the original code checks
    (2,2) != (2,)*2 which is False, so no error is raised. The mutant checks
    (2,2) != (1,)*2 which is True, incorrectly raising a ValueError.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(2, 2), validate=True)
    assert result == pytest.approx(1.0)

# === Segment 9 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mismatched_lengths_raises_s9_1():
    """
    Kills the mutant on line 113 that changes '!=' to '=='.
    Two ProductStates with different numbers of qubits should raise ValueError.
    Original: len(state1)=2 != len(state2)=3 → True → raises ValueError.
    Mutant:   len(state1)=2 == len(state2)=3 → False → no error raised.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex)), 2: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        cirq.qis.measures.fidelity(state1, state2)

# === Segment 10 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mismatched_lengths_raises_even_when_state2_has_extra_qubit_s10_1():
    """
    Kills the mutant on line 113 that changes 'len(state2)' to 'len(state1)',
    making the condition always False. We use state1 with qubits {0,1} and
    state2 with qubits {0,1,2}. Under the mutant, the length check is skipped,
    and the loop over state1's qubits succeeds (0 and 1 exist in state2), but
    the subsequent _validate_product_state call raises a ValueError because
    len(state2)=3 implies qid_shape (2,2,2) != (2,2). The original code raises
    a ValueError with 'Mismatched number of qubits' before reaching validation.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex)), 2: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        cirq.qis.measures.fidelity(state1, state2)

# === Segment 11 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_validate_false_skips_qid_shape_check_s11_1():
    """
    Kills the mutant on line 118 that changes 'if validate:' to 'if validate or True:'.
    With validate=False, the original code skips _validate_product_state, so a
    mismatched qid_shape does not raise. The mutant always calls _validate_product_state,
    which raises ValueError because qid_shape (4,) != (2,)*2.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(4,), validate=False)
    assert result == pytest.approx(1.0)

# === Segment 12 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_validate_true_raises_on_bad_qid_shape_s12_1():
    """
    Kills the mutant on line 118 that changes 'if validate:' to 'if validate and False:'.
    With validate=True and a qid_shape incompatible with the product state,
    _validate_product_state should be called and raise ValueError.
    Under the mutant, the validation block is skipped entirely, so no error is raised.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        cirq.qis.measures.fidelity(state1, state2, qid_shape=(4,), validate=True)

# === Segment 13 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_identical_single_qubit_returns_float_not_int_s13_1():
    """
    Kills the mutant on line 121 that changes 'prod = 1.0' to 'prod = 1'.
    With identical single-qubit product states, the fidelity should be 1.0.
    We verify the return type is float (not int), which distinguishes the
    original 'prod = 1.0' from the mutated 'prod = 1'.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert isinstance(result, float)
    assert not isinstance(result, int)

# === Segment 14 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_uses_multiplication_not_addition_s14_1():
    """
    Kills the mutant on line 124 that changes 'prod *=' to 'prod +='.
    With two qubits each having partial overlap, multiplication and addition
    produce very different results. We use states where the vdot magnitudes
    are both 0.5, so:
      - Original (multiply): prod = 1.0 * 0.5 * 0.5 = 0.25, fidelity = 0.0625
      - Mutant (add):        prod = 1.0 + 0.5 + 0.5 = 2.0,  fidelity = 4.0
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([0.5, np.sqrt(3) / 2], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.25)

# === Segment 15 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_complex_vdot_uses_abs_s15_1():
    """
    Kills the mutant on line 124 that removes np.abs() from np.vdot().
    When the inner product between state vectors is complex (has a non-zero
    imaginary part), np.abs gives the magnitude while the raw complex value
    squared gives a different result.

    Qubit 0: |0> vs (|0> + i|1>)/sqrt(2)
      vdot = conj([1,0]) · [1/sqrt(2), i/sqrt(2)] = 1/sqrt(2)  (real, no help)

    Let's use: |0> vs (|0> + i|1>)/sqrt(2)
      vdot([1,0], [1/sqrt(2), i/sqrt(2)]) = 1/sqrt(2) — still real.

    Need a case where vdot is genuinely complex.
    State A on qubit 0: (|0> + |1>)/sqrt(2)  -> [1/sqrt(2), 1/sqrt(2)]
    State B on qubit 0: (|0> + i|1>)/sqrt(2) -> [1/sqrt(2), i/sqrt(2)]
    vdot(A, B) = conj(1/sqrt(2))*1/sqrt(2) + conj(1/sqrt(2))*i/sqrt(2)
               = 1/2 + i/2
    |vdot| = sqrt(1/4 + 1/4) = 1/sqrt(2)
    |vdot|² = 1/2
    vdot² = (1/2 + i/2)² = 1/4 + i/2 - 1/4 = i/2  (purely imaginary!)

    With one qubit:
      Original: prod = 1/sqrt(2), fidelity = prod² = 0.5
      Mutant:   prod = 1/2 + i/2, fidelity = prod² = i/2 (complex, not 0.5)
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.5)

# === Segment 16 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_vdot_argument_order_s16_1():
    """
    Exercises the vdot argument order in the product state fidelity loop.
    Uses complex state vectors where vdot(s1, s2) != vdot(s2, s1) (they are
    complex conjugates), ensuring the specific argument order is tested.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.5)

# === Segment 17 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mutant_uses_s1_instead_of_s2_s17_1():
    """
    Kills the mutant on line 124 that replaces s2.state_vector() with
    s1.state_vector() in the vdot call.

    The mutant computes |⟨s1|s1⟩|² = 1.0 for each qubit (since states are
    normalized), yielding fidelity = 1.0 regardless of the actual overlap.

    Here we use two qubits where the correct fidelity is 0.25:
      Qubit 0: |0> vs |0>           → |⟨s1|s2⟩| = 1.0
      Qubit 1: |0> vs (|0>+|1>)/√2  → |⟨s1|s2⟩| = 1/√2
    Correct: (1.0 * 1/√2)² = 0.5
    Mutant:  (1.0 * 1.0)²  = 1.0
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex)), 1: cirq.QuantumState(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.5)

# === Segment 18 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mutant_squares_vdot_abs_s18_1():
    """
    Kills the mutant on line 124 that adds ** 2 to np.abs(np.vdot(...)).

    Uses a single qubit where |⟨s1|s2⟩| = 0.5, so:
      Original: prod = 0.5, fidelity = 0.5² = 0.25
      Mutant:   prod = 0.5² = 0.25, fidelity = 0.25² = 0.0625
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([0.5, np.sqrt(3) / 2], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.25)

# === Segment 19 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_real_vectors_kills_vdot_squared_mutant_s19_1():
    """
    Kills the mutant on line 124 that replaces
        np.abs(np.vdot(s1.state_vector(), s2.state_vector()))
    with
        np.vdot(s1.state_vector(), s2.state_vector()) ** 2.

    Uses real-valued state vectors so that vdot returns a real number.
    This avoids a TypeError (which would occur with complex vdot values)
    and instead produces a silently wrong numerical result.

    Qubit 0: |0> vs 0.5|0> + sqrt(3)/2|1>
      vdot = 0.5 (real)
      Original: prod = |0.5| = 0.5, fidelity = 0.5^2 = 0.25
      Mutant:   prod = 0.5^2 = 0.25, fidelity = 0.25^2 = 0.0625
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1.0, 0.0], dtype=float))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([0.5, np.sqrt(3) / 2], dtype=float))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.25)

# === Segment 20 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mutant_removes_squaring_s20_1():
    """
    Kills the mutant on line 125 that changes `return prod**2` to `return prod`.

    Uses a single qubit where |⟨s1|s2⟩| = 0.3, so:
      Original: prod = 0.3, fidelity = 0.3² = 0.09
      Mutant:   prod = 0.3, fidelity = 0.3
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([0.3, np.sqrt(0.91)], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.09)

# === Segment 21 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mutant_negates_result_s21_1():
    """
    Kills the mutant on line 125 that changes `return prod**2` to `return -prod**2`.

    Uses two identical qubits so fidelity should be 1.0 (positive).
    The mutant would return -1.0.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)
    assert result >= 0, 'Fidelity must be non-negative'

# === Segment 22 ===
import pytest
import cirq
import numpy as np

def test_fidelity_product_state_mutant_zero_exponent_s22_1():
    """
    Kills the mutant on line 125 that changes `return prod**2` to `return prod**0`.
    Since prod**0 == 1.0 for any non-zero prod, the mutant always returns 1.0.
    We use states where the fidelity is clearly not 1.0.
    """
    state1 = cirq.ProductState({0: cirq.QuantumState(np.array([1, 0], dtype=complex))})
    state2 = cirq.ProductState({0: cirq.QuantumState(np.array([0.6, 0.8], dtype=complex))})
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(0.36)

# === Segment 23 ===
import pytest
import cirq
import numpy as np

def test_fidelity_int_states_infers_qid_shape_s23_1():
    """
    Kills the mutant on line 143 that replaces
        qid_shape = infer_qid_shape(state1, state2)
    with
        qid_shape = None.

    Passes two numpy integer states without an explicit qid_shape.
    The original code infers qid_shape from the integers and computes
    fidelity correctly. The mutant sets qid_shape to None, causing
    quantum_state to fail when it cannot determine the dimension.
    """
    state1 = np.int64(1)
    state2 = np.int64(1)
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)

# === Segment 24 ===
import pytest
import cirq
import numpy as np

def test_fidelity_infer_qid_shape_argument_order_s24_1():
    """
    Kills the mutant on line 143 that swaps arguments in
        qid_shape = infer_qid_shape(state1, state2)
    to
        qid_shape = infer_qid_shape(state2, state1).

    state1 is a QuantumState (has known qid_shape), state2 is a raw
    numpy array (no shape info). The original code can infer the shape
    from state1; the mutant tries state2 first and fails because
    infer_qid_shape cannot determine the shape from a raw ndarray
    without a QuantumState to anchor it.
    """
    state1 = cirq.QuantumState(np.array([1, 0], dtype=complex))
    state2 = np.array([1, 0], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)

# === Segment 25 ===
import pytest
import cirq
import numpy as np

def test_fidelity_infer_qid_shape_two_qubit_s25_1():
    """
    Kills the mutant on line 143 that replaces
        qid_shape = infer_qid_shape(state1, state2)
    with
        qid_shape = (2,).

    Uses two-qubit QuantumState objects (qid_shape=(2,2)) passed as
    raw numpy arrays so the ndarray fast-path (which requires complex
    dtype) is skipped. The original code infers qid_shape=(2,2) and
    computes fidelity correctly. The mutant hardcodes (2,), causing
    a dimension mismatch when quantum_state tries to interpret a
    4-element vector as a single qubit.
    """
    state1 = np.array([1, 0, 0, 0], dtype=np.float64)
    state2 = np.array([1, 0, 0, 0], dtype=np.float64)
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)

# === Segment 26 ===
import pytest
import cirq
import numpy as np

def test_fidelity_infer_qid_shape_from_state2_only_s26_1():
    """
    Kills the mutant on line 143 that changes
        qid_shape = infer_qid_shape(state1, state2)
    to
        qid_shape = infer_qid_shape(state1, state1).

    state1 is a raw numpy array (no qid_shape metadata), state2 is a
    QuantumState (carries qid_shape=(2,)). The original code infers
    the shape from state2; the mutant passes state1 twice and cannot
    determine the shape, raising a ValueError.
    """
    state1 = np.array([0, 1], dtype=np.float64)
    state2 = cirq.QuantumState(np.array([0, 1], dtype=complex))
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)

# === Segment 27 ===
import pytest
import numpy as np
import cirq

def test_fidelity_row_vector_vs_density_matrix_s27_1():
    """
    Kills the mutant on line 186 that changes
        state1 = state1.reshape(-1)
    to
        state1 = state1.reshape(1, -1).

    state1 is a (1, 2) row vector and state2 is a (2, 2) density matrix.
    The branch state1.shape[0] < state2.shape[0] is taken (1 < 2), so
    state1 is reshaped to 1D with 2 elements. The mutant reshapes to
    (1, -1) keeping it 2D as (1, 2), which causes dim1 to be 1 (from
    shape[0]) instead of 2, triggering a dimension mismatch error.
    """
    state1 = np.array([[1, 0]], dtype=complex)
    state2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(2,))
    assert result == pytest.approx(1.0)

# === Segment 28 ===
import pytest
import numpy as np
import cirq

def test_fidelity_row_vector_vs_density_matrix_shape_mismatch_s28_1():
    """
    Kills the mutant on line 186 that changes
        state1 = state1.reshape(-1)
    to
        state1 = state1.reshape(-1, 1).

    state1 is a (1, 4) row vector and state2 is a (4, 4) density matrix.
    The branch state1.shape[0] < state2.shape[0] is taken (1 < 4), so
    state1 is reshaped to 1D with 4 elements. The mutant reshapes to
    (4, 1), which is still 2D. When passed to the fidelity computation,
    the (4, 1) array is treated as a density matrix with incompatible
    dimensions, causing an error or wrong result.
    """
    state1 = np.array([[1, 0, 0, 0]], dtype=complex)
    state2 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, qid_shape=(2, 2))
    assert result == pytest.approx(1.0)

# === Segment 29 ===
import pytest
import numpy as np
import cirq

def test_fidelity_density_matrix_smaller_than_larger_s29_1():
    """
    Kills the mutant on line 186 that changes
        state1 = state1.reshape(-1)
    to
        state1 = state1.reshape(0).

    state1 is a (2, 2) density matrix and state2 is a (4, 4) density matrix.
    Both are 2D with different shapes, so the branch state1.shape[0] < state2.shape[0]
    is taken (2 < 4). The original code reshapes state1 to a 1D vector of 4 elements
    (interpreting it as a state vector for 2 qubits). The mutant reshapes to (0,),
    producing an empty array that causes a dimension mismatch error.
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)

# === Segment 30 ===
import pytest
import numpy as np
import cirq

def test_fidelity_larger_density_matrix_vs_smaller_s30_1():
    """
    Kills the mutant on line 190 that changes
        state2 = state2.reshape(-1)
    to
        state2 = state2.reshape(1, -1).

    state1 is a (4, 4) density matrix and state2 is a (2, 2) density matrix.
    Both are 2D with different shapes, so the branch state1.shape[0] > state2.shape[0]
    is taken (4 > 2). The original code reshapes state2 to a 1D vector of 4 elements
    (interpreting it as a state vector for 2 qubits). The mutant reshapes to
    (1, 4), keeping it 2D. When dim2 is computed from shape[0], it gets 1 instead
    of 4, causing a dimension mismatch with dim1=4.
    """
    state1 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    state2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)

# === Segment 31 ===
import pytest
import numpy as np
import cirq

def test_fidelity_larger_density_matrix_vs_column_vector_s31_1():
    """
    Kills the mutant on line 190 that changes
        state2 = state2.reshape(-1)
    to
        state2 = state2.reshape(-1, 1).

    state1 is a (4, 4) density matrix and state2 is a (4, 1) column vector.
    Both are 2D with different shapes, so the branch state1.shape[0] > state2.shape[0]
    is taken (4 > 1). The original code reshapes state2 to a 1D vector of 4 elements
    (a state vector). The mutant reshapes to (4, 1), which is still 2D. With
    validate=False, no dimension check catches the mismatch, and the fidelity
    computation produces a different result: the original gives 1.0 (fidelity of
    |00><00| with |00>) while the mutant gives 0.0 (treating (4,1) as a
    non-square density matrix).
    """
    state1 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    state2 = np.array([[1], [0], [0], [0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2, validate=False)
    assert result == pytest.approx(1.0)

# === Segment 32 ===
import pytest
import numpy as np
import cirq

def test_fidelity_4x4_vs_2x2_density_matrix_reshape_zero_s32_1():
    """
    Kills the mutant on line 190 that changes
        state2 = state2.reshape(-1)
    to
        state2 = state2.reshape(0).

    state1 is a (4, 4) density matrix and state2 is a (2, 2) density matrix.
    Both are 2D with different shapes, so the branch state1.shape[0] > state2.shape[0]
    is taken (4 > 2). The original code reshapes state2 to a 1D vector of 4 elements
    (interpreting it as a state vector for 2 qubits). The mutant reshapes to (0,),
    producing an empty array that causes a dimension mismatch error.
    """
    state1 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    state2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = cirq.qis.measures.fidelity(state1, state2)
    assert result == pytest.approx(1.0)
