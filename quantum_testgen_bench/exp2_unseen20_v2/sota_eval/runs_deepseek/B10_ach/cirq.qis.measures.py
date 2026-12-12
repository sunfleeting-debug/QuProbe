# === Segment 0 ===
import numpy as np
import pytest
import cirq

def test_fidelity_int_states_equal_s0_1_s0_1():
    assert cirq.fidelity(0, 0) == 1.0
    assert cirq.fidelity(1, 1) == 1.0
    assert cirq.fidelity(0, 1) == 0.0
    assert cirq.fidelity(3, 2) == 0.0

def test_fidelity_int_states_with_qid_shape_s0_2_s0_2():
    assert cirq.fidelity(0, 0, qid_shape=(2, 2)) == 1.0
    assert cirq.fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    assert cirq.fidelity(0, 3, qid_shape=(2, 2)) == 0.0

def test_fidelity_int_state_invalid_negative_s0_3_s0_3():
    with pytest.raises(ValueError, match='non-negative'):
        cirq.fidelity(-1, 0)

def test_fidelity_int_state_out_of_range_s0_4_s0_4():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        cirq.fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_product_states_s0_5_s0_5():
    a = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    b = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    assert cirq.fidelity(a, b) == pytest.approx(1.0)
    c = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ONE})
    assert cirq.fidelity(a, c) == pytest.approx(0.0)

def test_fidelity_product_states_mismatched_lengths_s0_6_s0_6():
    a = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    b = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO, cirq.LineQubit(1): cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        cirq.fidelity(a, b)

def test_fidelity_state_vectors_s0_7_s0_7():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0], dtype=np.complex128)
    assert cirq.fidelity(a, b) == pytest.approx(1.0)
    c = np.array([0.0, 1.0], dtype=np.complex128)
    assert cirq.fidelity(a, c) == pytest.approx(0.0)

def test_fidelity_state_vector_and_density_matrix_s0_8_s0_8():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert cirq.fidelity(a, rho) == pytest.approx(1.0)
    assert cirq.fidelity(rho, a) == pytest.approx(1.0)

def test_fidelity_density_matrices_s0_9_s0_9():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    sigma = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert cirq.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)
    assert cirq.fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_quantum_state_objects_s0_10_s0_10():
    a = cirq.quantum_state(np.array([1.0, 0.0], dtype=np.complex128))
    b = cirq.quantum_state(np.array([1.0, 0.0], dtype=np.complex128))
    assert cirq.fidelity(a, b) == pytest.approx(1.0)

def test_fidelity_mismatched_dimensions_s0_11_s0_11():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        cirq.fidelity(a, b)

def test_fidelity_invalid_qid_shape_dimension_s0_12_s0_12():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        cirq.fidelity(a, b, qid_shape=(2, 2))

def test_fidelity_validate_false_skips_checks_s0_13_s0_13():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0], dtype=np.complex128)
    assert cirq.fidelity(a, b, validate=False) == pytest.approx(1.0)

def test_von_neumann_entropy_pure_state_vector_s0_14_s0_14():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    assert cirq.von_neumann_entropy(a) == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_s0_15_s0_15():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert cirq.von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_pure_density_matrix_s0_16_s0_16():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert cirq.von_neumann_entropy(rho) == pytest.approx(0.0)

def test_von_neumann_entropy_bell_state_s0_17_s0_17():
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    rho = np.outer(bell, bell.conj())
    assert cirq.von_neumann_entropy(rho) == pytest.approx(0.0)

def test_von_neumann_entropy_quantum_state_density_matrix_s0_18_s0_18():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    assert cirq.von_neumann_entropy(qs) == pytest.approx(1.0)

def test_von_neumann_entropy_with_qid_shape_s0_19_s0_19():
    rho = np.eye(4, dtype=np.complex128) / 4
    assert cirq.von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)

def test_entanglement_fidelity_identity_channel_s0_20_s0_20():
    q = cirq.LineQubit(0)
    op = cirq.I(q)
    assert cirq.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_depolarizing_channel_s0_21_s0_21():
    q = cirq.LineQubit(0)
    op = cirq.depolarize(0.0).on(q)
    assert cirq.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_two_qubit_identity_s0_22_s0_22():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.IdentityGate(2).on(q0, q1)
    assert cirq.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_bit_flip_channel_s0_23_s0_23():
    q = cirq.LineQubit(0)
    op = cirq.bit_flip(0.0).on(q)
    assert cirq.entanglement_fidelity(op) == pytest.approx(1.0)

def test_fidelity_same_density_matrix_2x2_s0_24_s0_24():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    assert cirq.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_orthogonal_state_vectors_s0_25_s0_25():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    assert cirq.fidelity(a, b) == pytest.approx(0.0)

def test_fidelity_superposition_state_vectors_s0_26_s0_26():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert cirq.fidelity(a, b) == pytest.approx(0.5)
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_fidelity_int_states_negative_raises_s1_1_s0_27():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures.fidelity(-1, 0)

def test_fidelity_int_states_out_of_range_raises_s1_2_s0_28():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_int_states_validate_false_skips_checks_s1_3_s0_29():
    assert measures.fidelity(100, 100, qid_shape=(2,), validate=False) == 1.0
    assert measures.fidelity(100, 101, qid_shape=(2,), validate=False) == 0.0

def test_fidelity_int_states_equal_and_unequal_s1_4_s0_30():
    assert measures.fidelity(0, 0) == 1.0
    assert measures.fidelity(0, 1) == 0.0
    assert measures.fidelity(2, 2, qid_shape=(2, 2)) == 1.0

def test_fidelity_product_state_mismatched_lengths_raises_s1_5_s0_31():
    p1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    p2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO, cirq.LineQubit(1): cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(p1, p2)

def test_fidelity_product_state_invalid_qid_shape_raises_s1_6_s0_32():
    p1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    p2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures.fidelity(p1, p2, qid_shape=(3,))

def test_fidelity_product_state_validate_false_skips_shape_check_s1_7_s0_33():
    p1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    p2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    assert measures.fidelity(p1, p2, qid_shape=(3,), validate=False) == 1.0

def test_fidelity_product_state_orthogonal_s1_8_s0_34():
    p1 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
    p2 = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ONE})
    assert measures.fidelity(p1, p2) == 0.0

def test_fidelity_numpy_arrays_ambiguous_qid_shape_raises_s1_9_s0_35():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(rho, rho)

def test_fidelity_numpy_arrays_mismatched_dimensions_raises_s1_10_s0_36():
    v1 = np.array([1, 0, 0], dtype=np.complex128)
    v2 = np.array([1, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(v1, v2)

def test_fidelity_numpy_arrays_invalid_dimension_for_qid_shape_raises_s1_11_s0_37():
    v1 = np.array([1, 0, 0], dtype=np.complex128)
    v2 = np.array([1, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(v1, v2, qid_shape=(2,))

def test_fidelity_numpy_arrays_validate_false_skips_checks_s1_12_s0_38():
    v1 = np.array([1, 0, 0], dtype=np.complex128)
    v2 = np.array([1, 0, 0], dtype=np.complex128)
    assert measures.fidelity(v1, v2, qid_shape=(2,), validate=False) == pytest.approx(1.0)

def test_fidelity_numpy_arrays_reshape_high_dim_s1_13_s0_39():
    v1 = np.array([1, 0, 0, 0], dtype=np.complex128).reshape(2, 2, 1)
    v2 = np.array([1, 0, 0, 0], dtype=np.complex128).reshape(2, 2, 1)
    assert measures.fidelity(v1, v2) == pytest.approx(1.0)

def test_fidelity_numpy_arrays_density_matrix_vs_vector_s1_14_s0_40():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    v = np.array([1, 0], dtype=np.complex128)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)
    assert measures.fidelity(v, rho) == pytest.approx(1.0)

def test_fidelity_numpy_arrays_density_matrix_vs_density_matrix_s1_15_s0_41():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    sigma = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    assert measures.fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_numpy_arrays_different_sized_density_matrices_s1_16_s0_42():
    rho = np.eye(2, dtype=np.complex128) / 2
    sigma = np.eye(4, dtype=np.complex128) / 4
    result = measures.fidelity(rho, sigma, validate=False)
    assert 0.0 <= result <= 1.0

def test_fidelity_infer_qid_shape_failure_raises_s1_17_s0_43():

    class Weird:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        measures.fidelity(Weird(), Weird())

def test_fidelity_state_vector_vs_density_matrix_s1_18_s0_44():
    v = np.array([1, 0], dtype=np.complex128)
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert measures.fidelity(v, rho) == pytest.approx(1.0)

def test_von_neumann_entropy_pure_state_zero_s1_19_s0_45():
    assert measures.von_neumann_entropy(np.array([1, 0], dtype=np.complex128)) == 0.0

def test_von_neumann_entropy_maximally_mixed_s1_20_s0_46():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_invalid_density_matrix_raises_s1_21_s0_47():
    rho = np.array([[2, 0], [0, 0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        measures.von_neumann_entropy(rho)

def test_von_neumann_entropy_quantum_state_density_matrix_s1_22_s0_48():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == pytest.approx(1.0)

def test_von_neumann_entropy_quantum_state_pure_s1_23_s0_49():
    v = np.array([1, 0], dtype=np.complex128)
    qs = cirq.quantum_state(v, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == 0.0

def test_von_neumann_entropy_invalid_state_raises_s1_24_s0_50():
    with pytest.raises(ValueError):
        measures.von_neumann_entropy(np.array([1, 1], dtype=np.complex128))

def test_entanglement_fidelity_identity_channel_s1_25_s0_51():
    assert measures.entanglement_fidelity(cirq.I) == pytest.approx(1.0)

def test_entanglement_fidelity_two_qubit_identity_s1_26_s0_52():
    op = cirq.IdentityGate(2)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_bit_flip_channel_s1_27_s0_53():
    op = cirq.bit_flip(0.0)
    assert measures.entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_x_gate_s1_28_s0_54():
    assert measures.entanglement_fidelity(cirq.X) == pytest.approx(0.0)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_validate_product_state_qid_shape_length_matches_state_s1_1():
    state = cirq.ProductState({cirq.LineQubit(0): 0, cirq.LineQubit(1): 0})
    assert len(state) == 2
    measures._validate_product_state(state, qid_shape=(2, 2))

def test_validate_product_state_single_qubit_shape_s1_2():
    state = cirq.ProductState({cirq.LineQubit(0): 0})
    assert len(state) == 1
    measures._validate_product_state(state, qid_shape=(2,))
