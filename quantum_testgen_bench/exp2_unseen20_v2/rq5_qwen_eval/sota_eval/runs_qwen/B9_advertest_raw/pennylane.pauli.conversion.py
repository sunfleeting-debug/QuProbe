# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, pauli_decompose, pauli_sentence, is_pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliSentence, PauliWord
from pennylane.ops import Identity, PauliX, PauliY, PauliZ, Prod, SProd, Sum

def test_validate_and_normalize_basic_s0_1():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_validate_and_normalize_custom_wire_order_s0_2():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[5, 3, 7])
    assert num_qubits == 3
    assert list(wire_order) == [5, 3, 7]

def test_validate_and_normalize_non_square_raises_s0_3():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_and_normalize_empty_sparse_raises_s0_4():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_and_normalize_non_power_of_two_raises_s0_5():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_and_normalize_wire_order_mismatch_raises_s0_6():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_and_normalize_single_qubit_s0_7():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]

def test_validate_and_normalize_large_power_of_two_s0_8():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((16, 16))
    assert num_qubits == 4
    assert list(wire_order) == [0, 1, 2, 3]

def test_validate_sparse_matrix_shape_valid_s0_9():
    _validate_sparse_matrix_shape((4, 4))

def test_validate_sparse_matrix_shape_empty_raises_s0_10():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_matrix_shape_non_square_raises_s0_11():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_validate_sparse_matrix_shape_non_power_of_two_raises_s0_12():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_validate_sparse_matrix_shape_1x1_s0_13():
    _validate_sparse_matrix_shape((1, 1))

def test_check_hermitian_sparse_hermitian_s0_14():
    H = sps.csr_matrix(np.array([[1, 0], [0, 1]], dtype=complex))
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_not_hermitian_s0_15():
    H = sps.csr_matrix(np.array([[1, 1 + 1j], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_complex_hermitian_s0_16():
    H = sps.csr_matrix(np.array([[2, 1j], [-1j, 3]], dtype=complex))
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_zero_matrix_s0_17():
    H = sps.csr_matrix(np.zeros((4, 4), dtype=complex))
    _check_hermitian_sparse(H)

def test_pauli_decompose_identity_1q_s0_18():
    H = np.eye(2, dtype=complex)
    result = pauli_decompose(H)
    assert isinstance(result, qp.Hamiltonian)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_pauli_x_s0_19():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_pauli_y_s0_20():
    H = np.array([[0, -1j], [1j, 0]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_pauli_z_s0_21():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_2q_hermitian_s0_22():
    H = np.array([[2, 1, 0, 0], [1, -1, 0.5, 0], [0, 0.5, 0, 1], [0, 0, 1, 3]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_pauli_sentence_output_s0_23():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_pauli_decompose_hide_identity_s0_24():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, hide_identity=True)
    for op in result.operations:
        assert not isinstance(op, Identity)

def test_pauli_decompose_non_hermitian_raises_s0_25():
    H = np.array([[1, 1 + 1j], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_pauli_decompose_skip_hermitian_check_s0_26():
    H = np.array([[1, 1 + 1j], [0, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    assert isinstance(result, qp.Hamiltonian)

def test_pauli_decompose_sparse_hermitian_s0_27():
    H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed.toarray(), H.toarray(), atol=1e-10)

def test_pauli_decompose_sparse_pauli_sentence_s0_28():
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_pauli_decompose_sparse_non_hermitian_raises_s0_29():
    H = sps.csr_matrix(np.array([[1, 1 + 1j], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_pauli_decompose_sparse_empty_raises_s0_30():
    H = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_pauli_decompose_sparse_non_power_of_two_raises_s0_31():
    H = sps.csr_matrix(np.eye(3))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_pauli_decompose_wire_order_s0_32():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, wire_order=[5])
    assert isinstance(result, qp.Hamiltonian)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_3q_s0_33():
    H = np.diag([1, 2, 3, 4, 5, 6, 7, 8]).astype(complex)
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_1x1_matrix_s0_34():
    H = np.array([[5.0 + 0j]])
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_sparse_1x1_s0_35():
    H = sps.csr_matrix(np.array([[3.0 + 0j]]))
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed.toarray(), H.toarray(), atol=1e-10)

def test_pauli_decompose_real_symmetric_s0_36():
    H = np.array([[2, 1], [1, 3]], dtype=float)
    result = pauli_decompose(H)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.operations)))
    np.testing.assert_allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_coeffs_are_real_s0_37():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=True)
    for c in result.coeffs:
        assert abs(np.imag(c)) < 1e-10

def test_pauli_sentence_from_pauli_word_s0_38():
    pw = PauliWord({0: X, 1: Z})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert pw in result
    assert result[pw] == 1.0

def test_pauli_sentence_from_pauli_sentence_s0_39():
    ps = PauliSentence({PauliWord({0: X}): 2.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_pauli_sentence_from_paulix_s0_40():
    op = PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 1.0})
    assert result == expected

def test_pauli_sentence_from_pauliy_s0_41():
    op = PauliY(1)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({1: Y}): 1.0})
    assert result == expected

def test_pauli_sentence_from_pauliz_s0_42():
    op = PauliZ(2)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({2: Z}): 1.0})
    assert result == expected

def test_pauli_sentence_from_identity_s0_43():
    op = Identity(wires=0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({}): 1.0})
    assert result == expected

def test_pauli_sentence_from_prod_s0_44():
    op = Prod(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_pauli_sentence_from_sprod_s0_45():
    op = SProd(2.5, PauliX(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 2.5})
    assert result == expected

def test_pauli_sentence_from_sum_s0_46():
    op = Sum(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 2

def test_pauli_sentence_from_hamiltonian_s0_47():
    H = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(1)])
    result = pauli_sentence(H)
    assert isinstance(result, PauliSentence)
    assert len(result) == 2

def test_pauli_sentence_unsupported_op_raises_s0_48():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(op)

def test_pauli_sentence_from_sprod_negative_scalar_s0_49():
    op = SProd(-3.0, PauliY(2))
    result = pauli_sentence(op)
    expected = PauliSentence({PauliWord({2: Y}): -3.0})
    assert result == expected

def test_pauli_sentence_from_prod_three_factors_s0_50():
    op = Prod(PauliX(0), PauliY(1), PauliZ(2))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_pauli_sentence_dispatch_prod_with_sprod_s0_51():
    op = Prod(SProd(2.0, PauliX(0)), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_pauli_sentence_dispatch_sum_with_multiple_terms_s0_52():
    op = Sum(PauliX(0), PauliY(1), PauliZ(2))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 3

def test_pauli_sentence_dispatch_sprod_of_prod_s0_53():
    op = SProd(3.0, Prod(PauliX(0), PauliY(1)))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_is_pauli_sentence_true_for_paulix_s0_54():
    op = PauliX(0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_true_for_pauliy_s0_55():
    op = PauliY(0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_true_for_pauliz_s0_56():
    op = PauliZ(0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_true_for_identity_s0_57():
    op = Identity(wires=0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_true_for_prod_s0_58():
    op = Prod(PauliX(0), PauliZ(1))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_true_for_sprod_s0_59():
    op = SProd(2.0, PauliX(0))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_true_for_sum_s0_60():
    op = Sum(PauliX(0), PauliZ(1))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_false_for_rx_s0_61():
    op = qp.RX(0.5, wires=0)
    assert is_pauli_sentence(op) is False

def test_is_pauli_sentence_false_for_cnot_s0_62():
    op = qp.CNOT(wires=[0, 1])
    assert is_pauli_sentence(op) is False

def test_is_pauli_sentence_true_for_hamiltonian_s0_63():
    H = qp.Hamiltonian([1.0], [PauliX(0)])
    assert is_pauli_sentence(H) is True
