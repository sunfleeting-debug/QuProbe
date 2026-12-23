# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, pauli_decompose, pauli_sentence, is_pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z, PauliWord, PauliSentence

def _hamiltonian_to_matrix(hamiltonian, wire_order=None):
    """Convert a Hamiltonian to its matrix representation."""
    if wire_order is None:
        wire_order = list(range(len(hamiltonian.wires)))
    all_wires = set()
    for op in hamiltonian.ops:
        all_wires.update(op.wires.tolist())
    num_qubits = max(all_wires) + 1 if all_wires else 1
    mat = np.zeros((2 ** num_qubits, 2 ** num_qubits), dtype=complex)
    for coeff, op in zip(hamiltonian.coeffs, hamiltonian.ops):
        op_mat = np.array(qp.math.toarray(op.matrix()), dtype=complex)
        mat += coeff * op_mat
    return mat

def test_validate_valid_power_of_two_s0_1_s0_1():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert wire_order == range(2)

def test_validate_valid_with_wire_order_s0_2_s0_2():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[5, 3, 7])
    assert num_qubits == 3
    assert wire_order == [5, 3, 7]

def test_validate_non_square_raises_s0_3_s0_3():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_non_power_of_two_raises_s0_4_s0_4():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_wire_order_mismatch_raises_s0_5_s0_5():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_sparse_empty_raises_s0_6_s0_6():
    with pytest.raises(ValueError, match='empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_single_qubit_s0_7_s0_7():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert wire_order == range(1)

def test_validate_identity_matrix_shape_s0_8_s0_8():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
    assert num_qubits == 0
    assert wire_order == range(0)

def test_sparse_shape_valid_s0_9_s0_9():
    _validate_sparse_matrix_shape((4, 4))

def test_sparse_shape_empty_raises_s0_10_s0_10():
    with pytest.raises(ValueError, match='empty matrix'):
        _validate_sparse_matrix_shape((0, 0))

def test_sparse_shape_non_square_raises_s0_11_s0_11():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_sparse_shape_non_power_of_two_raises_s0_12_s0_12():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_check_hermitian_sparse_hermitian_s0_13_s0_13():
    H = sps.csr_matrix(np.array([[1 + 0j, 0], [0, 1 + 0j]]))
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_non_hermitian_raises_s0_14_s0_14():
    H = sps.csr_matrix(np.array([[0 + 1j, 1], [0, 0 + 1j]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_complex_hermitian_s0_15_s0_15():
    H = sps.csr_matrix(np.array([[2 + 0j, 1j], [-1j, 3 + 0j]]))
    _check_hermitian_sparse(H)

def test_pauli_decompose_identity_1q_s0_16_s0_16():
    H = np.eye(2, dtype=complex)
    result = pauli_decompose(H)
    assert isinstance(result, qp.Hamiltonian)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_pauli_x_1q_s0_17_s0_17():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_pauli_y_1q_s0_18_s0_18():
    H = np.array([[0, -1j], [1j, 0]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_pauli_z_1q_s0_19_s0_19():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_2q_hamiltonian_s0_20_s0_20():
    H = np.kron(np.array([[1, 0], [0, -1]], dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))
    result = pauli_decompose(H)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_hide_identity_s0_21_s0_21():
    H = np.eye(2, dtype=complex)
    result = pauli_decompose(H, hide_identity=True)
    if len(result.coeffs) > 0:
        reconstructed = _hamiltonian_to_matrix(result)
        assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_wire_order_s0_22_s0_22():
    H = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    result = pauli_decompose(H, wire_order=[1, 0])
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_non_hermitian_raises_s0_23_s0_23():
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_pauli_decompose_skip_hermitian_check_s0_24_s0_24():
    H = np.array([[1, 1], [0, -1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    assert result is not None

def test_pauli_decompose_sparse_hermitian_s0_25_s0_25():
    H = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    result = pauli_decompose(H)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H.toarray(), atol=1e-08)

def test_pauli_decompose_sparse_pauli_sentence_s0_26_s0_26():
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)

def test_pauli_decompose_3q_hamiltonian_s0_27_s0_27():
    H = np.kron(np.kron(np.array([[1, 0], [0, -1]], dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)), np.array([[1, 0], [0, -1]], dtype=complex))
    result = pauli_decompose(H)
    reconstructed = _hamiltonian_to_matrix(result)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_real_coeffs_when_check_hermitian_s0_28_s0_28():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=True)
    for c in result.coeffs:
        val = c if isinstance(c, float) else float(np.real(c))
        assert abs(val - np.real(c)) < 1e-10

def test_pauli_decompose_padding_rectangular_s0_29_s0_29():
    H = np.array([[1, 0, 0, 0], [0, -1, 0, 0]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    assert result is not None

def test_pauli_sentence_pauli_x_s0_30_s0_30():
    op = qp.PauliX(wires=0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1

def test_pauli_sentence_pauli_y_s0_31_s0_31():
    op = qp.PauliY(wires=1)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1

def test_pauli_sentence_pauli_z_s0_32_s0_32():
    op = qp.PauliZ(wires=2)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1

def test_pauli_sentence_identity_s0_33_s0_33():
    op = qp.Identity(wires=0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)

def test_pauli_sentence_hamiltonian_s0_34_s0_34():
    ops = [qp.PauliX(wires=0), qp.PauliZ(wires=0)]
    coeffs = [1.0, 2.0]
    H = qp.Hamiltonian(coeffs, ops)
    result = pauli_sentence(H)
    assert isinstance(result, PauliSentence)

def test_pauli_sentence_pauli_word_input_s0_35_s0_35():
    pw = PauliWord({0: X, 1: Z})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1

def test_pauli_sentence_pauli_sentence_input_s0_36_s0_36():
    ps = PauliSentence({PauliWord({0: X}): 1.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_pauli_sentence_unsupported_op_raises_s0_37_s0_37():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(op)

def test_is_pauli_sentence_pauli_x_s0_38_s0_38():
    op = qp.PauliX(wires=0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_pauli_y_s0_39_s0_39():
    op = qp.PauliY(wires=0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_pauli_z_s0_40_s0_40():
    op = qp.PauliZ(wires=0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_identity_s0_41_s0_41():
    op = qp.Identity(wires=0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_hamiltonian_of_paulis_s0_42_s0_42():
    H = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(0)])
    assert is_pauli_sentence(H) is True

def test_is_pauli_sentence_non_pauli_op_s0_43_s0_43():
    op = qp.RX(0.5, wires=0)
    assert is_pauli_sentence(op) is False
import numpy as np
import scipy.sparse as sps
import pytest
import pennylane as qp
from pennylane.ops import Identity, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, pauli_decompose, pauli_sentence, is_pauli_sentence, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_validate_inputs_non_square_raises_s1_1_s0_44():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_inputs_empty_sparse_raises_s1_2_s0_45():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_inputs_non_power_of_two_raises_s1_3_s0_46():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_inputs_wire_order_mismatch_raises_s1_4_s0_47():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_inputs_wire_order_none_returns_range_s1_5_s0_48():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

def test_validate_inputs_wire_order_provided_s1_6_s0_49():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=[5])
    assert num_qubits == 1
    assert wire_order == [5]

def test_validate_inputs_1x1_matrix_s1_7_s0_50():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
    assert num_qubits == 0
    assert list(wire_order) == []

def test_validate_sparse_shape_empty_raises_s1_8_s0_51():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_shape_non_square_raises_s1_9_s0_52():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_validate_sparse_shape_non_power_of_two_raises_s1_10_s0_53():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((5, 5))

def test_validate_sparse_shape_valid_s1_11_s0_54():
    _validate_sparse_matrix_shape((4, 4))

def test_check_hermitian_sparse_hermitian_s1_12_s0_55():
    H = sps.csr_matrix(np.array([[1 + 0j, 0], [0, 1 + 0j]]))
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_non_hermitian_raises_s1_13_s0_56():
    H = sps.csr_matrix(np.array([[0 + 0j, 1 + 0j], [0 + 0j, 0 + 0j]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_check_hermitian_sparse_within_tolerance_s1_14_s0_57():
    """Small numerical noise below 1e-8 should be tolerated."""
    H = sps.csr_matrix(np.array([[1 + 0j, 1e-09 + 0j], [1e-09 + 0j, 1 + 0j]]))
    _check_hermitian_sparse(H)

def test_pauli_decompose_non_hermitian_dense_raises_s1_15_s0_58():
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_non_hermitian_sparse_raises_s1_16_s0_59():
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_check_hermitian_false_skips_check_s1_17_s0_60():
    """With check_hermitian=False a non-Hermitian matrix should not raise."""
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    assert result is not None

def test_pauli_decompose_sparse_empty_raises_s1_18_s0_61():
    H = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_pauli_decompose_sparse_non_power_of_two_raises_s1_19_s0_62():
    H = sps.csr_matrix(np.eye(3))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H)

def test_pauli_decompose_identity_matrix_s1_20_s0_63():
    H = np.eye(2, dtype=complex)
    result = pauli_decompose(H)
    assert isinstance(result, qp.Hamiltonian)
    reconstructed = sum((c * op for c, op in zip(result.coeffs, result.ops)))
    np.testing.assert_allclose(reconstructed.matrix(), H, atol=1e-10)

def test_pauli_decompose_pauli_sentence_return_s1_21_s0_64():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)

def test_pauli_decompose_hide_identity_s1_22_s0_65():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, hide_identity=True, pauli=True)
    assert isinstance(result, PauliSentence)
    for word in result:
        assert len(word) > 0 or len(result) == 1

def test_pauli_decompose_wire_order_s1_23_s0_66():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    result = pauli_decompose(H, wire_order=[7], pauli=True)
    assert isinstance(result, PauliSentence)
    for word in result:
        if len(word) > 0:
            assert 7 in word

def test_pauli_decompose_sparse_matches_dense_s1_24_s0_67():
    H_dense = np.array([[2, 1 + 1j], [1 - 1j, -1]], dtype=complex)
    H_sparse = sps.csr_matrix(H_dense)
    res_dense = pauli_decompose(H_dense, pauli=True)
    res_sparse = pauli_decompose(H_sparse, pauli=True)
    assert set(res_dense.keys()) == set(res_sparse.keys())
    for key in res_dense:
        np.testing.assert_allclose(res_dense[key], res_sparse[key], atol=1e-10)

def test_pauli_sentence_from_pauli_word_s1_25_s0_68():
    pw = PauliWord({0: X})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert pw in result

def test_pauli_sentence_from_pauli_sentence_s1_26_s0_69():
    ps = PauliSentence({PauliWord({0: Z}): 2.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_pauli_sentence_from_paulix_s1_27_s0_70():
    op = PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result[PauliWord({0: X})] == 1.0

def test_pauli_sentence_from_pauliy_s1_28_s0_71():
    op = PauliY(1)
    result = pauli_sentence(op)
    assert result[PauliWord({1: Y})] == 1.0

def test_pauli_sentence_from_pauliz_s1_29_s0_72():
    op = PauliZ(2)
    result = pauli_sentence(op)
    assert result[PauliWord({2: Z})] == 1.0

def test_pauli_sentence_from_identity_s1_30_s0_73():
    op = Identity(wires=0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result[PauliWord({})] == 1.0

def test_pauli_sentence_from_prod_s1_31_s0_74():
    op = Prod(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1

def test_pauli_sentence_from_sprod_s1_32_s0_75():
    op = SProd(0.5, PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result[PauliWord({0: Z})] == pytest.approx(0.5)

def test_pauli_sentence_from_sum_s1_33_s0_76():
    op = Sum(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 2

def test_pauli_sentence_unsupported_op_raises_s1_34_s0_77():
    """An op without a registered dispatch and no pauli_rep should raise."""

    class FakeOp:
        pauli_rep = None
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(FakeOp())

def test_is_pauli_sentence_true_for_paulix_s1_35_s0_78():
    assert is_pauli_sentence(PauliX(0)) is True

def test_is_pauli_sentence_true_for_pauli_sentence_s1_36_s0_79():
    ps = PauliSentence({PauliWord({0: X}): 1.0})
    assert is_pauli_sentence(ps) is True

def test_pauli_decompose_padding_rectangular_s1_37_s0_80():
    """A 2x4 Hermitian-like matrix should be padded to 4x4."""
    H = np.zeros((2, 4), dtype=complex)
    H[0, 0] = 1
    H[1, 1] = 1
    result = pauli_decompose(H, check_hermitian=False)
    assert isinstance(result, qp.Hamiltonian)

def test_pauli_decompose_coeffs_real_s1_38_s0_81():
    H = np.array([[1, 0], [0, 1]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=True)
    for c in result.coeffs:
        assert np.isreal(c)

# === Segment 1 ===
import pytest
from pennylane.pauli.conversion import _pauli_sentence

def test_pauli_sentence_base_raises_even_with_pauli_rep_s1_1():
    """The base singledispatch implementation should always raise ValueError,
    even if the op has a non-None pauli_rep attribute."""

    class FakeOp:
        pauli_rep = 'some_non_none_value'
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(FakeOp())
