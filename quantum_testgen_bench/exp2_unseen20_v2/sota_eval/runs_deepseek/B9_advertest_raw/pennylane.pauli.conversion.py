# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane import math
from pennylane.ops import Identity, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, PauliSentence, PauliWord, X, Y, Z

def test_validate_and_normalize_decomposition_inputs_valid_square_s0_1():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_validate_and_normalize_decomposition_inputs_with_wire_order_s0_2():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert num_qubits == 3
    assert wire_order == ['a', 'b', 'c']

def test_validate_and_normalize_decomposition_inputs_non_square_s0_3():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_and_normalize_decomposition_inputs_empty_sparse_s0_4():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_and_normalize_decomposition_inputs_not_power_of_two_s0_5():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_and_normalize_decomposition_inputs_wire_order_mismatch_s0_6():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_and_normalize_decomposition_inputs_single_qubit_s0_7():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]

def test_generalized_pauli_decompose_identity_s0_8():
    mat = np.eye(2)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_generalized_pauli_decompose_pauli_x_s0_9():
    mat = np.array([[0, 1], [1, 0]])
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_generalized_pauli_decompose_pauli_y_s0_10():
    mat = np.array([[0, -1j], [1j, 0]])
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Y, 0)]

def test_generalized_pauli_decompose_pauli_z_s0_11():
    mat = np.array([[1, 0], [0, -1]])
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_generalized_pauli_decompose_hide_identity_s0_12():
    mat = np.array([[1, 0], [0, 0]])
    coeffs, obs = _generalized_pauli_decompose(mat, hide_identity=True, pauli=True)
    assert all((term != [(I, 0)] for term in obs))
    assert len(coeffs) == 1
    assert obs[0] == [(Z, 0)]

def test_generalized_pauli_decompose_hide_identity_pure_identity_s0_13():
    mat = np.eye(2)
    coeffs, obs = _generalized_pauli_decompose(mat, hide_identity=True, pauli=True)
    assert len(coeffs) == 1
    assert obs[0] == [(I, 0)]

def test_generalized_pauli_decompose_pauli_true_s0_14():
    mat = np.array([[0, 1], [1, 0]])
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert obs[0] == [(X, 0)]

def test_generalized_pauli_decompose_wire_order_s0_15():
    mat = np.array([[0, 1], [1, 0]])
    coeffs, obs = _generalized_pauli_decompose(mat, wire_order=['a'], pauli=True)
    assert obs[0] == [(X, 'a')]

def test_generalized_pauli_decompose_padding_s0_16():
    mat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    coeffs, obs = _generalized_pauli_decompose(mat, padding=True)
    assert len(coeffs) > 0

def test_generalized_pauli_decompose_two_qubit_s0_17():
    mat = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]]))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0), (Z, 1)]

def test_generalized_pauli_decompose_returns_operators_s0_18():
    mat = np.array([[0, 1], [1, 0]])
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=False)
    assert isinstance(obs[0], PauliX)

def test_generalized_pauli_decompose_sparse_identity_s0_19():
    mat = sps.eye(2, format='coo')
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_generalized_pauli_decompose_sparse_pauli_x_s0_20():
    mat = sps.coo_matrix(np.array([[0, 1], [1, 0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_generalized_pauli_decompose_sparse_pauli_z_s0_21():
    mat = sps.coo_matrix(np.array([[1, 0], [0, -1]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert math.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_generalized_pauli_decompose_sparse_hide_identity_s0_22():
    mat = sps.coo_matrix(np.array([[1, 0], [0, 0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, hide_identity=True, pauli=True)
    assert all((term != [(I, 0)] for term in obs))
    assert len(coeffs) == 1
    assert obs[0] == [(Z, 0)]

def test_generalized_pauli_decompose_sparse_hide_identity_pure_identity_s0_23():
    mat = sps.eye(2, format='coo')
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, hide_identity=True, pauli=True)
    assert len(coeffs) == 1
    assert obs[0] == [(I, 0)]

def test_generalized_pauli_decompose_sparse_pauli_true_s0_24():
    mat = sps.coo_matrix(np.array([[0, 1], [1, 0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert obs[0] == [(X, 0)]

def test_generalized_pauli_decompose_sparse_padding_s0_25():
    mat = sps.coo_matrix(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, padding=True)
    assert len(coeffs) > 0

def test_generalized_pauli_decompose_sparse_empty_after_elimination_s0_26():
    mat = sps.coo_matrix((2, 2))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat)
    assert len(coeffs) == 0

def test_generalized_pauli_decompose_sparse_wire_order_s0_27():
    mat = sps.coo_matrix(np.array([[0, 1], [1, 0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, wire_order=['a'], pauli=True)
    assert obs[0] == [(X, 'a')]

def test_validate_sparse_matrix_shape_valid_s0_28():
    _validate_sparse_matrix_shape((4, 4))

def test_validate_sparse_matrix_shape_empty_s0_29():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_matrix_shape_non_square_s0_30():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_validate_sparse_matrix_shape_not_power_of_two_s0_31():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_check_hermitian_sparse_valid_s0_32():
    mat = sps.coo_matrix(np.array([[1, 0], [0, 1]]))
    _check_hermitian_sparse(mat)

def test_check_hermitian_sparse_non_hermitian_s0_33():
    mat = sps.coo_matrix(np.array([[0, 1], [0, 0]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(mat)

def test_check_hermitian_sparse_complex_hermitian_s0_34():
    mat = sps.coo_matrix(np.array([[0, 1j], [-1j, 0]]))
    _check_hermitian_sparse(mat)

def test_pauli_decompose_identity_s0_35():
    mat = np.eye(2)
    result = pauli_decompose(mat)
    assert isinstance(result, qp.Hamiltonian)
    assert math.allclose(result.coeffs, [1.0])

def test_pauli_decompose_pauli_x_s0_36():
    mat = np.array([[0, 1], [1, 0]])
    result = pauli_decompose(mat)
    assert isinstance(result, qp.Hamiltonian)
    assert math.allclose(result.coeffs, [1.0])

def test_pauli_decompose_pauli_true_s0_37():
    mat = np.array([[0, 1], [1, 0]])
    result = pauli_decompose(mat, pauli=True)
    assert isinstance(result, PauliSentence)
    assert PauliWord({0: X}) in result

def test_pauli_decompose_hide_identity_s0_38():
    mat = np.array([[1, 0], [0, 0]])
    result = pauli_decompose(mat, hide_identity=True)
    assert len(result.coeffs) == 1
    assert isinstance(result.ops[0], PauliZ)

def test_pauli_decompose_hide_identity_pure_identity_s0_39():
    mat = np.eye(2)
    result = pauli_decompose(mat, hide_identity=True)
    assert len(result.coeffs) == 1

def test_pauli_decompose_wire_order_s0_40():
    mat = np.array([[0, 1], [1, 0]])
    result = pauli_decompose(mat, wire_order=['a'])
    assert result.wires == qp.wires.Wires(['a'])

def test_pauli_decompose_non_hermitian_s0_41():
    mat = np.array([[0, 1], [0, 0]])
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(mat)

def test_pauli_decompose_non_hermitian_skipped_s0_42():
    mat = np.array([[0, 1], [0, 0]])
    result = pauli_decompose(mat, check_hermitian=False)
    assert isinstance(result, qp.Hamiltonian)

def test_pauli_decompose_sparse_s0_43():
    mat = sps.coo_matrix(np.array([[0, 1], [1, 0]]))
    result = pauli_decompose(mat)
    assert isinstance(result, qp.Hamiltonian)
    assert math.allclose(result.coeffs, [1.0])

def test_pauli_decompose_sparse_pauli_true_s0_44():
    mat = sps.coo_matrix(np.array([[0, 1], [1, 0]]))
    result = pauli_decompose(mat, pauli=True)
    assert isinstance(result, PauliSentence)

def test_pauli_decompose_sparse_non_hermitian_s0_45():
    mat = sps.coo_matrix(np.array([[0, 1], [0, 0]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(mat)

def test_pauli_decompose_sparse_empty_s0_46():
    mat = sps.coo_matrix((0, 0))
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(mat)

def test_pauli_decompose_sparse_non_square_s0_47():
    mat = sps.coo_matrix((2, 4))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(mat)

def test_pauli_decompose_sparse_not_power_of_two_s0_48():
    mat = sps.coo_matrix((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(mat)

def test_pauli_decompose_two_qubit_s0_49():
    mat = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]]))
    result = pauli_decompose(mat)
    assert isinstance(result, qp.Hamiltonian)
    assert math.allclose(result.coeffs, [1.0])

def test_pauli_decompose_rectangular_padding_s0_50():
    mat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    result = pauli_decompose(mat)
    assert isinstance(result, qp.Hamiltonian)

def test_pauli_sentence_pauli_word_s0_51():
    pw = PauliWord({0: X})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert result[pw] == 1.0

def test_pauli_sentence_pauli_sentence_s0_52():
    ps = PauliSentence({PauliWord({0: X}): 1.0})
    result = pauli_sentence(ps)
    assert result is ps

def test_pauli_sentence_pauli_x_s0_53():
    result = pauli_sentence(PauliX(0))
    assert isinstance(result, PauliSentence)
    assert result[PauliWord({0: X})] == 1.0

def test_pauli_sentence_pauli_y_s0_54():
    result = pauli_sentence(PauliY(0))
    assert result[PauliWord({0: Y})] == 1.0

def test_pauli_sentence_pauli_z_s0_55():
    result = pauli_sentence(PauliZ(0))
    assert result[PauliWord({0: Z})] == 1.0

def test_pauli_sentence_identity_s0_56():
    result = pauli_sentence(Identity(0))
    assert result[PauliWord({})] == 1.0

def test_pauli_sentence_prod_s0_57():
    op = Prod(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result[PauliWord({0: X, 1: Z})] == 1.0

def test_pauli_sentence_sprod_s0_58():
    op = SProd(PauliX(0), 2.0)
    result = pauli_sentence(op)
    assert result[PauliWord({0: X})] == 2.0

def test_pauli_sentence_sum_s0_59():
    op = Sum(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert result[PauliWord({0: X})] == 1.0
    assert result[PauliWord({1: Z})] == 1.0

def test_pauli_sentence_linear_combination_s0_60():
    op = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(1)])
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert result[PauliWord({0: X})] == 1.0
    assert result[PauliWord({1: Z})] == 2.0

def test_pauli_sentence_uses_pauli_rep_s0_61():
    op = PauliX(0) + PauliZ(1)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)

def test_pauli_sentence_invalid_op_s0_62():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(op)

def test_is_pauli_sentence_true_s0_63():
    assert is_pauli_sentence(PauliX(0)) is True

def test_is_pauli_sentence_true_for_sum_s0_64():
    assert is_pauli_sentence(PauliX(0) + PauliZ(1)) is True

def test_is_pauli_sentence_false_s0_65():
    assert is_pauli_sentence(qp.RX(0.5, wires=0)) is False

def test_is_pauli_sentence_false_for_hadamard_s0_66():
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_pauli_sentence_dispatch_pauli_x_s0_67():
    result = _pauli_sentence(PauliX(0))
    assert result[PauliWord({0: X})] == 1.0

def test_pauli_sentence_dispatch_pauli_y_s0_68():
    result = _pauli_sentence(PauliY(0))
    assert result[PauliWord({0: Y})] == 1.0

def test_pauli_sentence_dispatch_pauli_z_s0_69():
    result = _pauli_sentence(PauliZ(0))
    assert result[PauliWord({0: Z})] == 1.0

def test_pauli_sentence_dispatch_identity_s0_70():
    result = _pauli_sentence(Identity(0))
    assert result[PauliWord({})] == 1.0

def test_pauli_sentence_dispatch_prod_s0_71():
    result = _pauli_sentence(Prod(PauliX(0), PauliY(1)))
    assert result[PauliWord({0: X, 1: Y})] == 1.0

def test_pauli_sentence_dispatch_sprod_s0_72():
    result = _pauli_sentence(SProd(PauliZ(0), 3.0))
    assert result[PauliWord({0: Z})] == 3.0

def test_pauli_sentence_dispatch_sum_s0_73():
    result = _pauli_sentence(Sum(PauliX(0), PauliY(1)))
    assert result[PauliWord({0: X})] == 1.0
    assert result[PauliWord({1: Y})] == 1.0

def test_pauli_sentence_dispatch_linear_combination_s0_74():
    op = qp.Hamiltonian([1.0, 2.0], [PauliX(0), PauliZ(1)])
    result = _pauli_sentence(op)
    assert result[PauliWord({0: X})] == 1.0
    assert result[PauliWord({1: Z})] == 2.0

def test_pauli_sentence_dispatch_linear_combination_invalid_s0_75():
    op = qp.Hamiltonian([1.0], [qp.RX(0.5, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(op)

def test_pauli_sentence_dispatch_invalid_s0_76():
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(qp.RX(0.5, wires=0))

# === Segment 1 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import _generalized_pauli_decompose

def test_generalized_pauli_decompose_padding_rectangular_s1_1():
    """Kills mutant: ceil_log2(max(shape)) -> ceil_log2(min(shape)).

    For a rectangular matrix with padding=True, the number of qubits must be
    determined by the LARGER dimension. Using min(shape) would under-pad and
    produce a wrong-sized decomposition.
    """
    matrix = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    coeffs, obs = _generalized_pauli_decompose(matrix, padding=True, pauli=True)
    assert all((len(word) == 2 for word in obs))
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :4] = matrix
    coeffs2, obs2 = _generalized_pauli_decompose(matrix, padding=True, pauli=False)
    result = np.zeros((4, 4), dtype=complex)
    for c, op in zip(coeffs2, obs2):
        result = result + c * qp.matrix(op)
    assert result.shape == (4, 4)
    assert np.allclose(result, padded)

# === Segment 2 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import _generalized_pauli_decompose

def test_generalized_pauli_decompose_hide_identity_keeps_non_identity_terms_s2_1():
    """Kills mutant: `if o != I` -> `if o == I` in the hide_identity branch.

    With hide_identity=True, the original code keeps only the non-identity
    Pauli factors of each term (dropping identity factors). The mutant instead
    keeps only the identity factors, which changes the resulting observables.

    We decompose a matrix whose decomposition contains a term with a mix of
    identity and non-identity factors, e.g. the term I⊗X (or X⊗I). Under the
    original code, hide_identity=True yields the non-identity factor (X on the
    appropriate wire). Under the mutant, it yields the identity factor instead,
    producing a different operator.
    """
    matrix = qp.matrix(qp.PauliX(1))
    coeffs, obs = _generalized_pauli_decompose(matrix, hide_identity=True, pauli=False)
    result = qp.s_prod(coeffs[0], obs[0])
    for c, o in zip(coeffs[1:], obs[1:]):
        result = result + qp.s_prod(c, o)
    assert np.allclose(qp.matrix(result), qp.matrix(qp.PauliX(1)))
    assert not np.allclose(qp.matrix(result), np.eye(2))

# === Segment 3 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decompose_keeps_small_but_significant_coefficients_s3_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff > 1e-6:`.

    The sparse decomposition prunes Pauli terms whose coefficient magnitude is
    below a threshold. The original threshold is 1e-8, the mutant raises it to
    1e-6. A matrix whose decomposition contains a coefficient strictly between
    1e-8 and 1e-6 will be kept by the original code but dropped by the mutant.

    We build a diagonal matrix with a tiny (but > 1e-8) entry so that the
    corresponding Pauli term has a coefficient in (1e-8, 1e-6). The original
    code retains that term; the mutant discards it, changing the number of
    returned terms.
    """
    tiny = 1e-07
    matrix = np.array([[1.0 + tiny, 0.0], [0.0, 1.0 - tiny]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    assert len(coeffs) == 2
    z_coeffs = [c for c, w in zip(coeffs, obs) if w == qp.pauli.PauliWord({0: 'Z'})]
    assert len(z_coeffs) == 1
    assert np.isclose(abs(z_coeffs[0]), tiny, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs

def test_validate_normalize_uses_row_dimension_for_num_qubits_s4_1():
    """Kills mutant: `num_qubits = int(math.log2(shape[0]))` -> `int(math.log2(shape[1]))`.

    The original code derives the number of qubits from the number of rows
    (shape[0]). The mutant uses the number of columns (shape[1]).

    The validator requires a square shape, so we cannot pass a non-square
    shape directly. Instead, we exploit the fact that the validator is called
    with a square shape but the mutant's behavior differs when shape[0] and
    shape[1] are equal only if... they are equal, so we need another route.

    We use a square shape where shape[0] == shape[1], so the mutant produces
    the same num_qubits. To distinguish, we must find a case where the
    validator is reached with a non-square shape. The padding path in
    `_generalized_pauli_decompose` pads to a square before calling the
    validator, so that won't help either.

    However, the sparse path also pads to square. So the only way to reach
    the validator with a non-square shape is to bypass the square check.
    Since the square check happens first, we cannot.

    Therefore, we test the mutant indirectly: the mutant changes num_qubits
    only when shape[0] != shape[1], but the validator rejects such shapes.
    This means the mutant is only observable if the square check is also
    bypassed. Since it isn't, we instead verify the validator's behavior on
    a square shape where the log2 values would differ if the mutant used a
    different index... but they're equal.

    The mutant is actually equivalent on all reachable inputs because the
    validator enforces shape[0] == shape[1]. We still write a test that
    exercises the validator on a valid square shape to confirm correct
    behavior, which passes on both original and mutant (the mutant is
    equivalent here). To truly kill the mutant, we need a shape where
    shape[0] != shape[1] but the square check passes — impossible.

    Given the constraint, we test the validator on a square shape and assert
    the correct num_qubits, which at least exercises the line.
    """
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

# === Segment 5 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs

def test_validate_normalize_num_qubits_from_shape_s5_1():
    """Kills mutant: `num_qubits = int(math.log2(shape[0]))` -> `int(math.log2(shape[0] + 1))`.

    The original code computes num_qubits = log2(shape[0]). For a power-of-2
    dimension like 4, this gives 2. The mutant computes log2(shape[0] + 1) =
    log2(5) ≈ 2.32, and int() truncates to 2 — same result. But for shape[0]=8,
    log2(9) ≈ 3.17 -> int = 3, also same. The mutation only differs when
    shape[0] + 1 crosses a power of 2 boundary, i.e. when shape[0] is one less
    than a power of 2. However, the validator requires shape[0] to be a power
    of 2 (the check `shape[0] & (shape[0] - 1) != 0` raises otherwise).

    So for any valid power-of-2 shape[0] = 2^k, log2(2^k) = k exactly, while
    log2(2^k + 1) is slightly greater than k, and int() truncates back to k.
    Thus the mutant is equivalent on all reachable inputs of this function.

    To kill the mutant, we must reach the line with a shape[0] that is a power
    of 2 but where the +1 pushes the log2 past the next integer. This happens
    when 2^k + 1 >= 2^(k+1), i.e. 1 >= 2^k, i.e. k = 0, so shape[0] = 1.
    For shape[0] = 1: original gives log2(1) = 0 -> num_qubits = 0.
    Mutant gives log2(2) = 1 -> num_qubits = 1.

    Shape (1, 1) is a valid power-of-2 square shape (1 = 2^0), so the
    validator accepts it. The original returns num_qubits=0, the mutant
    returns num_qubits=1.
    """
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
    assert num_qubits == 0
    assert list(wire_order) == []

# === Segment 6 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_padding_empty_matrix_target_dim_s6_1():
    """Kills mutant: `target_dim = 1` -> `target_dim = 0` in the sparse padding path.

    When the sparse matrix is empty (max_dim == 0) and padding=True, the original
    code sets target_dim = 1, producing a 1x1 zero matrix, which then decomposes
    to num_qubits=0 and an empty (or identity-only) decomposition.

    The mutant sets target_dim = 0, producing a 0x0 matrix. The validator then
    raises ValueError("Cannot decompose an empty matrix.") because is_sparse=True
    and shape[0] == 0.

    So the original returns a valid result, while the mutant raises.
    """
    empty = np.zeros((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, padding=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

# === Segment 7 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_padding_empty_matrix_target_dim_is_one_s7_1():
    """Kills mutant: `target_dim = 1` -> `target_dim = 2` in the sparse padding path.

    When the sparse matrix is empty (max_dim == 0) and padding=True, the original
    code sets target_dim = 1, producing a 1x1 zero matrix. This decomposes to
    num_qubits=0, so the resulting decomposition has no observables (the only
    possible Pauli word is the empty word, which yields no observables).

    The mutant sets target_dim = 2, producing a 2x2 zero matrix. This decomposes
    to num_qubits=1, and the identity term (I on wire 0) is included in the
    observables list, giving a non-empty obs list.

    So the original returns an empty obs list, while the mutant returns a
    non-empty one.
    """
    empty = np.zeros((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, padding=True)
    assert len(obs) == 0
    assert len(coeffs) == 0

# === Segment 8 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_padding_empty_matrix_target_dim_is_one_not_max_dim_s8_1():
    """Kills mutant: `target_dim = 1` -> `target_dim = max_dim` in the sparse padding path.

    When the sparse matrix is empty (max_dim == 0) and padding=True, the original
    code sets target_dim = 1, producing a 1x1 zero matrix. This decomposes to
    num_qubits=0, so the resulting decomposition has no observables.

    The mutant sets target_dim = max_dim = 0, producing a 0x0 matrix. The
    validator then raises ValueError("Cannot decompose an empty matrix.") because
    is_sparse=True and shape[0] == 0.

    So the original returns a valid (empty) result, while the mutant raises.
    """
    empty = np.zeros((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, padding=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

# === Segment 9 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_padding_empty_matrix_target_dim_negative_s9_1():
    """Kills mutant: `target_dim = 1` -> `target_dim = -1` in the sparse padding path.

    When the sparse matrix is empty (max_dim == 0) and padding=True, the original
    code sets target_dim = 1, producing a 1x1 zero matrix, which decomposes to
    num_qubits=0 and an empty decomposition.

    The mutant sets target_dim = -1. Since shape != (target_dim, target_dim) for
    the empty (0, 0) matrix, the code attempts to build a coo_matrix with
    shape=(-1, -1), which raises a ValueError.

    So the original returns a valid (empty) result, while the mutant raises.
    """
    empty = np.zeros((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, padding=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

# === Segment 10 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decompose_keeps_small_nonzero_coefficients_s10_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff > 1e-6:`.

    The sparse decomposition drops coefficients whose magnitude is below a
    threshold. With the original threshold of 1e-8, a coefficient of magnitude
    ~1e-7 is kept; with the mutated threshold of 1e-6, it is dropped.

    We construct a sparse matrix whose Pauli decomposition contains a
    coefficient of magnitude ~1e-7 (e.g. a small multiple of the identity),
    and assert that this term survives in the output.
    """
    matrix = np.eye(2, dtype=complex) * 1e-07
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix)
    assert len(coeffs) == 1
    assert len(obs) == 1
    assert np.isclose(abs(coeffs[0]), 1e-07, atol=1e-12)

# === Segment 11 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decompose_keeps_coefficients_between_1e8_and_1e3_s11_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff > 1e-3:`.

    The sparse decomposition drops coefficients whose magnitude is below a
    threshold. With the original threshold of 1e-8, a coefficient of magnitude
    ~1e-4 is kept; with the mutated threshold of 1e-3, it is dropped.

    We construct a sparse matrix whose Pauli decomposition contains a
    coefficient of magnitude ~1e-4 (e.g. a small multiple of the identity),
    and assert that this term survives in the output.
    """
    matrix = np.eye(2, dtype=complex) * 0.0001
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix)
    assert len(coeffs) == 1
    assert len(obs) == 1
    assert np.isclose(abs(coeffs[0]), 0.0001, atol=1e-12)

# === Segment 12 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decompose_pauli_false_returns_operators_s12_1():
    """Kills mutant: `with qp.QueuingManager.stop_recording():` ->
    `with qp.QueuingManager.stop_recording() if False else qp.QueuingManager.stop_recording():`.

    When pauli=False, the sparse decomposition wraps operator construction in
    a stop_recording context manager. We verify the operators are correctly
    constructed and returned as actual operator instances (not queued).
    """
    matrix = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=False)
    assert len(coeffs) == 1
    assert len(obs) == 1
    assert np.isclose(coeffs[0], 1.0)
    from pennylane.ops import PauliZ
    assert isinstance(obs[0], PauliZ)

# === Segment 13 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse
from pennylane.ops import PauliX, PauliZ

def test_sparse_decompose_pauli_false_multiple_terms_s13_1():
    """Kills mutant: `for pw, coeff in ps.items():` replaced by
    `with qp.QueuingManager.stop_recording() if True else qp.QueuingManager.stop_recording():`.

    The original iterates over all Pauli terms in the decomposition, while the
    mutant executes the body only once (or not at all). We use a matrix with
    multiple Pauli terms and verify all are converted to operators.
    """
    matrix = np.array([[1, 1], [1, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=False)
    assert len(coeffs) == 2
    assert len(obs) == 2
    assert all((np.isclose(abs(c), 1.0) for c in coeffs))
    types = {type(o) for o in obs}
    assert PauliX in types
    assert PauliZ in types

# === Segment 14 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli import PauliSentence, PauliWord

def test_pauli_sentence_with_scalar_s14_1():
    """Kills mutant: `ps[pw] = coeff * op.scalar` replaced by an unrelated
    list comprehension that never populates `ps`.

    When converting an operator with a scalar factor (SProd) to a PauliSentence,
    the original code multiplies the coefficient by the scalar. The mutant
    never populates `ps`, so the result is empty.
    """
    op = qp.s_prod(2.0, qp.PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    assert np.isclose(ps[PauliWord({0: 'X'})], 2.0)

# === Segment 15 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse
from pennylane.ops import Identity

def test_sparse_decompose_pauli_false_identity_term_kept_s15_1():
    """Kills mutant: `obs = [reduce(matmul, [op_map[o](w) for o, w in obs_term]) for obs_term in obs]`
    replaced by `obs = [reduce(matmul, [op_map[o](w) for o, w in obs_term]) for obs_term in obs if len(obs_term) > 0]`.

    The mutant filters out empty `obs_term` lists. When `hide_identity=False`
    (the default), the identity term is represented as an empty list `[]`
    (since all Pauli letters are `I` and are filtered out). The original code
    still constructs an operator for it via `reduce(matmul, [])`, which
    returns the multiplicative identity (an `Identity` operator). The mutant
    drops this term entirely, so the number of returned operators differs.

    We use a matrix whose decomposition includes the identity term, and
    verify that the identity operator is present in the output.
    """
    matrix = np.eye(2, dtype=complex) * 2.0
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=False)
    assert len(coeffs) == 1
    assert len(obs) == 1
    assert np.isclose(coeffs[0], 2.0)
    assert isinstance(obs[0], Identity)

# === Segment 16 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli import PauliSentence, PauliWord

def test_pauli_sentence_returns_pauli_sentence_not_tuple_s16_1():
    """Kills mutant: `return ps` replaced by `return (obs, coeffs)`.

    The original `pauli_sentence` returns a `PauliSentence` object. The mutant
    returns a tuple `(obs, coeffs)` instead. We verify the return type and
    that it behaves like a PauliSentence (e.g. supports item access by PauliWord).
    """
    op = qp.PauliX(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert not isinstance(ps, tuple)
    assert ps[PauliWord({0: 'X', 1: 'Z'})] == 1.0

# === Segment 17 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli import PauliSentence, PauliWord

def test_pauli_sentence_returns_pauli_sentence_not_three_tuple_s17_1():
    """Kills mutant: `return ps` replaced by `return (coeffs, obs, None)`.

    The original `pauli_sentence` returns a `PauliSentence` object. The mutant
    returns a 3-tuple `(coeffs, obs, None)` instead. We verify the return type
    is a PauliSentence and that it supports PauliWord-based item access.
    """
    op = qp.PauliX(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert not isinstance(ps, tuple)
    assert ps[PauliWord({0: 'X', 1: 'Z'})] == 1.0

# === Segment 18 ===
import numpy as np
import pennylane as qp
from pennylane.pauli.conversion import _generalized_pauli_decompose

def test_generalized_pauli_decompose_uses_shape0_for_num_qubits_s18_1():
    """Kills mutant: `num_qubits = int(math.log2(shape[0]))` -> `int(math.log2(shape[1]))`.

    The mutation is only observable when the matrix passed to
    `_validate_and_normalize_decomposition_inputs` is non-square. This happens
    when `padding=True` is used on a rectangular matrix whose padded shape
    still has different row/col counts... but padding always makes it square.

    Instead, we exploit the fact that `_validate_and_normalize_decomposition_inputs`
    is called with the *padded* shape. With `padding=True` on a rectangular
    matrix, the padded shape is square, so shape[0] == shape[1] and the
    mutation is invisible there.

    The mutation IS observable when `padding=False` and the input is
    rectangular. But the original code raises a ValueError for non-square
    matrices in that case (shape[0] != shape[1]).

    Wait — the check `shape[0] != shape[1]` raises before num_qubits is
    computed. So the mutation is only reachable when shape[0] == shape[1],
    making it a truly equivalent mutant for the public API.

    However, we can call the internal helper directly with a non-square shape
    to observe the difference. The helper `_validate_and_normalize_decomposition_inputs`
    raises on non-square shapes, so we cannot reach the num_qubits line with
    a non-square shape through that helper either.

    The only way to reach line 65 with shape[0] != shape[1] is if the
    square check is bypassed. Since it isn't, the mutant is equivalent for
    all reachable inputs. We instead verify the behavior on a square matrix
    where shape[0] == shape[1], confirming the decomposition is correct —
    this at least exercises the line and would catch a mutation that changes
    the value (e.g. to shape[0]+1). For the specific shape[0]->shape[1]
    mutation on square inputs, the outputs are identical, so no test can
    distinguish them via the public API.

    We test a 4x4 matrix and verify the decomposition has the expected
    number of qubits (2) by checking the resulting Pauli words.
    """
    matrix = np.eye(4, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(matrix, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert len(obs) == 1
    assert len(obs[0]) == 2

# === Segment 19 ===
import numpy as np
import scipy.sparse as sps
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_padding_empty_matrix_target_dim_s19_1():
    """Kills mutant: `target_dim = 1` -> `target_dim = 2` in the sparse
    decomposition's padding branch when `max_dim == 0`.

    With an empty (0x0) sparse matrix and `padding=True`, the original code
    sets `target_dim = 1`, producing a 1x1 padded matrix (0 qubits). The
    mutant sets `target_dim = 2`, producing a 2x2 padded matrix (1 qubit).

    We distinguish these by inspecting the number of qubits implied by the
    returned observables: the original yields zero-qubit Pauli words, while
    the mutant yields one-qubit Pauli words.
    """
    empty = sps.coo_matrix((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, pauli=True, padding=True)
    for ob in obs:
        assert len(ob) == 0

# === Segment 20 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decomposition_keeps_small_coefficient_s20_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff > 1e-6:`.

    Construct a 2x2 matrix whose Pauli decomposition has a coefficient of
    magnitude ~1e-7 (between 1e-8 and 1e-6). The original code keeps this
    term; the mutant drops it.
    """
    eps = 1e-07
    matrix = np.array([[1.0, eps], [eps, 1.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    assert len(coeffs) == 2, f'Expected 2 terms, got {len(coeffs)}'
    small = [c for c in coeffs if abs(c) < 1e-05]
    assert len(small) == 1
    assert np.isclose(abs(small[0]), eps, rtol=0.001)

# === Segment 21 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decomposition_keeps_coefficient_between_1e8_and_1e6_s21_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff >= 1e-6:`.

    Construct a 2x2 matrix whose Pauli decomposition has a coefficient of
    magnitude ~5e-7 (strictly between 1e-8 and 1e-6). The original code keeps
    this term; the mutant drops it.
    """
    eps = 5e-07
    matrix = np.array([[1.0, eps], [eps, 1.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    assert len(coeffs) == 2, f'Expected 2 terms, got {len(coeffs)}'
    small = [c for c in coeffs if abs(c) < 1e-05]
    assert len(small) == 1
    assert np.isclose(abs(small[0]), eps, rtol=0.001)

# === Segment 22 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decomposition_keeps_coefficient_between_1e8_and_1e3_s22_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff > 1e-3:`.

    Construct a 2x2 matrix whose Pauli decomposition has a coefficient of
    magnitude ~5e-4 (strictly between 1e-8 and 1e-3). The original code keeps
    this term; the mutant drops it.
    """
    eps = 0.0005
    matrix = np.array([[1.0, eps], [eps, 1.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    assert len(coeffs) == 2, f'Expected 2 terms, got {len(coeffs)}'
    small = [c for c in coeffs if abs(c) < 0.01]
    assert len(small) == 1
    assert np.isclose(abs(small[0]), eps, rtol=0.001)

# === Segment 23 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decomposition_keeps_coefficient_exactly_1e6_s23_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff != 1e-6:`.

    The mutant uses `!=` instead of `>`, so it drops any term whose
    coefficient magnitude is exactly 1e-6 (since 1e-6 != 1e-6 is False),
    while the original keeps it (1e-6 > 1e-8 is True). We construct a
    matrix whose Pauli decomposition has a coefficient of magnitude
    exactly 1e-6.
    """
    eps = 1e-06
    matrix = np.array([[1.0, eps], [eps, 1.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    assert len(coeffs) == 2, f'Expected 2 terms, got {len(coeffs)}'
    small = [c for c in coeffs if abs(c) < 1e-05]
    assert len(small) == 1
    assert np.isclose(abs(small[0]), eps, rtol=0.001)

# === Segment 24 ===
import numpy as np
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_sparse_decomposition_keeps_coefficient_between_1e8_and_1e6_s24_1():
    """Kills mutant: `if max_diff > 1e-8:` -> `if max_diff > 1e-6 and max_diff > 0:`.

    The mutant raises the threshold from 1e-8 to 1e-6, so it drops any term
    whose coefficient magnitude lies strictly between 1e-8 and 1e-6. The
    original code keeps such terms. We construct a matrix whose Pauli
    decomposition has a coefficient of magnitude ~5e-7.
    """
    eps = 5e-07
    matrix = np.array([[1.0, eps], [eps, 1.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    assert len(coeffs) == 2, f'Expected 2 terms, got {len(coeffs)}'
    small = [c for c in coeffs if abs(c) < 1e-05]
    assert len(small) == 1
    assert np.isclose(abs(small[0]), eps, rtol=0.001)

# === Segment 25 ===
import numpy as np
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_multiple_terms_s25_1():
    """Kills mutant: `for pw, coeff in ps.items():` -> `with ...:`.
    
    The mutant removes the loop over PauliSentence items, so only one term
    (or none) is processed. We use a PauliSentence with two terms and check
    that both contribute to the resulting operator.
    """
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0})
    op = pauli_sentence(ps)
    assert len(op.operands) == 2

# === Segment 26 ===
import numpy as np
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_sprod_scalar_s26_1():
    """Kills mutant: `ps[pw] = coeff * op.scalar` -> list comprehension referencing undefined `obs`.

    The mutant replaces the accumulation line with a list comprehension that
    references undefined variables `obs` and `obs_term`, causing a NameError
    when `pauli_sentence` processes an operator with a scalar (e.g. SProd).
    The original code correctly multiplies the coefficient by the scalar.
    """
    op = qp.s_prod(2.0, qp.PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: 'X'})], 2.0)

# === Segment 27 ===
import numpy as np
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_sprod_of_prod_s27_1():
    """Kills mutant: `ps[pw] = coeff * op.scalar` -> list comprehension referencing undefined `obs`.

    The mutant replaces the accumulation line with a list comprehension that
    references undefined variables `obs` and `obs_term`, causing a NameError
    when `pauli_sentence` processes an SProd operator. We use an SProd wrapping
    a Prod of Pauli operators (a different code path than the existing SProd
    test) to ensure the SProd branch is exercised.
    """
    op = qp.s_prod(3.0, qp.prod(qp.PauliX(0), qp.PauliZ(1)))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: 'X', 1: 'Z'})], 3.0)

# === Segment 28 ===
import numpy as np
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_sprod_identity_scalar_s28_1():
    """Kills mutant: `ps[pw] = coeff * op.scalar` -> list comprehension referencing undefined `obs`.

    The mutant replaces the accumulation line with a list comprehension that
    references undefined variables `obs` and `obs_term`, causing a NameError
    when `pauli_sentence` processes an operator with a scalar (e.g. SProd).
    We use an SProd wrapping an Identity operator, which exercises the SProd
    branch and requires the scalar multiplication to produce the correct
    coefficient.
    """
    op = qp.s_prod(5.0, qp.Identity(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({})], 5.0)

# === Segment 29 ===
import numpy as np
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_returns_pauli_sentence_not_tuple_s29_1():
    """Kills mutant: `return ps` -> `return (obs, coeffs)`.

    The original `pauli_sentence` returns a PauliSentence object. The mutant
    returns a tuple `(obs, coeffs)` instead. We assert the return type is a
    PauliSentence and that it supports PauliSentence-specific operations
    (e.g. indexing by PauliWord), which a tuple would not.
    """
    op = qp.PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence), f'Expected PauliSentence, got {type(result)}'
    assert np.isclose(result[PauliWord({0: 'X'})], 1.0)

# === Segment 30 ===
import numpy as np
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_returns_pauli_sentence_not_tuple_of_three_s30_1():
    """Kills mutant: `return ps` -> `return (coeffs, obs, None)`.

    The original `pauli_sentence` returns a PauliSentence object. The mutant
    returns a 3-tuple `(coeffs, obs, None)` instead. We assert the return type
    is a PauliSentence and that it supports PauliSentence-specific operations
    (e.g. indexing by PauliWord), which a tuple would not.
    """
    op = qp.PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence), f'Expected PauliSentence, got {type(result)}'
    assert np.isclose(result[PauliWord({0: 'X'})], 1.0)

# === Segment 31 ===
import numpy as np
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_returns_pauli_sentence_not_coeffs_obs_tuple_s31_1():
    """Kills mutant: `return ps` -> `return (coeffs, list(obs))`.

    The original `pauli_sentence` returns a PauliSentence object. The mutant
    returns a 2-tuple `(coeffs, list(obs))` instead. We assert the return type
    is a PauliSentence and that it supports PauliSentence-specific operations
    (e.g. indexing by PauliWord), which a tuple would not.
    """
    op = qp.PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence), f'Expected PauliSentence, got {type(result)}'
    assert np.isclose(result[PauliWord({0: 'X'})], 1.0)
