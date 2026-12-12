# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_validate_normalize_basic_s0_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]

def test_validate_normalize_with_wire_order_s0_2():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_validate_normalize_non_square_raises_s0_3():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_normalize_non_power_of_two_raises_s0_4():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_normalize_wire_mismatch_raises_s0_5():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_normalize_empty_sparse_raises_s0_6():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_sparse_shape_ok_s0_7():
    _validate_sparse_matrix_shape((4, 4))

def test_validate_sparse_shape_empty_raises_s0_8():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_shape_non_square_raises_s0_9():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_validate_sparse_shape_non_power_raises_s0_10():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_check_hermitian_sparse_ok_s0_11():
    H = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_raises_s0_12():
    H = sps.csr_matrix(np.array([[1, 1j], [1j, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_generalized_decompose_identity_s0_13():
    mat = np.eye(2, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_generalized_decompose_pauli_x_s0_14():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_generalized_decompose_pauli_y_s0_15():
    mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Y, 0)]

def test_generalized_decompose_pauli_z_s0_16():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_generalized_decompose_two_qubit_s0_17():
    mat = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0), (Z, 1)]

def test_generalized_decompose_returns_operators_s0_18():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == qp.PauliX(0)

def test_generalized_decompose_padding_s0_19():
    mat = np.eye(3, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True, padding=True)
    total = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        op = qp.prod(*[{'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}[o](w) for o, w in term])
        total += c * qp.matrix(op)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = np.eye(3)
    assert np.allclose(total, expected)

def test_sparse_decompose_identity_s0_20():
    mat = sps.eye(2, format='csr', dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_sparse_decompose_pauli_x_s0_21():
    mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_sparse_decompose_pauli_y_s0_22():
    mat = sps.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Y, 0)]

def test_sparse_decompose_pauli_z_s0_23():
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_sparse_decompose_two_qubit_s0_24():
    mat = sps.csr_matrix(np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]], dtype=complex)))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0), (Z, 1)]

def test_sparse_decompose_returns_operators_s0_25():
    mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.allclose(coeffs[0], 1.0)
    assert obs[0] == qp.PauliX(0)

def test_sparse_decompose_padding_s0_26():
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True, padding=True)
    total = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        op = qp.prod(*[{'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}[o](w) for o, w in term])
        total += c * qp.matrix(op)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = np.eye(3)
    assert np.allclose(total, expected)

def test_pauli_decompose_identity_s0_27():
    H = np.eye(2, dtype=complex)
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    assert np.allclose(res.coeffs, [1.0])
    assert res.ops[0] == qp.Identity(0)

def test_pauli_decompose_pauli_x_s0_28():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    res = pauli_decompose(H)
    assert np.allclose(res.coeffs, [1.0])
    assert res.ops[0] == qp.PauliX(0)

def test_pauli_decompose_pauli_y_s0_29():
    H = np.array([[0, -1j], [1j, 0]], dtype=complex)
    res = pauli_decompose(H)
    assert np.allclose(res.coeffs, [1.0])
    assert res.ops[0] == qp.PauliY(0)

def test_pauli_decompose_pauli_z_s0_30():
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    res = pauli_decompose(H)
    assert np.allclose(res.coeffs, [1.0])
    assert res.ops[0] == qp.PauliZ(0)

def test_pauli_decompose_pauli_true_s0_31():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert res == PauliSentence({PauliWord({0: X}): 1.0})

def test_pauli_decompose_wire_order_s0_32():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    res = pauli_decompose(H, wire_order=['a'])
    assert res.ops[0] == qp.PauliX('a')

def test_pauli_decompose_two_qubit_s0_33():
    H = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]], dtype=complex))
    res = pauli_decompose(H)
    assert np.allclose(res.coeffs, [1.0])
    assert res.ops[0] == qp.prod(qp.PauliX(0), qp.PauliZ(1))

def test_pauli_decompose_non_hermitian_raises_s0_34():
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_check_hermitian_false_s0_35():
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    res = pauli_decompose(H, check_hermitian=False)
    total = np.zeros((2, 2), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        total += c * qp.matrix(op)
    assert np.allclose(total, H)

def test_pauli_decompose_sparse_s0_36():
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    res = pauli_decompose(H)
    assert np.allclose(res.coeffs, [1.0])
    assert res.ops[0] == qp.PauliX(0)

def test_pauli_decompose_sparse_pauli_true_s0_37():
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert res == PauliSentence({PauliWord({0: X}): 1.0})

def test_pauli_decompose_sparse_non_hermitian_raises_s0_38():
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_roundtrip_random_s0_39():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res = pauli_decompose(H)
    total = np.zeros((4, 4), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        total += c * qp.matrix(op)
    assert np.allclose(total, H, atol=1e-08)

def test_pauli_sentence_from_pauli_word_s0_40():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})

def test_pauli_sentence_from_pauli_sentence_s0_41():
    ps_in = PauliSentence({PauliWord({0: X}): 2.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_pauli_sentence_from_pauli_x_s0_42():
    ps = pauli_sentence(qp.PauliX(0))
    assert ps == PauliSentence({PauliWord({0: X}): 1.0})

def test_pauli_sentence_from_pauli_y_s0_43():
    ps = pauli_sentence(qp.PauliY(1))
    assert ps == PauliSentence({PauliWord({1: Y}): 1.0})

def test_pauli_sentence_from_pauli_z_s0_44():
    ps = pauli_sentence(qp.PauliZ(2))
    assert ps == PauliSentence({PauliWord({2: Z}): 1.0})

def test_pauli_sentence_from_identity_s0_45():
    ps = pauli_sentence(qp.Identity(0))
    assert ps == PauliSentence({PauliWord({}): 1.0})

def test_pauli_sentence_from_prod_s0_46():
    op = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

def test_pauli_sentence_from_sprod_s0_47():
    op = 3.0 * qp.PauliX(0)
    ps = pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X}): 3.0})

def test_pauli_sentence_from_sum_s0_48():
    op = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
    assert ps == expected

def test_pauli_sentence_from_hamiltonian_s0_49():
    H = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(H)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
    assert ps == expected

def test_pauli_sentence_invalid_raises_s0_50():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_is_pauli_sentence_true_s0_51():
    assert is_pauli_sentence(qp.PauliX(0))
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1))
    assert is_pauli_sentence(PauliSentence({PauliWord({0: X}): 1.0}))

def test_is_pauli_sentence_false_s0_52():
    assert not is_pauli_sentence(qp.RX(0.5, wires=0))
    assert not is_pauli_sentence(qp.Hadamard(0))

# === Segment 1 ===
import numpy as np
import scipy.sparse as sps
import pennylane as qml
import pytest
from pennylane.pauli.conversion import _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, pauli_decompose

def test_generalized_decompose_hide_identity_s1_1():
    mat = 2.0 * np.eye(2, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, hide_identity=True, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 2.0)

def test_sparse_decompose_hide_identity_s1_2():
    mat = sps.eye(2, format='csr', dtype=complex) * 3.0
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, hide_identity=True, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 3.0)

def test_pauli_decompose_hide_identity_s1_3():
    H = 2.0 * np.eye(2, dtype=complex)
    res = pauli_decompose(H, hide_identity=True)
    assert len(res.coeffs) == 1
    assert np.isclose(res.coeffs[0], 2.0)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_sparse_decompose_pauli_true_flag_s2_1():
    """With pauli=True, terms are lists of (char, wire) pairs."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0)]]

def test_sparse_decompose_pauli_false_returns_operators_s2_2():
    """With pauli=False, terms are operator tensors."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == qp.PauliZ(0)

def test_sparse_decompose_padding_rectangular_s2_3():
    """padding=True allows rectangular matrices."""
    mat = sps.csr_matrix(np.array([[1, 0, 0], [0, -1, 0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    assert len(coeffs) >= 1
    assert len(terms) == len(coeffs)

def test_sparse_decompose_padding_non_power_of_two_s2_4():
    """padding=True allows non-power-of-two square matrices."""
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    assert len(coeffs) >= 1
    assert len(terms) == len(coeffs)

def test_sparse_decompose_empty_raises_s2_5():
    """Empty sparse matrix raises ValueError."""
    mat = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _generalized_pauli_decompose_sparse(mat)

def test_sparse_decompose_non_square_raises_s2_6():
    """Non-square matrix without padding raises ValueError."""
    mat = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        _generalized_pauli_decompose_sparse(mat)

def test_sparse_decompose_non_power_of_two_raises_s2_7():
    """Non-power-of-two square matrix without padding raises ValueError."""
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(mat)

def test_sparse_decompose_two_qubit_pauli_true_s2_8():
    """Two-qubit sparse decomposition with pauli=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_pauli_false_s2_9():
    """Two-qubit sparse decomposition with pauli=False returns operators."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == qp.PauliZ(0) @ qp.PauliX(1)

def test_sparse_decompose_two_qubit_pauli_true_padding_s2_10():
    """Two-qubit sparse decomposition with pauli=True and padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True, padding=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_pauli_false_padding_s2_11():
    """Two-qubit sparse decomposition with pauli=False and padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=False, padding=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == qp.PauliZ(0) @ qp.PauliX(1)

def test_pauli_sentence_linear_combination_of_paulis_s2_12():
    """LinearCombination of Pauli operators is converted to a PauliSentence."""
    op = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({1: Z})], 2.0)

def test_pauli_sentence_linear_combination_non_pauli_raises_s2_13():
    """LinearCombination containing non-Pauli operators raises ValueError."""
    op = qp.Hamiltonian([1.0], [qp.RX(0.5, wires=0)])
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_pauli_sentence_prod_of_paulis_s2_14():
    """Prod of Pauli operators is converted to a PauliSentence."""
    op = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 1.0)

def test_pauli_sentence_prod_of_paulis_with_coeff_s2_15():
    """Prod with a scalar coefficient is converted correctly."""
    op = 2.0 * qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 2.0)

def test_pauli_sentence_prod_of_paulis_three_factors_s2_16():
    """Prod of three Pauli operators is converted correctly."""
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X, 1: Y, 2: Z})], 1.0)

def test_pauli_sentence_prod_of_paulis_with_identity_s2_17():
    """Prod containing identity is converted correctly."""
    op = qp.prod(qp.PauliX(0), qp.Identity(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)

def test_pauli_sentence_prod_of_paulis_with_coeff_and_identity_s2_18():
    """Prod with coefficient and identity is converted correctly."""
    op = 3.0 * qp.prod(qp.PauliX(0), qp.Identity(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 3.0)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_sparse_decompose_identity_2x2_s3_1():
    """Sparse decomposition of a 2x2 identity returns coefficient 1 on 'I'."""
    mat = sps.identity(2, dtype=complex, format='csr')
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('I', 0)]]

def test_sparse_decompose_pauli_z_s3_2():
    """Sparse decomposition of Z gives coefficient 1 on 'Z'."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0)]]

def test_sparse_decompose_pauli_x_s3_3():
    """Sparse decomposition of X gives coefficient 1 on 'X'."""
    mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('X', 0)]]

def test_sparse_decompose_pauli_y_s3_4():
    """Sparse decomposition of Y gives coefficient 1 on 'Y'."""
    mat = sps.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Y', 0)]]

def test_sparse_decompose_pauli_true_flag_s3_5():
    """With pauli=True, terms are lists of (char, wire) pairs."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0)]]

def test_sparse_decompose_pauli_false_returns_operators_s3_6():
    """With pauli=False, terms are operator tensors."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == qp.PauliZ(0)

def test_sparse_decompose_wire_order_s3_7():
    """Custom wire_order is respected in the returned terms."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, wire_order=['a'], pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 'a')]]

def test_sparse_decompose_padding_rectangular_s3_8():
    """padding=True allows rectangular matrices."""
    mat = sps.csr_matrix(np.array([[1, 0, 0], [0, -1, 0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True, pauli=True)
    assert len(coeffs) >= 1
    assert len(terms) == len(coeffs)

def test_sparse_decompose_padding_non_power_of_two_s3_9():
    """padding=True allows non-power-of-two square matrices."""
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True, pauli=True)
    assert len(coeffs) >= 1
    assert len(terms) == len(coeffs)

def test_sparse_decompose_empty_raises_s3_10():
    """Empty sparse matrix raises ValueError."""
    mat = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _generalized_pauli_decompose_sparse(mat)

def test_sparse_decompose_non_square_raises_s3_11():
    """Non-square matrix without padding raises ValueError."""
    mat = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        _generalized_pauli_decompose_sparse(mat)

def test_sparse_decompose_non_power_of_two_raises_s3_12():
    """Non-power-of-two square matrix without padding raises ValueError."""
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(mat)

def test_sparse_decompose_two_qubit_s3_13():
    """Sparse decomposition of a two-qubit operator."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_pauli_true_s3_14():
    """Two-qubit sparse decomposition with pauli=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_pauli_false_s3_15():
    """Two-qubit sparse decomposition with pauli=False returns operators."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == qp.PauliZ(0) @ qp.PauliX(1)

def test_sparse_decompose_two_qubit_hide_identity_s3_16():
    """Two-qubit sparse decomposition with hide_identity=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, hide_identity=True, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_wire_order_s3_17():
    """Two-qubit sparse decomposition with custom wire_order."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, wire_order=['a', 'b'], pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 'a'), ('X', 'b')]]

def test_sparse_decompose_two_qubit_padding_s3_18():
    """Two-qubit sparse decomposition with padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_pauli_true_padding_s3_19():
    """Two-qubit sparse decomposition with pauli=True and padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True, padding=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_pauli_false_padding_s3_20():
    """Two-qubit sparse decomposition with pauli=False and padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=False, padding=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0] == qp.PauliZ(0) @ qp.PauliX(1)

def test_sparse_decompose_two_qubit_hide_identity_padding_s3_21():
    """Two-qubit sparse decomposition with hide_identity=True and padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, hide_identity=True, padding=True, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 0), ('X', 1)]]

def test_sparse_decompose_two_qubit_wire_order_padding_s3_22():
    """Two-qubit sparse decomposition with custom wire_order and padding=True."""
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = sps.csr_matrix(np.kron(z, x))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, wire_order=['a', 'b'], padding=True, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms == [[('Z', 'a'), ('X', 'b')]]

def test_pauli_sentence_linear_combination_of_paulis_s3_23():
    """LinearCombination of Pauli operators is converted to a PauliSentence."""
    op = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({1: Z})], 2.0)

def test_pauli_sentence_linear_combination_non_pauli_raises_s3_24():
    """LinearCombination containing non-Pauli operators raises ValueError."""
    op = qp.Hamiltonian([1.0], [qp.RX(0.5, wires=0)])
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_pauli_sentence_prod_of_paulis_s3_25():
    """Prod of Pauli operators is converted to a PauliSentence."""
    op = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 1.0)

def test_pauli_sentence_prod_of_paulis_with_coeff_s3_26():
    """Prod with a scalar coefficient is converted correctly."""
    op = 2.0 * qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 2.0)

def test_pauli_sentence_prod_of_paulis_three_factors_s3_27():
    """Prod of three Pauli operators is converted correctly."""
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X, 1: Y, 2: Z})], 1.0)

def test_pauli_sentence_prod_of_paulis_with_identity_s3_28():
    """Prod containing identity is converted correctly."""
    op = qp.prod(qp.PauliX(0), qp.Identity(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)

def test_pauli_sentence_prod_of_paulis_with_coeff_and_identity_s3_29():
    """Prod with coefficient and identity is converted correctly."""
    op = 3.0 * qp.prod(qp.PauliX(0), qp.Identity(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 3.0)

# === Segment 4 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_validate_and_normalize_non_power_of_two_raises_s4_1():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_and_normalize_non_power_of_two_raises_5_s4_2():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5))

def test_validate_and_normalize_power_of_two_ok_s4_3():
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wo) == [0, 1]

def test_validate_and_normalize_wire_order_mismatch_s4_4():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_and_normalize_rectangular_raises_s4_5():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_and_normalize_empty_sparse_raises_s4_6():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_generalized_pauli_decompose_sparse_pauli_flag_s4_7():
    mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert terms[0][0][0] == 'X'

def test_generalized_pauli_decompose_sparse_padding_s4_8():
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    assert len(coeffs) >= 1

def test_generalized_pauli_decompose_sparse_non_power_of_two_raises_s4_9():
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        _generalized_pauli_decompose_sparse(mat)

def test_generalized_pauli_decompose_sparse_rectangular_raises_s4_10():
    mat = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        _generalized_pauli_decompose_sparse(mat)

def test_generalized_pauli_decompose_sparse_two_qubit_s4_11():
    mat = sps.csr_matrix(np.diag([1, -1, -1, 1]).astype(complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    chars = [t[0] for t in terms[0]]
    assert chars == ['Z', 'Z']

def test_pauli_sentence_prod_of_paulis_s4_12():
    op = qp.prod(qp.PauliX(0), qp.PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'Y'}): -1j})
    assert ps == expected

def test_pauli_sentence_prod_three_factors_s4_13():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'Y', 1: 'Y'}): -1j})
    assert ps == expected

def test_pauli_sentence_prod_with_identity_s4_14():
    op = qp.prod(qp.PauliX(0), qp.Identity(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 1.0})
    assert ps == expected

def test_pauli_sentence_prod_returns_pauli_sentence_type_s4_15():
    op = qp.prod(qp.PauliX(0), qp.PauliY(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'Z'}): 1j})
    assert ps == expected

def test_pauli_sentence_prod_nested_s4_16():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X', 1: 'Y', 2: 'Z'}): 1.0})
    assert ps == expected

def test_pauli_sentence_prod_with_coefficient_s4_17():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.PauliZ(0)))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'Y'}): -2j})
    assert ps == expected

def test_pauli_sentence_prod_identity_only_s4_18():
    op = qp.prod(qp.Identity(0), qp.Identity(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0})
    assert ps == expected

def test_pauli_sentence_prod_raises_on_non_pauli_s4_19():
    op = qp.prod(qp.PauliX(0), qp.RX(0.5, wires=1))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_first_s4_20():
    op = qp.prod(qp.RX(0.5, wires=0), qp.PauliX(1))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_middle_s4_21():
    op = qp.prod(qp.PauliX(0), qp.RX(0.5, wires=1), qp.PauliZ(2))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_last_s4_22():
    op = qp.prod(qp.PauliX(0), qp.PauliZ(1), qp.RX(0.5, wires=2))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_hamiltonian_s4_23():
    op = qp.prod(qp.PauliX(0), qp.Hadamard(1))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_cnot_s4_24():
    op = qp.prod(qp.PauliX(0), qp.CNOT(wires=[1, 2]))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_phase_shift_s4_25():
    op = qp.prod(qp.PauliX(0), qp.PhaseShift(0.3, wires=1))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_identity_and_non_pauli_s4_26():
    op = qp.prod(qp.Identity(0), qp.RX(0.5, wires=1))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_and_identity_s4_27():
    op = qp.prod(qp.RX(0.5, wires=0), qp.Identity(1))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_three_non_pauli_s4_28():
    op = qp.prod(qp.RX(0.5, wires=0), qp.RY(0.5, wires=1), qp.RZ(0.5, wires=2))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_s4_29():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.RX(0.5, wires=1)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_first_s4_30():
    op = qp.s_prod(2.0, qp.prod(qp.RX(0.5, wires=0), qp.PauliX(1)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_middle_s4_31():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.RX(0.5, wires=1), qp.PauliZ(2)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_last_s4_32():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.PauliZ(1), qp.RX(0.5, wires=2)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_hamiltonian_s4_33():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.Hadamard(1)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_cnot_s4_34():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.CNOT(wires=[1, 2])))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_phase_shift_s4_35():
    op = qp.s_prod(2.0, qp.prod(qp.PauliX(0), qp.PhaseShift(0.3, wires=1)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_identity_and_non_pauli_s4_36():
    op = qp.s_prod(2.0, qp.prod(qp.Identity(0), qp.RX(0.5, wires=1)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_non_pauli_and_identity_s4_37():
    op = qp.s_prod(2.0, qp.prod(qp.RX(0.5, wires=0), qp.Identity(1)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_prod_raises_on_non_pauli_with_coeff_three_non_pauli_s4_38():
    op = qp.s_prod(2.0, qp.prod(qp.RX(0.5, wires=0), qp.RY(0.5, wires=1), qp.RZ(0.5, wires=2)))
    with pytest.raises(ValueError, match='Pauli'):
        pauli_sentence(op)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix(word):
    """Explicit Kronecker product matrix for a Pauli word string like 'IXY'."""
    table = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, table[ch])
    return out

def _ps_to_matrix(ps, n_qubits):
    """Convert a PauliSentence to its explicit matrix using wire labels 0..n-1."""
    d = 2 ** n_qubits
    M = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        chars = []
        for w in range(n_qubits):
            op = pw.get(w, I)
            chars.append(op.name if hasattr(op, 'name') else str(op))
        M = M + coeff * _pauli_matrix(''.join(chars))
    return M

def test_qsc_noobs_r1_validate_normalize_square_pow2_s5_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]

def test_qsc_noobs_r1_validate_normalize_wire_order_s5_2():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_noobs_r1_validate_normalize_rectangular_raises_s5_3():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_noobs_r1_validate_normalize_non_pow2_raises_s5_4():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_noobs_r1_validate_normalize_wire_mismatch_raises_s5_5():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_noobs_r1_validate_sparse_empty_raises_s5_6():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_noobs_r1_validate_sparse_rectangular_raises_s5_7():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_noobs_r1_validate_sparse_non_pow2_raises_s5_8():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r1_validate_sparse_ok_s5_9():
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_noobs_r1_check_hermitian_sparse_ok_s5_10():
    H = sps.csr_matrix(np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex))
    assert _check_hermitian_sparse(H) is None

def test_qsc_noobs_r1_check_hermitian_sparse_nonherm_raises_s5_11():
    H = sps.csr_matrix(np.array([[1.0, 1j], [1j, 2.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_noobs_r1_generalized_decompose_pauli_y_s5_12():
    Ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(Ymat, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert len(ps) == 1
    pw = PauliWord({0: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_complex_hermitian_s5_13():
    H = 0.5 * _pauli_matrix('X') + 0.3 * _pauli_matrix('Y') + 0.2 * _pauli_matrix('Z') + 0.7 * np.eye(2)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 0.3 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.2 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({})], 0.7 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_2qubit_odd_y_s5_14():
    M = _pauli_matrix('IY')
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_2qubit_xyx_s5_15():
    M = _pauli_matrix('XYX')
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y, 2: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_wire_order_s5_16():
    M = _pauli_matrix('XZ')
    coeffs, obs = _generalized_pauli_decompose(M, wire_order=['a', 'b'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    np.testing.assert_allclose(ps[PauliWord({'a': X, 'b': Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_padding_s5_17():
    M = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, padding=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    Mpad = np.zeros((4, 4), dtype=complex)
    Mpad[:3, :3] = M
    Mrec = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(Mrec, Mpad, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_sparse_y_s5_18():
    Ymat = sps.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(Ymat, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_sparse_2qubit_s5_19():
    M = _pauli_matrix('XZ')
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_generalized_decompose_sparse_padding_s5_20():
    M = sps.csr_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(M, padding=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    Mpad = np.zeros((4, 4), dtype=complex)
    Mpad[:3, :3] = M.toarray()
    Mrec = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(Mrec, Mpad, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_dense_exact_s5_21():
    H = 0.5 * _pauli_matrix('X') + 0.3 * _pauli_matrix('Y') + 0.2 * _pauli_matrix('Z') + 0.7 * np.eye(2)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    np.testing.assert_allclose(res[PauliWord({0: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Y})], 0.3 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Z})], 0.2 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({})], 0.7 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_exact_s5_22():
    H = 0.5 * _pauli_matrix('X') + 0.3 * _pauli_matrix('Y') + 0.2 * _pauli_matrix('Z') + 0.7 * np.eye(2)
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    assert isinstance(res, PauliSentence)
    np.testing.assert_allclose(res[PauliWord({0: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Y})], 0.3 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Z})], 0.2 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({})], 0.7 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_wire_order_s5_23():
    H = _pauli_matrix('XZ')
    res = pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    np.testing.assert_allclose(res[PauliWord({'a': X, 'b': Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_nonhermitian_raises_s5_24():
    H = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_noobs_r1_pauli_decompose_sparse_nonhermitian_raises_s5_25():
    H = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_qsc_noobs_r1_pauli_decompose_returns_hamiltonian_s5_26():
    H = 0.5 * _pauli_matrix('X') + 0.7 * np.eye(2)
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    M = qp.matrix(res)
    np.testing.assert_allclose(M, H, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_roundtrip_dense_sparse_s5_27():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res_dense = pauli_decompose(H, pauli=True)
    res_sparse = pauli_decompose(sps.csr_matrix(H), pauli=True)
    keys = set(res_dense.keys()) | set(res_sparse.keys())
    for k in keys:
        np.testing.assert_allclose(res_dense.get(k, 0.0), res_sparse.get(k, 0.0), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_sentence_pauliword_s5_28():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[pw], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_paulisentence_identity_s5_29():
    ps_in = PauliSentence({PauliWord({0: X}): 0.5 + 0.3j})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_noobs_r1_pauli_sentence_paulix_s5_30():
    ps = pauli_sentence(qp.PauliX(0))
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_pauliy_s5_31():
    ps = pauli_sentence(qp.PauliY(1))
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_pauliz_s5_32():
    ps = pauli_sentence(qp.PauliZ(2))
    np.testing.assert_allclose(ps[PauliWord({2: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_identity_s5_33():
    ps = pauli_sentence(qp.Identity(0))
    np.testing.assert_allclose(ps[PauliWord({})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_prod_s5_34():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_sprod_s5_35():
    op = 0.5j * qp.PauliX(0)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_sum_s5_36():
    op = qp.PauliX(0) + 0.5 * qp.PauliY(1)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 0.5 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_linear_combination_s5_37():
    op = qp.Hamiltonian([0.5, 0.3], [qp.PauliX(0), qp.PauliY(1)])
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 0.3 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_invalid_raises_s5_38():
    op = qp.RX(0.37, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_qsc_noobs_r1_is_pauli_sentence_true_s5_39():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliY(1)) is True
    assert is_pauli_sentence(qp.PauliZ(2)) is True
    assert is_pauli_sentence(qp.Identity(0)) is True

def test_qsc_noobs_r1_is_pauli_sentence_false_s5_40():
    assert is_pauli_sentence(qp.RX(0.37, wires=0)) is False
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_noobs_r1_pauli_decompose_complex_phase_2qubit_s5_41():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(rho, pauli=True)
    M = _ps_to_matrix(res, 1)
    np.testing.assert_allclose(M, rho, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_random_hermitian_4x4_s5_42():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(res, 2)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_random_hermitian_4x4_s5_43():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M = _ps_to_matrix(res, 2)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_generalized_decompose_adjoint_equivariance_s5_44():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    for c in coeffs:
        np.testing.assert_allclose(np.imag(c), 0.0, atol=1e-08)

def test_qsc_noobs_r1_generalized_decompose_sparse_adjoint_equivariance_s5_45():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    for c in coeffs:
        np.testing.assert_allclose(np.imag(c), 0.0, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_identity_only_s5_46():
    H = 2.5 * np.eye(2, dtype=complex)
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({})], 2.5 + 0j, rtol=1e-08, atol=1e-09)
    assert len(res) == 1

def test_qsc_noobs_r1_pauli_decompose_sparse_zero_matrix_s5_47():
    H = sps.csr_matrix((2, 2), dtype=complex)
    res = pauli_decompose(H, pauli=True)
    assert len(res) == 0

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_s5_48():
    H = _pauli_matrix('IXY') + 0.5 * _pauli_matrix('YZX')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: X, 2: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: Z, 2: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_roundtrip_s5_49():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H = A + A.conj().T
    res = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(res, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_sentence_roundtrip_via_decompose_s5_50():
    rng = np.random.default_rng(13)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    ps = pauli_decompose(H, pauli=True)
    ps2 = pauli_sentence(ps)
    assert ps2 is ps
    M = _ps_to_matrix(ps2, 2)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_roundtrip_s5_51():
    rng = np.random.default_rng(17)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    ham = pauli_decompose(H)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_hamiltonian_roundtrip_s5_52():
    rng = np.random.default_rng(17)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    ham = pauli_decompose(sps.csr_matrix(H))
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_complex_phase_observable_s5_53():
    H = np.exp(1j * np.pi / 4) * _pauli_matrix('X') + np.exp(-1j * np.pi / 4) * _pauli_matrix('X')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X})], np.sqrt(2) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_asymmetric_s5_54():
    H = _pauli_matrix('XZ') + 0.5 * _pauli_matrix('ZI')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Z, 1: I})], 0.5 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_asymmetric_s5_55():
    H = _pauli_matrix('XZ') + 0.5 * _pauli_matrix('ZI')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Z, 1: I})], 0.5 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_hermitian_check_disabled_s5_56():
    H = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    res = pauli_decompose(H, check_hermitian=False, pauli=True)
    M = _ps_to_matrix(res, 1)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_hermitian_check_disabled_s5_57():
    H = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    res = pauli_decompose(H, check_hermitian=False, pauli=True)
    M = _ps_to_matrix(res, 1)
    np.testing.assert_allclose(M, H.toarray(), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_1qubit_all_paulis_s5_58():
    a, b, c, d = (0.7, 0.5, 0.3, 0.2)
    H = a * np.eye(2) + b * _pauli_matrix('X') + c * _pauli_matrix('Y') + d * _pauli_matrix('Z')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({})], a + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: X})], b + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Y})], c + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Z})], d + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_1qubit_all_paulis_s5_59():
    a, b, c, d = (0.7, 0.5, 0.3, 0.2)
    H = a * np.eye(2) + b * _pauli_matrix('X') + c * _pauli_matrix('Y') + d * _pauli_matrix('Z')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({})], a + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: X})], b + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Y})], c + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: Z})], d + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_all_16_terms_s5_60():
    import itertools
    rng = np.random.default_rng(23)
    coeffs_ref = rng.normal(size=16)
    words = [''.join(w) for w in itertools.product('IXYZ', repeat=2)]
    H = sum((c * _pauli_matrix(w) for c, w in zip(coeffs_ref, words)))
    res = pauli_decompose(H, pauli=True)
    for c, w in zip(coeffs_ref, words):
        pw = PauliWord({0: {'I': I, 'X': X, 'Y': Y, 'Z': Z}[w[0]], 1: {'I': I, 'X': X, 'Y': Y, 'Z': Z}[w[1]]})
        np.testing.assert_allclose(res[pw], c + 0j, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_all_16_terms_s5_61():
    import itertools
    rng = np.random.default_rng(23)
    coeffs_ref = rng.normal(size=16)
    words = [''.join(w) for w in itertools.product('IXYZ', repeat=2)]
    H = sum((c * _pauli_matrix(w) for c, w in zip(coeffs_ref, words)))
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    for c, w in zip(coeffs_ref, words):
        pw = PauliWord({0: {'I': I, 'X': X, 'Y': Y, 'Z': Z}[w[0]], 1: {'I': I, 'X': X, 'Y': Y, 'Z': Z}[w[1]]})
        np.testing.assert_allclose(res[pw], c + 0j, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_3qubit_roundtrip_sparse_s5_62():
    rng = np.random.default_rng(29)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H = A + A.conj().T
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M = _ps_to_matrix(res, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_2qubit_s5_63():
    H = _pauli_matrix('XZ') + 0.5 * _pauli_matrix('ZI')
    ham = pauli_decompose(H)
    assert isinstance(ham, qp.Hamiltonian)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_hamiltonian_2qubit_s5_64():
    H = _pauli_matrix('XZ') + 0.5 * _pauli_matrix('ZI')
    ham = pauli_decompose(sps.csr_matrix(H))
    assert isinstance(ham, qp.Hamiltonian)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_sentence_prod_3factors_s5_65():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y, 2: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_sprod_complex_s5_66():
    op = (0.5 + 0.3j) * qp.PauliZ(0)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.5 + 0.3j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_sum_complex_s5_67():
    op = qp.PauliX(0) + (0.5 + 0.3j) * qp.PauliY(1)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 0.5 + 0.3j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_linear_combination_complex_s5_68():
    op = qp.Hamiltonian([0.5 + 0.3j, 0.2 - 0.1j], [qp.PauliX(0), qp.PauliY(1)])
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5 + 0.3j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 0.2 - 0.1j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_sentence_linear_combination_non_pauli_raises_s5_69():
    op = qp.Hamiltonian([0.5], [qp.RX(0.37, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_qsc_noobs_r1_is_pauli_sentence_prod_s5_70():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r1_is_pauli_sentence_sprod_s5_71():
    op = 0.5 * qp.PauliX(0)
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r1_is_pauli_sentence_sum_s5_72():
    op = qp.PauliX(0) + qp.PauliY(1)
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r1_is_pauli_sentence_hamiltonian_s5_73():
    op = qp.Hamiltonian([0.5, 0.3], [qp.PauliX(0), qp.PauliY(1)])
    assert is_pauli_sentence(op) is True

def test_qsc_noobs_r1_is_pauli_sentence_non_pauli_s5_74():
    assert is_pauli_sentence(qp.RX(0.37, wires=0)) is False
    assert is_pauli_sentence(qp.RY(0.73, wires=0)) is False
    assert is_pauli_sentence(qp.CNOT(wires=[0, 1])) is False

def test_qsc_noobs_r1_pauli_decompose_2qubit_entangled_state_s5_75():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(rho, pauli=True)
    M = _ps_to_matrix(res, 2)
    np.testing.assert_allclose(M, rho, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_entangled_state_s5_76():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    M = _ps_to_matrix(res, 2)
    np.testing.assert_allclose(M, rho, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_2qubit_noncommuting_sum_s5_77():
    H = _pauli_matrix('XI') + _pauli_matrix('IY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_noncommuting_sum_s5_78():
    H = _pauli_matrix('XI') + _pauli_matrix('IY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_roundtrip_s5_79():
    H = _pauli_matrix('IYI') + 0.5 * _pauli_matrix('XYX') + 0.3 * _pauli_matrix('ZZZ')
    res = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(res, 3)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_odd_y_roundtrip_s5_80():
    H = _pauli_matrix('IYI') + 0.5 * _pauli_matrix('XYX') + 0.3 * _pauli_matrix('ZZZ')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M = _ps_to_matrix(res, 3)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_pauli_decompose_4qubit_roundtrip_s5_81():
    rng = np.random.default_rng(31)
    A = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    H = A + A.conj().T
    res = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(res, 4)
    np.testing.assert_allclose(M, H, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_pauli_decompose_sparse_4qubit_roundtrip_s5_82():
    rng = np.random.default_rng(31)
    A = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    H = A + A.conj().T
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M = _ps_to_matrix(res, 4)
    np.testing.assert_allclose(M, H, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_4qubit_s5_83():
    rng = np.random.default_rng(37)
    A = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    H = A + A.conj().T
    ham = pauli_decompose(H)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_pauli_decompose_sparse_hamiltonian_4qubit_s5_84():
    rng = np.random.default_rng(37)
    A = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    H = A + A.conj().T
    ham = pauli_decompose(sps.csr_matrix(H))
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_pauli_decompose_1qubit_imaginary_phase_s5_85():
    H = np.exp(1j * np.pi / 4) * _pauli_matrix('X') + np.exp(-1j * np.pi / 4) * _pauli_matrix('X')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X})], np.sqrt(2) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_1qubit_imaginary_phase_s5_86():
    H = np.exp(1j * np.pi / 4) * _pauli_matrix('X') + np.exp(-1j * np.pi / 4) * _pauli_matrix('X')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X})], np.sqrt(2) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_phase_rich_s5_87():
    H = np.exp(1j * np.pi / 3) * _pauli_matrix('XZ') + np.exp(-1j * np.pi / 3) * _pauli_matrix('XZ')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_phase_rich_s5_88():
    H = np.exp(1j * np.pi / 3) * _pauli_matrix('XZ') + np.exp(-1j * np.pi / 3) * _pauli_matrix('XZ')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_phase_rich_s5_89():
    H = np.exp(1j * np.pi / 5) * _pauli_matrix('XYZ') + np.exp(-1j * np.pi / 5) * _pauli_matrix('XYZ')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Y, 2: Z})], 2 * np.cos(np.pi / 5) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_phase_rich_s5_90():
    H = np.exp(1j * np.pi / 5) * _pauli_matrix('XYZ') + np.exp(-1j * np.pi / 5) * _pauli_matrix('XYZ')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Y, 2: Z})], 2 * np.cos(np.pi / 5) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_asymmetric_swap_s5_91():
    H = _pauli_matrix('XZ')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    assert PauliWord({0: Z, 1: X}) not in res

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_asymmetric_swap_s5_92():
    H = _pauli_matrix('XZ')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    assert PauliWord({0: Z, 1: X}) not in res

def test_qsc_noobs_r1_pauli_decompose_3qubit_asymmetric_s5_93():
    H = _pauli_matrix('XZI') + 0.5 * _pauli_matrix('IZX')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z, 2: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Z, 2: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_asymmetric_s5_94():
    H = _pauli_matrix('XZI') + 0.5 * _pauli_matrix('IZX')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Z, 2: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Z, 2: X})], 0.5 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_odd_y_phase_s5_95():
    H = np.exp(1j * np.pi / 4) * _pauli_matrix('IY') + np.exp(-1j * np.pi / 4) * _pauli_matrix('IY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y})], np.sqrt(2) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_odd_y_phase_s5_96():
    H = np.exp(1j * np.pi / 4) * _pauli_matrix('IY') + np.exp(-1j * np.pi / 4) * _pauli_matrix('IY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y})], np.sqrt(2) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_phase_s5_97():
    H = np.exp(1j * np.pi / 6) * _pauli_matrix('XYX') + np.exp(-1j * np.pi / 6) * _pauli_matrix('XYX')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Y, 2: X})], 2 * np.cos(np.pi / 6) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_odd_y_phase_s5_98():
    H = np.exp(1j * np.pi / 6) * _pauli_matrix('XYX') + np.exp(-1j * np.pi / 6) * _pauli_matrix('XYX')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Y, 2: X})], 2 * np.cos(np.pi / 6) + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_even_y_s5_99():
    H = _pauli_matrix('YY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_even_y_s5_100():
    H = _pauli_matrix('YY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_even_y_s5_101():
    H = _pauli_matrix('YIY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: I, 2: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_even_y_s5_102():
    H = _pauli_matrix('YIY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: I, 2: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_odd_y_xy_s5_103():
    H = _pauli_matrix('XY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_odd_y_xy_s5_104():
    H = _pauli_matrix('XY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: X, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_yxy_s5_105():
    H = _pauli_matrix('YXY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X, 2: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_odd_y_yxy_s5_106():
    H = _pauli_matrix('YXY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X, 2: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_odd_y_iy_s5_107():
    H = _pauli_matrix('IY')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_odd_y_iy_s5_108():
    H = _pauli_matrix('IY')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_iyi_s5_109():
    H = _pauli_matrix('IYI')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y, 2: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_odd_y_iyi_s5_110():
    H = _pauli_matrix('IYI')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: I, 1: Y, 2: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_odd_y_yi_s5_111():
    H = _pauli_matrix('YI')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_odd_y_yi_s5_112():
    H = _pauli_matrix('YI')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_yii_s5_113():
    H = _pauli_matrix('YII')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: I, 2: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_odd_y_yii_s5_114():
    H = _pauli_matrix('YII')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: I, 2: I})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_2qubit_odd_y_yx_s5_115():
    H = _pauli_matrix('YX')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_2qubit_odd_y_yx_s5_116():
    H = _pauli_matrix('YX')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_3qubit_odd_y_yxx_s5_117():
    H = _pauli_matrix('YXX')
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X, 2: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_pauli_decompose_sparse_3qubit_odd_y_yxx_s5_118():
    H = _pauli_matrix('YXX')
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X, 2: X})], 1.0 + 0j, rtol=1e-08, atol=1e-09)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_qsc_noobs_r2_pauli_decompose_shape_mismatch_line536_3x3_s6_1():
    """Line 536: dense square matrix that is not 2**n triggers shape error."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_shape_mismatch_line536_5x5_s6_2():
    """Line 536 with 5x5 (square, not power of 2)."""
    H = np.eye(5, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_shape_mismatch_line536_pauli_true_s6_3():
    """Line 536 fires before padding when check_hermitian=True and pauli=True."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True, pauli=True)

def test_qsc_noobs_r2_pauli_decompose_shape_mismatch_line536_hermitian_3x3_s6_4():
    """Line 536 fires for a genuinely Hermitian 3x3 matrix too."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = A + A.conj().T
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_3x3_padding_reconstruction_s6_5():
    """Differential: 3x3 Hermitian with check_hermitian=False reconstructs via padding."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = A + A.conj().T
    res = pauli_decompose(H, check_hermitian=False)
    mat = qp.matrix(res)
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat[:3, :3], H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[3, :], 0, atol=1e-07)
    np.testing.assert_allclose(mat[:, 3], 0, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_5x5_padding_reconstruction_s6_6():
    """Differential: 5x5 Hermitian with check_hermitian=False reconstructs via padding to 8x8."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    H = A + A.conj().T
    res = pauli_decompose(H, check_hermitian=False)
    mat = qp.matrix(res)
    assert mat.shape == (8, 8)
    np.testing.assert_allclose(mat[:5, :5], H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[5:, :], 0, atol=1e-07)
    np.testing.assert_allclose(mat[:, 5:], 0, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_3x3_nonhermitian_check_false_s6_7():
    """Non-Hermitian 3x3 with check_hermitian=False still decomposes (padding)."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    res = pauli_decompose(A, check_hermitian=False)
    mat = qp.matrix(res)
    np.testing.assert_allclose(mat[:3, :3], A, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_sprod_dispatch_lines634_636_s6_8():
    """Lines 634-636: _pauli_sentence dispatch on SProd."""
    op = qp.s_prod(2.5, qp.PauliX(0))
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 2.5})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sprod_complex_scalar_s6_9():
    """SProd with complex scalar exercises the coeff*scalar multiplication."""
    op = qp.s_prod(1j, qp.PauliZ(1))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({1: Z}): 1j})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sprod_prod_base_s6_10():
    """SProd wrapping a Prod of Paulis exercises the loop over multiple PauliWords."""
    base = qp.prod(qp.PauliX(0), qp.PauliY(1))
    op = qp.s_prod(3.0, base)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Y}): 3.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sprod_identity_base_s6_11():
    """SProd wrapping Identity exercises the empty PauliWord branch."""
    op = qp.s_prod(4.0, qp.Identity(0))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 4.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sprod_public_roundtrip_s6_12():
    """Public pauli_sentence on SProd matches private dispatch."""
    op = qp.s_prod(1.5, qp.PauliY(2))
    ps_pub = pauli_sentence(op)
    ps_priv = _pauli_sentence(op)
    assert ps_pub == ps_priv
    expected = PauliSentence({PauliWord({2: Y}): 1.5})
    assert ps_pub == expected

def test_qsc_noobs_r2_pauli_sentence_sum_dispatch_lines649_652_s6_13():
    """Lines 649-652: _pauli_sentence dispatch on Sum."""
    op = qp.sum(qp.PauliX(0), qp.PauliY(1))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_three_terms_s6_14():
    """Sum with three terms accumulates via +=."""
    op = qp.sum(qp.PauliX(0), qp.PauliY(0), qp.PauliZ(0))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Y}): 1.0, PauliWord({0: Z}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_with_sprod_terms_s6_15():
    """Sum containing SProd terms exercises nested dispatch."""
    op = qp.sum(qp.s_prod(2.0, qp.PauliX(0)), qp.s_prod(3.0, qp.PauliZ(1)))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({1: Z}): 3.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_duplicate_terms_accumulate_s6_16():
    """Sum with duplicate Pauli terms accumulates coefficients via +=."""
    op = qp.sum(qp.PauliX(0), qp.PauliX(0))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 2.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_identity_term_s6_17():
    """Sum including Identity exercises the Identity dispatch inside Sum."""
    op = qp.sum(qp.Identity(0), qp.PauliX(1))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0, PauliWord({1: X}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_of_prods_s6_18():
    """Sum of Prod terms exercises nested Prod dispatch inside Sum."""
    op = qp.sum(qp.prod(qp.PauliX(0), qp.PauliZ(1)), qp.prod(qp.PauliY(0), qp.PauliY(1)))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): 1.0, PauliWord({0: Y, 1: Y}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_accumulation_identity_s6_19():
    """Sum where accumulation via += merges overlapping PauliWords."""
    op = qp.sum(qp.prod(qp.PauliX(0), qp.PauliX(1)), qp.prod(qp.PauliX(0), qp.PauliX(1)))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: X}): 2.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_public_sum_roundtrip_s6_20():
    """Public pauli_sentence on a Sum returns the same as _pauli_sentence."""
    op = qp.sum(qp.PauliX(0), qp.PauliY(1))
    ps_pub = pauli_sentence(op)
    ps_priv = _pauli_sentence(op)
    assert ps_pub == ps_priv
    assert is_pauli_sentence(op)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_qsc_noobs_r2_pauli_decompose_3x3_pauli_true_reconstruction_s7_1():
    """3x3 with pauli=True and check_hermitian=False returns PauliSentence that reconstructs."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = A + A.conj().T
    ps = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = qp.matrix(ps, wire_order=[0, 1])
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat[:3, :3], H, rtol=1e-06, atol=1e-07)
