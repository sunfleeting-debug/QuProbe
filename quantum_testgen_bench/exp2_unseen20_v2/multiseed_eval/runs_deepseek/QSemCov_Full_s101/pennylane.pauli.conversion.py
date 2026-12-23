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
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_complex_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _reconstruct_from_decomp(coeffs, obs, n):
    """Reconstruct dense matrix from coeffs and obs (list of lists of (char, wire))."""
    dim = 2 ** n
    mat = np.zeros((dim, dim), dtype=complex)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for c, term in zip(coeffs, obs):
        term_map = {w: ch for ch, w in term}
        op = np.array([[1.0 + 0j]])
        for w in range(n):
            ch = term_map.get(w, 'I')
            op = np.kron(op, pauli_mats[ch])
        mat += c * op
    return mat
from pennylane.pauli.pauli_arithmetic import op_map

def test_qsc_r1_validate_and_normalize_inputs_s5_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_matrix_shape_s5_2():
    _validate_sparse_matrix_shape((4, 4))
    _validate_sparse_matrix_shape((8, 8))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_generalized_pauli_decompose_complex_hermitian_s5_3():
    """Dense generalized decomposition on a complex Hermitian matrix."""
    H = _random_complex_hermitian(4, seed=7)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_non_hermitian_s5_4():
    """Non-Hermitian complex matrix: coefficients must be complex and reconstruct."""
    M = _random_complex_matrix(4, seed=11)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, 2)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_pauli_decompose_padding_s5_5():
    """Rectangular matrix with padding=True should be padded to power of 2."""
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True, padding=True)
    recon = _reconstruct_from_decomp(coeffs, obs, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_complex_s5_6():
    H = _random_complex_hermitian(4, seed=17)
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, 2)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_non_hermitian_s5_7():
    M = _random_complex_matrix(4, seed=19)
    M_sparse = sps.csr_matrix(M)
    coeffs, obs = _generalized_pauli_decompose_sparse(M_sparse, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, 2)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_pauli_decompose_sparse_padding_s5_8():
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    M_sparse = sps.csr_matrix(M)
    coeffs, obs = _generalized_pauli_decompose_sparse(M_sparse, pauli=True, padding=True)
    recon = _reconstruct_from_decomp(coeffs, obs, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dense_vs_sparse_equivalence_s5_9():
    """Cross-path equivalence: dense and sparse decompositions must agree."""
    H = _random_complex_hermitian(4, seed=23)
    c_d, o_d = _generalized_pauli_decompose(H, pauli=True)
    c_s, o_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)

    def to_dict(cs, os_):
        d = {}
        for c, term in zip(cs, os_):
            key = tuple(sorted(((w, ch) for ch, w in term)))
            d[key] = d.get(key, 0) + c
        return d
    dd = to_dict(c_d, o_d)
    ds = to_dict(c_s, o_s)
    keys = set(dd) | set(ds)
    for k in keys:
        np.testing.assert_allclose(dd.get(k, 0), ds.get(k, 0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_complex_s5_10():
    H = _random_complex_hermitian(4, seed=29)
    ham = pauli_decompose(H, pauli=False)
    mat = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_pauli_sentence_s5_11():
    H = _random_complex_hermitian(4, seed=31)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_hermitian_s5_12():
    H = _random_complex_hermitian(4, seed=37)
    H_sparse = sps.csr_matrix(H)
    ham = pauli_decompose(H_sparse, pauli=False)
    mat = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s5_13():
    M = _random_complex_matrix(4, seed=41)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(M, check_hermitian=True)
    ham = pauli_decompose(M, check_hermitian=False)
    mat = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s5_14():
    M = _random_complex_matrix(4, seed=43)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(M), check_hermitian=True)

def test_qsc_r1_pauli_decompose_wire_order_s5_15():
    H = _random_complex_hermitian(4, seed=47)
    ps = pauli_decompose(H, pauli=True, wire_order=['a', 'b'])
    assert set(ps.wires) <= {'a', 'b'}
    mat = ps.to_mat(wire_order=['a', 'b'])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_dispatch_s5_16():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})
    ps2 = pauli_sentence(ps)
    assert ps2 is ps
    assert pauli_sentence(qp.PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert pauli_sentence(qp.PauliY(1)) == PauliSentence({PauliWord({1: Y}): 1.0})
    assert pauli_sentence(qp.PauliZ(2)) == PauliSentence({PauliWord({2: Z}): 1.0})
    assert pauli_sentence(qp.Identity(0)) == PauliSentence({PauliWord({}): 1.0})
    prod = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps_prod = pauli_sentence(prod)
    assert ps_prod == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})
    sprod = 2.5j * qp.PauliX(0)
    ps_sprod = pauli_sentence(sprod)
    np.testing.assert_allclose(ps_sprod[PauliWord({0: X})], 2.5j)
    s = qp.PauliX(0) + 0.5 * qp.PauliZ(1)
    ps_sum = pauli_sentence(s)
    np.testing.assert_allclose(ps_sum[PauliWord({0: X})], 1.0)
    np.testing.assert_allclose(ps_sum[PauliWord({1: Z})], 0.5)

def test_qsc_r1_pauli_sentence_invalid_raises_s5_17():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_r1_is_pauli_sentence_s5_18():
    assert is_pauli_sentence(qp.PauliX(0))
    assert is_pauli_sentence(qp.PauliY(0))
    assert is_pauli_sentence(qp.PauliZ(0))
    assert is_pauli_sentence(qp.Identity(0))
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliZ(1)))
    assert is_pauli_sentence(2.0 * qp.PauliX(0))
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1))
    assert not is_pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_r1_pauli_sentence_linear_combination_s5_19():
    lc = qp.ops.LinearCombination([1.0, 2j], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(lc)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0)
    np.testing.assert_allclose(ps[PauliWord({1: Z})], 2j)

def test_qsc_r1_pauli_sentence_linear_combination_invalid_s5_20():
    lc = qp.ops.LinearCombination([1.0], [qp.RX(0.3, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(lc)

def test_qsc_r1_pauli_sentence_roundtrip_s5_21():
    """Round-trip: PauliSentence -> Hamiltonian -> PauliSentence."""
    H = _random_complex_hermitian(4, seed=59)
    ps = pauli_decompose(H, pauli=True)
    ham = qp.Hamiltonian([c for c in ps.values()], [qp.prod(*[op_map[ch](w) for w, ch in pw.items()]) if pw else qp.Identity(0) for pw in ps.keys()])
    ps2 = pauli_sentence(ham)
    for pw, c in ps.items():
        np.testing.assert_allclose(ps2.get(pw, 0), c, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_unitary_covariance_s5_22():
    """Covariance: pauli_decompose(V rho V†) reconstructs V rho V†."""
    rho = _random_complex_hermitian(4, seed=61)
    V = _random_complex_unitary(4, seed=67)
    rho_rot = V @ rho @ V.conj().T
    ps = pauli_decompose(rho_rot, pauli=True)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, rho_rot, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_identity_matrix_s5_23():
    """Identity matrix should decompose to a single identity term."""
    I4 = np.eye(4, dtype=complex)
    ps = pauli_decompose(I4, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: I})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_zero_matrix_s5_24():
    Z4 = sps.csr_matrix(np.zeros((4, 4), dtype=complex))
    ps = pauli_decompose(Z4, pauli=True)
    assert len(ps) == 0

def test_qsc_r1_pauli_decompose_sparse_identity_s5_25():
    I4 = sps.csr_matrix(np.eye(4, dtype=complex))
    ps = pauli_decompose(I4, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: I})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_rectangular_padding_s5_26():
    """Rectangular matrix with padding=True should be padded."""
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    ham = pauli_decompose(M, check_hermitian=False)
    mat = qp.matrix(ham, wire_order=[0, 1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_empty_raises_s5_27():
    empty = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(empty, check_hermitian=False)

def test_qsc_r1_pauli_decompose_sparse_non_square_raises_s5_28():
    M = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(M, check_hermitian=False)

def test_qsc_r1_pauli_decompose_sparse_non_power_of_2_raises_s5_29():
    M = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(M, check_hermitian=False)

def test_qsc_r1_pauli_decompose_wire_order_mismatch_raises_s5_30():
    H = _random_complex_hermitian(4, seed=71)
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(H, wire_order=[0])

def test_qsc_r1_pauli_decompose_3_qubit_complex_s5_31():
    """3-qubit complex Hermitian matrix decomposition."""
    H = _random_complex_hermitian(8, seed=73)
    ps = pauli_decompose(H, pauli=True)
    mat = ps.to_mat(wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_3_qubit_complex_s5_32():
    H = _random_complex_hermitian(8, seed=79)
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True)
    mat = ps.to_mat(wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_prod_complex_s5_33():
    """Prod of Pauli operators with complex scalar."""
    prod = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(prod)
    assert len(ps) == 1
    pw = next(iter(ps))
    assert pw == PauliWord({0: X, 1: Y, 2: Z})
    np.testing.assert_allclose(ps[pw], 1.0)

def test_qsc_r1_pauli_sentence_sprod_complex_scalar_s5_34():
    """SProd with complex scalar preserves imaginary part."""
    sprod = (1.5 - 2.3j) * qp.PauliZ(0)
    ps = pauli_sentence(sprod)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.5 - 2.3j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_sum_complex_s5_35():
    """Sum of Pauli operators with complex coefficients."""
    s = 1.0 * qp.PauliX(0) + 2j * qp.PauliY(1) + 0.5 * qp.PauliZ(0)
    ps = pauli_sentence(s)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 2j)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.5)

def test_qsc_r1_pauli_sentence_identity_dispatch_s5_36():
    """Identity operator dispatches to empty PauliWord."""
    ps = pauli_sentence(qp.Identity(0))
    assert PauliWord({}) in ps
    np.testing.assert_allclose(ps[PauliWord({})], 1.0)

def test_qsc_r1_pauli_decompose_hermitian_check_off_s5_37():
    """check_hermitian=False allows non-Hermitian complex matrices."""
    M = _random_complex_matrix(4, seed=83)
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)
    assert any((abs(np.imag(c)) > 0.001 for c in ps.values()))

def test_qsc_r1_pauli_decompose_sparse_check_off_s5_38():
    M = _random_complex_matrix(4, seed=89)
    ps = pauli_decompose(sps.csr_matrix(M), pauli=True, check_hermitian=False)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_non_pauli_obs_s5_39():
    """pauli=False returns operator objects, not tuples."""
    H = _random_complex_hermitian(4, seed=97)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=False)
    assert len(coeffs) == len(obs)
    for o in obs:
        assert hasattr(o, 'matrix') or hasattr(o, 'wires')

def test_qsc_r1_generalized_decompose_sparse_non_pauli_obs_s5_40():
    H = _random_complex_hermitian(4, seed=101)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=False)
    assert len(coeffs) == len(obs)
    for o in obs:
        assert hasattr(o, 'matrix') or hasattr(o, 'wires')

def test_qsc_r1_pauli_decompose_sparse_1_qubit_complex_s5_41():
    H = np.array([[0.7, 0.2 - 0.5j], [0.2 + 0.5j, -0.3]], dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hermitian_tolerance_s5_42():
    """A matrix with tiny Hermiticity violation within tolerance should pass."""
    H = _random_complex_hermitian(4, seed=103)
    H_pert = H.copy()
    H_pert[0, 1] += 1e-10
    ps = pauli_decompose(H_pert, pauli=True)
    assert isinstance(ps, PauliSentence)

def test_qsc_r1_pauli_decompose_sparse_hermitian_tolerance_s5_43():
    H = _random_complex_hermitian(4, seed=107)
    H_pert = H.copy()
    H_pert[0, 1] += 1e-10
    ps = pauli_decompose(sps.csr_matrix(H_pert), pauli=True)
    assert isinstance(ps, PauliSentence)

def test_qsc_r1_pauli_sentence_linear_combination_complex_coeffs_s5_44():
    """LinearCombination with complex coefficients."""
    lc = qp.ops.LinearCombination([1.0 + 2j, -0.5j], [qp.PauliX(0), qp.PauliY(1)])
    ps = pauli_sentence(lc)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0 + 2j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], -0.5j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_prod_with_identity_s5_45():
    """Prod containing Identity should still produce correct PauliWord."""
    prod = qp.prod(qp.Identity(0), qp.PauliX(1))
    ps = pauli_sentence(prod)
    assert len(ps) == 1
    pw = next(iter(ps))
    assert pw == PauliWord({1: X})
    np.testing.assert_allclose(ps[pw], 1.0)

def test_qsc_r1_pauli_decompose_sparse_entangled_state_s5_46():
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_asymmetric_2qubit_s5_47():
    """Asymmetric 2-qubit operator (not symmetric under qubit swap)."""
    M = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]], dtype=complex)
    ps = pauli_decompose(M, pauli=True)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_asymmetric_2qubit_s5_48():
    M = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]], dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(M), pauli=True)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_hermitian_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_complex_matrix_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _random_complex_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _reconstruct_from_decomp_s6(coeffs, obs, n):
    """Reconstruct dense matrix from coeffs and obs (list of lists of (char, wire))."""
    dim = 2 ** n
    mat = np.zeros((dim, dim), dtype=complex)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for c, term in zip(coeffs, obs):
        term_map = {w: ch for ch, w in term}
        op = np.array([[1.0 + 0j]])
        for w in range(n):
            ch = term_map.get(w, 'I')
            op = np.kron(op, pauli_mats[ch])
        mat += c * op
    return mat

def test_qsc_r1_check_hermitian_sparse_non_getH_path_s6_1():
    """Force the `H.transpose().conjugate()` branch (no getH attribute) with a
    non-degenerate complex Hermitian sparse matrix."""
    H_dense = np.array([[1.0 + 0j, 0.3 + 0.7j, 0.0, 0.0], [0.3 - 0.7j, -0.5 + 0j, 0.0, 0.0], [0.0, 0.0, 0.2 + 0j, -0.4 + 0.9j], [0.0, 0.0, -0.4 - 0.9j, 0.8 + 0j]], dtype=complex)
    H = sps.csr_matrix(H_dense)

    class _NoGetH:

        def __init__(self, mat):
            self._mat = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('no getH')
            return getattr(self._mat, name)

        def __sub__(self, other):
            return self._mat - other
    wrapped = _NoGetH(H)
    _check_hermitian_sparse(wrapped)
    H_bad_dense = H_dense.copy()
    H_bad_dense[0, 1] = 0.3 + 0.7j
    H_bad_dense[1, 0] = 0.3 + 0.7j
    H_bad = sps.csr_matrix(H_bad_dense)
    wrapped_bad = _NoGetH(H_bad)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapped_bad)

def test_qsc_r1_check_hermitian_sparse_getH_path_s6_2():
    """Exercise the getH branch with a complex Hermitian sparse matrix."""
    H_dense = np.array([[2.0 + 0j, 0.5 - 1.2j], [0.5 + 1.2j, -1.0 + 0j]], dtype=complex)
    H = sps.csr_matrix(H_dense)
    assert hasattr(H, 'getH')
    _check_hermitian_sparse(H)
    H_bad = H_dense.copy()
    H_bad[0, 1] = 0.5 - 1.2j
    H_bad[1, 0] = 0.5 - 1.2j
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(H_bad))

def test_qsc_r1_pauli_decompose_odd_y_pauli_string_s6_3():
    """Decompose a Pauli string with an odd number of Y factors."""
    IY = np.kron(np.eye(2), np.array([[0, -1j], [1j, 0]], dtype=complex))
    ps = pauli_decompose(IY, pauli=True)
    assert PauliWord({0: I, 1: Y}) in ps or PauliWord({1: Y}) in ps
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, IY, rtol=1e-06, atol=1e-07)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    XYX = np.kron(np.kron(X_mat, Y_mat), X_mat)
    ps3 = pauli_decompose(XYX, pauli=True)
    mat3 = ps3.to_mat(wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat3, XYX, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_phase_state_s6_4():
    """Decompose a density matrix from a complex-phase statevector."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(rho, pauli=True)
    mat = ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_y = np.real(np.trace(rho @ Y_mat))
    actual_y = 2.0 * np.real(ps.get(PauliWord({0: Y}), 0.0))
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_hermitian_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_complex_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _pauli_matrix_from_word(word):
    """Build dense matrix for a Pauli word string like 'IXYZ' (wire 0 leftmost)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_pauli_sentence(ps, num_qubits):
    """Reconstruct dense matrix from a PauliSentence over `num_qubits` wires."""
    d = 2 ** num_qubits
    out = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        word = ''.join((pw[pw.wires[i]] if pw.wires[i] in pw else 'I' for i in range(num_qubits)))
        full = ['I'] * num_qubits
        for w, p in pw.items():
            full[w] = p
        word = ''.join(full)
        out += coeff * _pauli_matrix_from_word(word)
    return out

def test_qsc_r2_pauli_decompose_line536_rectangular_check_hermitian_s7_1():
    """Line 536: check_hermitian=True with a non-square matrix must raise the
    documented shape error before any Hermiticity check."""
    H = np.arange(8, dtype=complex).reshape(2, 4)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_line536_rectangular_sparse_s7_2():
    """Line 536 also reachable for sparse rectangular matrices when
    check_hermitian=True (sparse validation happens first, so use a shape that
    passes _validate_sparse_matrix_shape? No: sparse validation rejects
    non-square first. Verify the dense path is the one that hits 536 and that
    sparse non-square raises the sparse-specific message.)"""
    H_sparse = sps.csr_matrix(np.arange(8, dtype=complex).reshape(2, 4))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H_sparse, check_hermitian=True)

def test_qsc_r2_pauli_sentence_sprod_branch_s7_3():
    """Lines 634-636: SProd dispatch in _pauli_sentence scales every coefficient."""
    base = PauliWord({0: X, 1: Z})
    op = qp.s_prod(2.5 + 1.5j, qp.prod(qp.PauliX(0), qp.PauliZ(1)))
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    (pw, coeff), = ps.items()
    assert pw == base
    np.testing.assert_allclose(coeff, 2.5 + 1.5j, rtol=1e-09, atol=1e-12)
    sum_op = qp.sum(qp.PauliX(0), qp.PauliZ(1))
    sprod_sum = qp.s_prod(-3.0 + 0.5j, sum_op)
    ps2 = _pauli_sentence(sprod_sum)
    assert len(ps2) == 2
    np.testing.assert_allclose(ps2[PauliWord({0: X})], -3.0 + 0.5j, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(ps2[PauliWord({1: Z})], -3.0 + 0.5j, rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_sentence_sum_branch_s7_4():
    """Lines 649-652: Sum dispatch in _pauli_sentence accumulates terms."""
    op = qp.sum(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(0))
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 3
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-09, atol=1e-12)
    op_dup = qp.sum(qp.PauliX(0), qp.s_prod(2.0, qp.PauliX(0)))
    ps_dup = _pauli_sentence(op_dup)
    assert len(ps_dup) == 1
    np.testing.assert_allclose(ps_dup[PauliWord({0: X})], 3.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_sentence_sum_nested_and_identity_s7_5():
    """Sum containing Identity and nested Sums exercises the loop fully."""
    op = qp.sum(qp.Identity(0), qp.sum(qp.PauliX(0), qp.PauliZ(1)))
    ps = _pauli_sentence(op)
    assert len(ps) == 3
    np.testing.assert_allclose(ps[PauliWord({})], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({1: Z})], 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_decompose_wire_order_s7_6():
    """wire_order relabels the resulting Pauli words."""
    H = _pauli_matrix_from_word('XZ')
    ps = pauli_decompose(H, pauli=True, wire_order=[5, 2])
    assert PauliWord({5: X, 2: Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({5: X, 2: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s7_7():
    """check_hermitian=True rejects non-Hermitian dense matrices."""
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    rec = _reconstruct_from_pauli_sentence(ps, 1)
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_raises_s7_8():
    """Sparse non-Hermitian matrix raises via _check_hermitian_sparse."""
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_validate_inputs_errors_s7_9():
    """_validate_and_normalize_decomposition_inputs error contracts."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wo) == [0, 1]

def test_qsc_r2_validate_sparse_shape_errors_s7_10():
    """_validate_sparse_matrix_shape error contracts."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_r2_check_hermitian_sparse_contract_s7_11():
    """_check_hermitian_sparse accepts Hermitian and rejects non-Hermitian."""
    H = _random_complex_hermitian_s7(4, seed=3)
    assert _check_hermitian_sparse(sps.csr_matrix(H)) is None
    H_bad = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(H_bad))

def test_qsc_r2_pauli_sentence_dispatch_all_types_s7_12():
    """pauli_sentence handles PauliWord, PauliSentence, Pauli ops, Prod, SProd, Sum."""
    pw = PauliWord({0: X, 1: Y})
    ps_from_pw = pauli_sentence(pw)
    assert ps_from_pw == PauliSentence({pw: 1.0})
    ps_in = PauliSentence({pw: 2.0})
    assert pauli_sentence(ps_in) is ps_in
    for op, expected_word in [(qp.PauliX(0), PauliWord({0: X})), (qp.PauliY(1), PauliWord({1: Y})), (qp.PauliZ(2), PauliWord({2: Z})), (qp.Identity(0), PauliWord({}))]:
        ps = pauli_sentence(op)
        assert ps == PauliSentence({expected_word: 1.0})
    prod_op = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps_prod = pauli_sentence(prod_op)
    assert ps_prod == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})
    sprod_op = qp.s_prod(2.0, qp.PauliX(0))
    ps_sprod = pauli_sentence(sprod_op)
    assert ps_sprod == PauliSentence({PauliWord({0: X}): 2.0})
    sum_op = qp.sum(qp.PauliX(0), qp.PauliZ(1))
    ps_sum = pauli_sentence(sum_op)
    assert ps_sum == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})

def test_qsc_r2_pauli_sentence_invalid_raises_s7_13():
    """Non-Pauli operators must raise ValueError."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.3, wires=0))
    lc = qp.ops.LinearCombination([1.0], [qp.RX(0.3, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(lc)

def test_qsc_r2_is_pauli_sentence_s7_14():
    """is_pauli_sentence returns True for Pauli ops and False for non-Pauli."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliZ(1))) is True
    assert is_pauli_sentence(qp.s_prod(2.0, qp.PauliX(0))) is True
    assert is_pauli_sentence(qp.sum(qp.PauliX(0), qp.PauliZ(1))) is True
    assert is_pauli_sentence(qp.RX(0.3, wires=0)) is False

def test_qsc_r2_pauli_decompose_non_commuting_pair_s7_15():
    """[I5] Decompose a non-commuting pair sum and verify reconstruction."""
    A = _pauli_matrix_from_word('X')
    B = _pauli_matrix_from_word('Y') + 0.5 * _pauli_matrix_from_word('Z')
    assert np.linalg.norm(A @ B - B @ A) > 0
    H = A + B
    ps = pauli_decompose(H, pauli=True)
    rec = _reconstruct_from_pauli_sentence(ps, 1)
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_decompose_pauli_false_returns_ops_s7_16():
    """pauli=False returns operator objects, not wire-char tuples."""
    H = _random_complex_hermitian_s7(4, seed=41)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=False)
    assert len(coeffs) == len(obs)
    assert all((hasattr(o, 'wires') for o in obs))
    rec = sum((c * qp.matrix(o) for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_decompose_sparse_pauli_false_s7_17():
    """Sparse generalized decomposition with pauli=False returns operator objects."""
    H = _random_complex_hermitian_s7(4, seed=43)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=False)
    assert len(coeffs) == len(obs)
    assert all((hasattr(o, 'wires') for o in obs))
    rec = sum((c * qp.matrix(o) for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_hermitian_s8(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_complex_unitary_s8(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_density_matrix_s8(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _pauli_matrix_from_word_s8(word):
    """Build dense matrix for a Pauli word string like 'IXYZ' (wire 0 leftmost)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_pauli_sentence_s8(ps, num_qubits):
    """Reconstruct dense matrix from a PauliSentence over `num_qubits` wires."""
    d = 2 ** num_qubits
    out = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        full = ['I'] * num_qubits
        for w, p in pw.items():
            full[w] = p
        word = ''.join(full)
        out += coeff * _pauli_matrix_from_word_s8(word)
    return out

def _term_to_pauli_word(term):
    """Convert a decomposition term (list of (label, wire) pairs) to a PauliWord."""
    return PauliWord({w: o for o, w in term if o != 'I'})

def test_qsc_r2_dense_vs_sparse_decomposition_agreement_s8_1():
    """[O4] Dense and sparse generalized decompositions must agree exactly on
    the same complex Hermitian matrix."""
    H = _random_complex_hermitian_s8(4, seed=7)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    ps_d = PauliSentence({_term_to_pauli_word(term): c for c, term in zip(coeffs_d, obs_d)})
    ps_s = PauliSentence({_term_to_pauli_word(term): c for c, term in zip(coeffs_s, obs_s)})
    rec_d = _reconstruct_from_pauli_sentence_s8(ps_d, 2)
    rec_s = _reconstruct_from_pauli_sentence_s8(ps_s, 2)
    np.testing.assert_allclose(rec_d, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_s, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_d, rec_s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_roundtrip_complex_hermitian_s8_2():
    """[O1][O3] pauli_decompose -> PauliSentence -> dense reconstruction."""
    H = _random_complex_hermitian_s8(4, seed=11)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    rec = _reconstruct_from_pauli_sentence_s8(ps, 2)
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)
    ham = pauli_decompose(H, pauli=False)
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_decompose_padding_rectangular_s8_3():
    """padding=True allows rectangular matrices in generalized decomposition."""
    H = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True, padding=True)
    ps = PauliSentence({_term_to_pauli_word(term): c for c, term in zip(coeffs, obs)})
    rec = _reconstruct_from_pauli_sentence_s8(ps, 2)
    np.testing.assert_allclose(rec[:2, :3], H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec[2:, :], 0.0, atol=1e-07)
    np.testing.assert_allclose(rec[:, 3:], 0.0, atol=1e-07)

def test_qsc_r2_generalized_decompose_sparse_padding_s8_4():
    """Sparse generalized decomposition with padding on rectangular input."""
    H = sps.csr_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True, padding=True)
    ps = PauliSentence({_term_to_pauli_word(term): c for c, term in zip(coeffs, obs)})
    rec = _reconstruct_from_pauli_sentence_s8(ps, 2)
    np.testing.assert_allclose(rec[:2, :3], H.toarray(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_odd_y_strings_s8_5():
    """[I6] Odd-Y Pauli strings (e.g. IY, XYX) decompose with correct complex
    coefficients and reconstruct exactly."""
    for word in ['IY', 'XYX']:
        H = _pauli_matrix_from_word_s8(word)
        ps = pauli_decompose(H, pauli=True)
        rec = _reconstruct_from_pauli_sentence_s8(ps, len(word))
        np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)
        expected_pw = PauliWord({i: ch for i, ch in enumerate(word) if ch != 'I'})
        np.testing.assert_allclose(ps[expected_pw], 1.0, rtol=1e-06, atol=1e-07)
