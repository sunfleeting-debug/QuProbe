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

def _random_complex_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_general_complex(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _reconstruct_from_decomp(coeffs, obs, pauli=True):
    """Reconstruct dense matrix from (coeffs, obs) returned by generalized decomp."""
    if pauli:
        n = max((w for term in obs for _, w in term), default=-1) + 1
        dim = 2 ** n
        mat = np.zeros((dim, dim), dtype=complex)
        for c, term in zip(coeffs, obs):
            op = np.eye(1, dtype=complex)
            ops_by_wire = {}
            for ch, w in term:
                ops_by_wire[w] = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]])}[ch]
            for w in range(n):
                op = np.kron(op, ops_by_wire.get(w, np.eye(2)))
            mat += c * op
        return mat
    else:
        dim = 2 ** len(obs[0].wires) if obs else 1
        mat = np.zeros((dim, dim), dtype=complex)
        for c, o in zip(coeffs, obs):
            mat += c * qp.matrix(o)
        return mat

def test_qsc_r1_check_hermitian_sparse_getH_path_s5_1():
    """Exercise the H.getH() branch of _check_hermitian_sparse with a complex Hermitian sparse matrix."""
    rho = _random_complex_hermitian(4, seed=7)
    H = sps.csr_matrix(rho)
    assert hasattr(H, 'getH')
    _check_hermitian_sparse(H)

def test_qsc_r1_check_hermitian_sparse_non_hermitian_complex_s5_2():
    """Non-Hermitian complex sparse matrix must raise with max diff reported."""
    A = _random_general_complex(4, seed=13)
    assert not np.allclose(A, A.conj().T)
    H = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_check_hermitian_sparse_non_hermitian_fallback_path_s5_3():
    """Non-Hermitian complex sparse matrix through the transpose().conjugate() branch."""
    A = _random_general_complex(4, seed=17)
    H = sps.csr_matrix(A)

    class _StrictNoGetH:

        def __init__(self, inner):
            self._inner = inner
            self.shape = inner.shape

        def __getattribute__(self, name):
            if name == 'getH':
                raise AttributeError('no getH')
            return super().__getattribute__(name)

        def __sub__(self, other):
            return self._inner - other

        def transpose(self):
            return self._inner.transpose()

        def conjugate(self):
            return self._inner.conjugate()

        def __getattr__(self, name):
            return getattr(self._inner, name)
    strict = _StrictNoGetH(H)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(strict)

def test_qsc_r1_validate_and_normalize_inputs_s5_4():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_r1_validate_and_normalize_inputs_errors_s5_5():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

def test_qsc_r1_validate_sparse_matrix_shape_errors_s5_6():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))
    _validate_sparse_matrix_shape((4, 4))

def test_qsc_r1_generalized_decompose_complex_hermitian_s5_7():
    """Complex Hermitian matrix: dense generalized decomposition reconstructs exactly."""
    rho = _random_complex_hermitian(4, seed=21)
    coeffs, obs = _generalized_pauli_decompose(rho, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_complex_unitary_s5_8():
    """Complex unitary (non-Hermitian) — check exact reconstruction including imaginary parts."""
    U = _random_complex_unitary(4, seed=23)
    coeffs, obs = _generalized_pauli_decompose(U, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon, U, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_decompose_general_complex_s5_9():
    """General non-Hermitian complex matrix — full reconstruction."""
    A = _random_general_complex(4, seed=29)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_padding_s5_10():
    """Padding a rectangular matrix to power-of-2 square."""
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(A, padding=True, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon[:2, :3], A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_sparse_complex_hermitian_s5_11():
    rho = _random_complex_hermitian(4, seed=37)
    H = sps.csr_matrix(rho)
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_sparse_complex_unitary_s5_12():
    U = _random_complex_unitary(4, seed=41)
    H = sps.csr_matrix(U)
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon, U, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_decompose_sparse_matches_dense_s5_13():
    """Sparse and dense decompositions must agree on the same complex input."""
    A = _random_general_complex(4, seed=43)
    H = sps.csr_matrix(A)
    c_d, o_d = _generalized_pauli_decompose(A, pauli=True)
    c_s, o_s = _generalized_pauli_decompose_sparse(H, pauli=True)
    np.testing.assert_allclose(_reconstruct_from_decomp(c_d, o_d, pauli=True), _reconstruct_from_decomp(c_s, o_s, pauli=True), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_sparse_padding_s5_14():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    H = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(H, padding=True, pauli=True)
    recon = _reconstruct_from_decomp(coeffs, obs, pauli=True)
    np.testing.assert_allclose(recon[:2, :3], A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_hermitian_dense_s5_15():
    rho = _random_complex_hermitian(4, seed=53)
    H = pauli_decompose(rho)
    mat = qp.matrix(H)
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_hermitian_sparse_s5_16():
    rho = _random_complex_hermitian(4, seed=59)
    H = pauli_decompose(sps.csr_matrix(rho))
    mat = qp.matrix(H)
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s5_17():
    A = _random_general_complex(4, seed=67)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_r1_pauli_decompose_non_hermitian_sparse_raises_s5_18():
    A = _random_general_complex(4, seed=71)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A))

def test_qsc_r1_pauli_decompose_check_hermitian_false_s5_19():
    """With check_hermitian=False, non-Hermitian complex matrices are decomposed."""
    A = _random_general_complex(4, seed=73)
    H = pauli_decompose(A, check_hermitian=False)
    mat = qp.matrix(H)
    np.testing.assert_allclose(mat, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_wire_order_s5_20():
    rho = _random_complex_hermitian(4, seed=79)
    H = pauli_decompose(rho, wire_order=['a', 'b'])
    assert set(H.wires) == {'a', 'b'}
    mat = qp.matrix(H, wire_order=['a', 'b'])
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hide_identity_s5_21():
    rho = _random_complex_hermitian(4, seed=83)
    H = pauli_decompose(rho, hide_identity=True)
    for op in H.ops:
        assert not isinstance(op, qp.Identity)
    mat = qp.matrix(H)
    diff = rho - mat
    np.testing.assert_allclose(diff, np.eye(4) * np.trace(diff) / 4, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_pauli_word_s5_22():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_from_pauli_sentence_s5_23():
    pw = PauliWord({0: Z})
    ps_in = PauliSentence({pw: 2.5})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r1_pauli_sentence_from_ops_s5_24():
    op = qp.PauliX(0) @ qp.PauliY(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: X, 1: Y})] == 1.0

def test_qsc_r1_pauli_sentence_from_sprod_s5_25():
    op = 2.5 * qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: Z})] == pytest.approx(2.5)

def test_qsc_r1_pauli_sentence_from_sum_s5_26():
    op = qp.PauliX(0) + 3.0 * qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X})] == pytest.approx(1.0)
    assert ps[PauliWord({1: Z})] == pytest.approx(3.0)

def test_qsc_r1_pauli_sentence_from_identity_s5_27():
    ps = pauli_sentence(qp.Identity(0))
    assert ps[PauliWord({})] == 1.0

def test_qsc_r1_pauli_sentence_invalid_op_raises_s5_28():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.37, wires=0))

def test_qsc_r1_is_pauli_sentence_true_false_s5_29():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.RX(0.37, wires=0)) is False

def test_qsc_r1_pauli_sentence_roundtrip_complex_coeffs_s5_30():
    """Complex coefficients preserved through pauli_sentence."""
    pw = PauliWord({0: X, 1: Z})
    ps_in = PauliSentence({pw: 1.5 + 2.5j})
    ps_out = pauli_sentence(ps_in)
    assert ps_out[pw] == pytest.approx(1.5 + 2.5j)

def test_qsc_r1_odd_y_pauli_string_decomposition_s5_31():
    """Decompose a Hermitian operator containing an odd number of Y factors."""
    op = qp.PauliY(1)
    mat = qp.matrix(op)
    H = pauli_decompose(mat)
    np.testing.assert_allclose(qp.matrix(H), mat, rtol=1e-06, atol=1e-07)
    op2 = qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliX(2)
    mat2 = qp.matrix(op2)
    H2 = pauli_decompose(mat2)
    np.testing.assert_allclose(qp.matrix(H2), mat2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_rich_hermitian_decomposition_s5_32():
    """Hermitian combination with complex-phase off-diagonals."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    H = pauli_decompose(rho)
    np.testing.assert_allclose(qp.matrix(H), rho, rtol=1e-06, atol=1e-07)
    for c in H.coeffs:
        assert np.isreal(c) or abs(np.imag(c)) < 1e-08

def test_qsc_r1_entangled_state_density_decomposition_s5_33():
    """Entangled 2-qubit state with complex phase."""
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    H = pauli_decompose(rho)
    np.testing.assert_allclose(qp.matrix(H), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decomposition_unitary_covariance_s5_34():
    """Decomposition of V rho V† reconstructs V rho V† exactly."""
    rho = _random_complex_hermitian(4, seed=89)
    V = _random_complex_unitary(4, seed=97)
    rho2 = V @ rho @ V.conj().T
    H2 = pauli_decompose(rho2)
    np.testing.assert_allclose(qp.matrix(H2), rho2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decomposition_adjoint_equivariance_s5_35():
    """Decomposition of A† is the adjoint of decomposition of A (coeffs conjugated)."""
    A = _random_general_complex(4, seed=101)
    c1, o1 = _generalized_pauli_decompose(A, pauli=True)
    c2, o2 = _generalized_pauli_decompose(A.conj().T, pauli=True)
    m1 = _reconstruct_from_decomp(c1, o1, pauli=True)
    m2 = _reconstruct_from_decomp(c2, o2, pauli=True)
    np.testing.assert_allclose(m2, m1.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_dense_pauli_decompose_agreement_s5_36():
    """pauli_decompose on dense vs sparse gives identical Hamiltonians."""
    rho = _random_complex_hermitian(4, seed=103)
    H_dense = pauli_decompose(rho)
    H_sparse = pauli_decompose(sps.csr_matrix(rho))
    np.testing.assert_allclose(qp.matrix(H_dense), qp.matrix(H_sparse), rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_identity_matrix_s5_37():
    I4 = np.eye(4, dtype=complex)
    H = pauli_decompose(I4)
    np.testing.assert_allclose(qp.matrix(H), I4, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_single_qubit_complex_s5_38():
    """Single-qubit complex Hermitian matrix."""
    rho = _random_complex_hermitian(2, seed=109)
    H = pauli_decompose(rho)
    np.testing.assert_allclose(qp.matrix(H), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_three_qubit_complex_s5_39():
    """Three-qubit complex Hermitian matrix (dim=8)."""
    rho = _random_complex_hermitian(8, seed=113)
    H = pauli_decompose(rho)
    np.testing.assert_allclose(qp.matrix(H), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_three_qubit_sparse_s5_40():
    rho = _random_complex_hermitian(8, seed=127)
    H = pauli_decompose(sps.csr_matrix(rho))
    np.testing.assert_allclose(qp.matrix(H), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_rectangular_padding_s5_41():
    """Rectangular matrix with padding=True."""
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    H = pauli_decompose(A, check_hermitian=False)
    mat = qp.matrix(H)
    np.testing.assert_allclose(mat[:3, :2], A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_empty_sparse_raises_s5_42():
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H)

def test_qsc_r1_pauli_sentence_complex_linear_combination_s5_43():
    """LinearCombination with complex scalar coefficients."""
    op = 1.5j * qp.PauliX(0) + (2.0 - 1j) * qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X})] == pytest.approx(1.5j)
    assert ps[PauliWord({1: Z})] == pytest.approx(2.0 - 1j)

def test_qsc_r1_pauli_sentence_prod_of_three_s5_44():
    """Product of three Pauli operators."""
    op = qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X, 1: Y, 2: Z})] == 1.0

def test_qsc_r1_pauli_sentence_nested_sprod_s5_45():
    """SProd wrapping a Prod."""
    op = 3.0 * (qp.PauliX(0) @ qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X, 1: Z})] == pytest.approx(3.0)

def test_qsc_r1_non_commuting_pair_decomposition_s5_46():
    """Decompose A and B where [A, B] != 0; verify both reconstructions."""
    A = _random_complex_hermitian(4, seed=131)
    B = _random_complex_hermitian(4, seed=137)
    assert not np.allclose(A @ B, B @ A)
    HA = pauli_decompose(A)
    HB = pauli_decompose(B)
    np.testing.assert_allclose(qp.matrix(HA), A, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(HB), B, rtol=1e-06, atol=1e-07)

def test_qsc_r1_asymmetric_two_qubit_decomposition_s5_47():
    """Asymmetric 2-qubit Hermitian matrix (not symmetric under qubit swap)."""
    rng = np.random.default_rng(139)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_mat = A @ A.conj().T
    H_mat = H_mat / np.trace(H_mat)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert not np.allclose(H_mat, swap @ H_mat @ swap)
    H = pauli_decompose(H_mat)
    np.testing.assert_allclose(qp.matrix(H), H_mat, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_hermitian_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _pauli_word_matrix(pw, n_wires):
    """Build the dense matrix of a PauliWord on n_wires wires (wire order 0..n-1)."""
    ops = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]])}
    mat = np.eye(1, dtype=complex)
    for w in range(n_wires):
        ch = pw[w] if w in pw else 'I'
        mat = np.kron(mat, ops[ch])
    return mat

def _reconstruct_from_decomp_s6(coeffs, obs, pauli=True):
    """Reconstruct dense matrix from (coeffs, obs) returned by generalized decomp."""
    if pauli:
        n = max((w for term in obs for _, w in term), default=-1) + 1
        dim = 2 ** n
        mat = np.zeros((dim, dim), dtype=complex)
        for c, term in zip(coeffs, obs):
            op = np.eye(1, dtype=complex)
            ops_by_wire = {}
            for ch, w in term:
                ops_by_wire[w] = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]])}[ch]
            for w in range(n):
                op = np.kron(op, ops_by_wire.get(w, np.eye(2)))
            mat += c * op
        return mat
    else:
        dim = 2 ** len(obs[0].wires) if obs else 1
        mat = np.zeros((dim, dim), dtype=complex)
        for c, o in zip(coeffs, obs):
            mat += c * qp.matrix(o)
        return mat

def test_qsc_r1_pauli_decompose_pauli_sentence_output_s6_1():
    rho = _random_complex_hermitian_s6(4, seed=61)
    ps = pauli_decompose(rho, pauli=True)
    assert isinstance(ps, PauliSentence)
    n_wires = len(ps.wires) if len(ps.wires) > 0 else 2
    mat = np.zeros((2 ** n_wires, 2 ** n_wires), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_word_matrix(pw, n_wires)
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_dense_pauli_sentence_agreement_s6_2():
    rho = _random_complex_hermitian_s6(4, seed=107)
    ps_dense = pauli_decompose(rho, pauli=True)
    ps_sparse = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    n_wires = max(len(ps_dense.wires), len(ps_sparse.wires), 2)
    m_d = np.zeros((2 ** n_wires, 2 ** n_wires), dtype=complex)
    for pw, c in ps_dense.items():
        m_d += c * _pauli_word_matrix(pw, n_wires)
    m_s = np.zeros((2 ** n_wires, 2 ** n_wires), dtype=complex)
    for pw, c in ps_sparse.items():
        m_s += c * _pauli_word_matrix(pw, n_wires)
    np.testing.assert_allclose(m_d, m_s, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix(word):
    """Explicit dense matrix for a Pauli word string like 'IXYZ' (qubit 0 = leftmost)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _random_hermitian(dim, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return (A + A.conj().T) / 2

def _random_unitary(dim, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_check_hermitian_sparse_fallback_transpose_conjugate_s7_1():
    """Force the `H.transpose().conjugate()` fallback (no `getH` attribute).

    Uses a non-degenerate complex Hermitian sparse matrix so the adjoint
    computation is genuinely exercised and the result is non-trivial.
    """
    H_dense = _random_hermitian(4, seed=11)
    assert np.max(np.abs(H_dense.imag)) > 0.001

    class _NoGetH:
        """Sparse-like wrapper exposing transpose()/conjugate() but no getH()."""

        def __init__(self, mat):
            self._m = mat

        def transpose(self):
            return _NoGetH(self._m.transpose())

        def conjugate(self):
            return _NoGetH(self._m.conjugate())

        def __sub__(self, other):
            return _NoGetH(self._m - other._m)

        def eliminate_zeros(self):
            return None

        @property
        def nnz(self):
            return int(np.count_nonzero(self._m))

        @property
        def data(self):
            return self._m[np.nonzero(self._m)]
    wrapper = _NoGetH(H_dense)
    assert not hasattr(wrapper, 'getH')
    assert _check_hermitian_sparse(wrapper) is None
    A = np.random.default_rng(3).normal(size=(4, 4)) + 1j * np.random.default_rng(4).normal(size=(4, 4))
    bad = _NoGetH(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(bad)

def test_qsc_r2_check_hermitian_sparse_getH_branch_and_nonhermitian_s7_2():
    """Exercise the `getH()` branch with a complex Hermitian CSR matrix."""
    H_dense = _random_hermitian(4, seed=13)
    H_csr = sps.csr_matrix(H_dense)
    assert hasattr(H_csr, 'getH')
    assert _check_hermitian_sparse(H_csr) is None
    A = np.random.default_rng(5).normal(size=(4, 4)) + 1j * np.random.default_rng(6).normal(size=(4, 4))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(A))

def test_qsc_r2_pauli_sentence_sprod_complex_scalar_s7_3():
    """SProd dispatch must scale every PauliWord coefficient by the complex scalar."""
    base = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    scalar = 0.37 + 0.73j
    op = qp.s_prod(scalar, base)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): scalar})
    assert ps == expected
    (pw, coeff), = ps.items()
    np.testing.assert_allclose(coeff, scalar, rtol=1e-12, atol=1e-12)
    ps_pub = pauli_sentence(op)
    np.testing.assert_allclose(ps_pub[PauliWord({0: X, 1: Z})], scalar, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_sentence_sprod_multi_term_base_s7_4():
    """SProd over a multi-term PauliSentence base scales all coefficients."""
    base = qp.PauliX(0) + 2.0 * qp.PauliY(1)
    scalar = -1.5 + 0.25j
    op = qp.s_prod(scalar, base)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X})], scalar, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 2.0 * scalar, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_sentence_sum_dispatch_s7_5():
    """Sum dispatch must accumulate PauliSentences of all terms (L649-652)."""
    op = qp.PauliX(0) + qp.PauliY(1) + 0.5 * qp.PauliZ(0)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.5, rtol=1e-12, atol=1e-12)
    op2 = qp.prod(qp.PauliX(0), qp.PauliY(1)) + (0.3 + 0.4j) * qp.PauliZ(1)
    ps2 = _pauli_sentence(op2)
    np.testing.assert_allclose(ps2[PauliWord({0: X, 1: Y})], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ps2[PauliWord({1: Z})], 0.3 + 0.4j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_sentence_sum_matches_matrix_s7_6():
    """Cross-check Sum dispatch against explicit matrix reconstruction."""
    op = qp.PauliX(0) + qp.PauliY(1) + 0.5 * qp.PauliZ(0)
    ps = _pauli_sentence(op)
    mat_ps = qp.matrix(ps.operation())
    mat_op = qp.matrix(op)
    np.testing.assert_allclose(mat_ps, mat_op, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_decompose_rectangular_check_hermitian_raises_s7_7():
    """Rectangular matrix with check_hermitian=True must hit the shape guard (L536)."""
    H = np.arange(8, dtype=complex).reshape(2, 4)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_dense_sparse_hamiltonian_equality_s7_8():
    """pauli_decompose on dense vs sparse Hermitian inputs yields equal Hamiltonians."""
    H = _random_hermitian(4, seed=22)
    ham_d = pauli_decompose(H, pauli=False)
    ham_s = pauli_decompose(sps.csr_matrix(H), pauli=False)
    np.testing.assert_allclose(qp.matrix(ham_d), qp.matrix(ham_s), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(qp.matrix(ham_d), H, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_decompose_wire_order_s7_9():
    """wire_order relabels the resulting Pauli words."""
    H = _random_hermitian(4, seed=32)
    ps = pauli_decompose(H, pauli=True, wire_order=[2, 0])
    for pw in ps:
        assert set(pw.keys()).issubset({2, 0})
    recon = qp.matrix(ps.operation(wire_order=[2, 0]))
    np.testing.assert_allclose(recon, H, rtol=1e-10, atol=1e-10)

def test_qsc_r2_validate_inputs_contracts_s7_10():
    """_validate_and_normalize_decomposition_inputs boundary contracts."""
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r2_validate_sparse_shape_contracts_s7_11():
    """_validate_sparse_matrix_shape boundary contracts."""
    assert _validate_sparse_matrix_shape((4, 4)) is None
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r2_pauli_decompose_nonhermitian_raises_s7_12():
    """Non-Hermitian dense and sparse inputs raise ValueError."""
    A = np.random.default_rng(41).normal(size=(4, 4)) + 1j * np.random.default_rng(42).normal(size=(4, 4))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A, check_hermitian=True)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A), check_hermitian=True)

def test_qsc_r2_pauli_sentence_public_dispatch_s7_13():
    """pauli_sentence handles PauliWord, PauliSentence, Pauli ops, Prod, SProd, Sum."""
    pw = PauliWord({0: X, 1: Z})
    ps_from_pw = pauli_sentence(pw)
    assert ps_from_pw == PauliSentence({pw: 1.0})
    ps_in = PauliSentence({pw: 2.0})
    assert pauli_sentence(ps_in) is ps_in
    for op, expected_word in [(qp.PauliX(0), PauliWord({0: X})), (qp.PauliY(1), PauliWord({1: Y})), (qp.PauliZ(0), PauliWord({0: Z}))]:
        ps = pauli_sentence(op)
        np.testing.assert_allclose(ps[expected_word], 1.0, rtol=1e-12, atol=1e-12)
    prod_op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    ps_prod = pauli_sentence(prod_op)
    np.testing.assert_allclose(ps_prod[PauliWord({0: X, 1: Y})], 1.0, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_r2_is_pauli_sentence_contract_s7_14():
    """is_pauli_sentence returns True for Pauli-representable ops, False otherwise."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliZ(1))) is True
    assert is_pauli_sentence(qp.PauliX(0) + 0.5 * qp.PauliY(1)) is True
    assert is_pauli_sentence(qp.RX(0.3, wires=0)) is False
