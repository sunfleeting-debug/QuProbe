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

def _random_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (A + A.conj().T) / 2

def _random_general(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _pauli_matrix(word):
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps(ps):
    d = 2 ** len(ps.wires) if ps.wires else 1
    out = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        wires = sorted(pw.keys())
        if not wires:
            out += coeff * np.eye(d, dtype=complex)
            continue
        word = ''.join((pw[w] for w in wires))
        out += coeff * _pauli_matrix(word)
    return out

def _ps_from_coeffs_obs(coeffs, obs):
    return PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})

def test_qsc_noobs_r1_validate_inputs_square_power_of_two_s5_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_noobs_r1_validate_inputs_errors_s5_2():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r1_validate_sparse_shape_errors_s5_3():
    _validate_sparse_matrix_shape((4, 4))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_noobs_r1_check_hermitian_sparse_s5_4():
    H = _random_hermitian(4, seed=7)
    _check_hermitian_sparse(sps.csr_matrix(H))
    A = _random_general(4, seed=11)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(A))

def test_qsc_noobs_r1_generalized_dense_wire_order_s5_5():
    H = _random_hermitian(4, seed=19)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    for term in obs:
        for _, w in term:
            assert w in ('a', 'b')

def test_qsc_noobs_r1_generalized_sparse_zero_matrix_s5_6():
    Z0 = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(Z0, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_noobs_r1_pauli_decompose_dense_hermitian_s5_7():
    H = _random_hermitian(4, seed=37)
    ham = pauli_decompose(H)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_nonhermitian_raises_s5_8():
    A = _random_general(4, seed=47)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_wire_order_s5_9():
    H = _random_hermitian(4, seed=61)
    ps = pauli_decompose(H, wire_order=['q0', 'q1'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('q0', 'q1')

def test_qsc_noobs_r1_pauli_sentence_from_pauli_word_s5_10():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_from_pauli_sentence_s5_11():
    ps_in = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({1: Z}): -1.5j})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_noobs_r1_pauli_sentence_from_ops_s5_12():
    op = qp.PauliX(0) @ qp.PauliY(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: X, 1: Y})] == 1.0

def test_qsc_noobs_r1_pauli_sentence_from_sprod_s5_13():
    op = 2.5j * (qp.PauliX(0) @ qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X, 1: Z})] == 2.5j

def test_qsc_noobs_r1_pauli_sentence_from_sum_s5_14():
    op = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X})] == 1.0
    assert ps[PauliWord({1: Z})] == 2.0

def test_qsc_noobs_r1_pauli_sentence_from_linear_combination_s5_15():
    op = qp.ops.LinearCombination([1.0, 2j], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X})] == 1.0
    assert ps[PauliWord({1: Z})] == 2j

def test_qsc_noobs_r1_pauli_sentence_from_identity_s5_16():
    ps = pauli_sentence(qp.Identity(0))
    assert ps[PauliWord({})] == 1.0

def test_qsc_noobs_r1_pauli_sentence_invalid_op_raises_s5_17():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.RX(0.37, wires=0))

def test_qsc_noobs_r1_is_pauli_sentence_true_false_s5_18():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1)) is True
    assert is_pauli_sentence(2.0 * qp.PauliY(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.RX(0.37, wires=0)) is False
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_noobs_r1_roundtrip_pauli_decompose_to_sentence_s5_19():
    H = _random_hermitian(4, seed=71)
    ps = pauli_decompose(H, pauli=True)
    ops = []
    for pw in ps:
        factors = []
        for w, o in pw.items():
            if o == 'X':
                factors.append(qp.PauliX(w))
            elif o == 'Y':
                factors.append(qp.PauliY(w))
            elif o == 'Z':
                factors.append(qp.PauliZ(w))
            else:
                factors.append(qp.Identity(w))
        ops.append(qp.prod(*factors) if factors else qp.Identity(0))
    ham = qp.Hamiltonian(list(ps.values()), ops)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_adjoint_equivariance_s5_20():
    H = _random_hermitian(4, seed=73)
    ps = pauli_decompose(H, pauli=True)
    for coeff in ps.values():
        assert abs(np.imag(coeff)) < 1e-08

def test_qsc_noobs_r1_pauli_decompose_conjugate_symmetry_s5_21():
    rng = np.random.default_rng(79)
    A = rng.normal(size=(4, 4))
    H = (A + A.T) / 2
    ps = pauli_decompose(H, pauli=True)
    for coeff in ps.values():
        assert abs(np.imag(coeff)) < 1e-08

def test_qsc_noobs_r1_pauli_decompose_identity_only_s5_22():
    H = 3.0 * np.eye(4, dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert len(ps) == 1
    pw = next(iter(ps))
    assert all((v == 'I' for v in pw.values()))
    np.testing.assert_allclose(ps[pw], 3.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_single_qubit_complex_s5_23():
    H = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.5]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(ps), H, rtol=1e-06, atol=1e-07)
    assert abs(ps[PauliWord({0: X})] - 0.3) < 1e-06
    assert abs(ps[PauliWord({0: Y})] - -0.4) < 1e-06
    assert abs(ps[PauliWord({0: Z})] - 0.5) < 1e-06

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_type_s5_24():
    H = _random_hermitian(4, seed=101)
    ham = pauli_decompose(H)
    assert isinstance(ham, qp.Hamiltonian)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_non_square_raises_s5_25():
    A = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_non_power_of_two_raises_s5_26():
    A = np.eye(3, dtype=complex)
    with pytest.raises(ValueError):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_sparse_nonhermitian_raises_s5_27():
    A = _random_general(4, seed=103)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A))

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_s5_28():
    H = _random_hermitian(4, seed=113)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b')

def test_qsc_noobs_r1_pauli_decompose_sparse_empty_raises_s5_29():
    Z0 = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(Z0)

def test_qsc_noobs_r1_pauli_decompose_sparse_non_square_raises_s5_30():
    A = sps.csr_matrix(np.zeros((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_sparse_non_power_of_two_raises_s5_31():
    A = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_sparse_zero_matrix_s5_32():
    Z0 = sps.csr_matrix((4, 4), dtype=complex)
    ps = pauli_decompose(Z0, pauli=True)
    assert len(ps) == 0

def test_qsc_noobs_r1_pauli_decompose_sparse_identity_only_s5_33():
    H = 2.5 * np.eye(4, dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    assert len(ps) == 1
    pw = next(iter(ps))
    assert all((v == 'I' for v in pw.values()))
    np.testing.assert_allclose(ps[pw], 2.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_single_qubit_complex_s5_34():
    H = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.5]], dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(ps), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_hamiltonian_type_s5_35():
    H = _random_hermitian(4, seed=131)
    ham = pauli_decompose(sps.csr_matrix(H))
    assert isinstance(ham, qp.Hamiltonian)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_adjoint_equivariance_s5_36():
    H = _random_hermitian(4, seed=149)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    for coeff in ps.values():
        assert abs(np.imag(coeff)) < 1e-08

def test_qsc_noobs_r1_pauli_decompose_sparse_conjugate_symmetry_s5_37():
    rng = np.random.default_rng(151)
    A = rng.normal(size=(4, 4))
    H = (A + A.T) / 2
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    for coeff in ps.values():
        assert abs(np.imag(coeff)) < 1e-08

def test_qsc_noobs_r1_pauli_decompose_sparse_roundtrip_s5_38():
    H = _random_hermitian(4, seed=157)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    ops = []
    for pw in ps:
        factors = []
        for w, o in pw.items():
            if o == 'X':
                factors.append(qp.PauliX(w))
            elif o == 'Y':
                factors.append(qp.PauliY(w))
            elif o == 'Z':
                factors.append(qp.PauliZ(w))
            else:
                factors.append(qp.Identity(w))
        ops.append(qp.prod(*factors) if factors else qp.Identity(0))
    ham = qp.Hamiltonian(list(ps.values()), ops)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_s5_39():
    H = _random_hermitian(8, seed=173)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_s5_40():
    H = _random_hermitian(8, seed=179)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_s5_41():
    H = _random_hermitian(8, seed=199)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_s5_42():
    H = _random_hermitian(8, seed=211)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_s5_43():
    H = _random_hermitian(8, seed=239)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_s5_44():
    H = _random_hermitian(8, seed=241)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_2_s5_45():
    H = _random_hermitian(8, seed=271)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_2_s5_46():
    H = _random_hermitian(8, seed=277)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_3_s5_47():
    H = _random_hermitian(8, seed=311)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_3_s5_48():
    H = _random_hermitian(8, seed=313)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_4_s5_49():
    H = _random_hermitian(8, seed=349)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_4_s5_50():
    H = _random_hermitian(8, seed=353)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_5_s5_51():
    H = _random_hermitian(8, seed=383)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_5_s5_52():
    H = _random_hermitian(8, seed=389)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_6_s5_53():
    H = _random_hermitian(8, seed=421)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_6_s5_54():
    H = _random_hermitian(8, seed=431)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_7_s5_55():
    H = _random_hermitian(8, seed=457)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_7_s5_56():
    H = _random_hermitian(8, seed=461)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_sparse_wire_order_three_qubit_complex_8_s5_57():
    H = _random_hermitian(8, seed=491)
    ps = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_dense_wire_order_three_qubit_complex_8_s5_58():
    H = _random_hermitian(8, seed=499)
    ps = pauli_decompose(H, wire_order=['a', 'b', 'c'], pauli=True)
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b', 'c')

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_hermitian_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _pauli_matrix_s6(word):
    """Build the dense matrix of a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def test_qsc_noobs_r2_validate_non_power_of_two_raises_s6_1():
    """Line 58: non-power-of-two square dimension must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8))
    assert n == 3
    assert list(wires) == [0, 1, 2]

def test_qsc_noobs_r2_validate_sparse_non_power_of_two_raises_s6_2():
    """_validate_sparse_matrix_shape non-power-of-two branch."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((5, 5))
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_noobs_r2_sprod_pauli_sentence_scaling_s6_3():
    """Lines 634-636: SProd dispatch scales every PauliWord coefficient."""
    base = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    sprod = qp.s_prod(2.5 + 1.5j, base)
    ps = _pauli_sentence(sprod)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): 2.5 + 1.5j})
    assert ps == expected
    (pw, coeff), = ps.items()
    assert pw == PauliWord({0: X, 1: Z})
    np.testing.assert_allclose(coeff, 2.5 + 1.5j, rtol=1e-12, atol=1e-12)
    sum_op = qp.PauliX(0) + 0.5 * qp.PauliY(1)
    sprod2 = qp.s_prod(-3.0, sum_op)
    ps2 = _pauli_sentence(sprod2)
    assert ps2 == PauliSentence({PauliWord({0: X}): -3.0, PauliWord({1: Y}): -1.5})

def test_qsc_noobs_r2_sum_pauli_sentence_accumulates_s6_4():
    """Lines 649-652: Sum dispatch accumulates all terms into a PauliSentence."""
    op = qp.PauliX(0) + qp.PauliY(1) + 0.25 * qp.PauliZ(0)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0, PauliWord({0: Z}): 0.25})
    assert ps == expected
    op_dup = qp.PauliX(0) + 2.0 * qp.PauliX(0)
    ps_dup = _pauli_sentence(op_dup)
    assert ps_dup == PauliSentence({PauliWord({0: X}): 3.0})

def test_qsc_noobs_r2_sum_nested_products_s6_5():
    """Sum containing Prod terms exercises nested dispatch."""
    op = qp.prod(qp.PauliX(0), qp.PauliY(1)) + qp.PauliZ(0)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Y}): 1.0, PauliWord({0: Z}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_public_sum_and_sprod_s6_6():
    """Public pauli_sentence() should route Sum/SProd through the same logic."""
    op = qp.PauliX(0) + 0.5 * qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 0.5})
    assert is_pauli_sentence(op) is True
    sprod = qp.s_prod(1j, qp.PauliY(0))
    ps2 = pauli_sentence(sprod)
    assert ps2 == PauliSentence({PauliWord({0: Y}): 1j})

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_raises_s6_7():
    """Non-Hermitian dense and sparse inputs must raise ValueError."""
    rng = np.random.default_rng(21)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A))

def test_qsc_noobs_r2_check_hermitian_sparse_boundary_s6_8():
    """_check_hermitian_sparse accepts Hermitian and rejects non-Hermitian."""
    H = _random_hermitian_s6(4, seed=17)
    assert _check_hermitian_sparse(sps.csr_matrix(H)) is None
    A = H.copy()
    A[0, 1] += 1.0
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(A))

def test_qsc_noobs_r2_empty_sparse_raises_s6_9():
    """Empty sparse matrix must raise ValueError."""
    empty = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(empty)

def test_qsc_noobs_r2_rectangular_sparse_raises_s6_10():
    """Rectangular sparse matrix must raise ValueError."""
    A = sps.csr_matrix(np.ones((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(A)

def test_qsc_noobs_r2_pauli_sentence_dispatch_errors_s6_11():
    """_pauli_sentence raises for non-Pauli operators."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.RX(0.3, wires=0))
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.Hadamard(0))

def test_qsc_noobs_r2_pauli_sentence_identity_and_words_s6_12():
    """Identity and PauliWord dispatch produce correct PauliSentences."""
    ps_id = _pauli_sentence(qp.Identity(0))
    assert ps_id == PauliSentence({PauliWord({}): 1.0})
    pw = PauliWord({0: X, 1: Y})
    ps_pw = pauli_sentence(pw)
    assert ps_pw == PauliSentence({pw: 1.0})
    ps_in = PauliSentence({PauliWord({0: Z}): 2.0})
    assert pauli_sentence(ps_in) is ps_in

def test_qsc_noobs_r2_linear_combination_dispatch_s6_13():
    """LinearCombination of Pauli words converts via _build_pauli_rep."""
    lc = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = _pauli_sentence(lc)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
    lc_bad = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(lc_bad)

def test_qsc_noobs_r2_prod_dispatch_multi_factor_s6_14():
    """Prod dispatch multiplies PauliWords correctly."""
    prod = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = _pauli_sentence(prod)
    assert ps == PauliSentence({PauliWord({0: X, 1: Y, 2: Z}): 1.0})

def test_qsc_noobs_r2_pauli_decompose_hamiltonian_return_type_s6_15():
    """pauli=False returns a Hamiltonian whose matrix matches input."""
    H = _random_hermitian_s6(4, seed=23)
    ham = pauli_decompose(H, pauli=False)
    assert isinstance(ham, qp.Hamiltonian)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_sparse_decompose_hamiltonian_return_type_s6_16():
    """Sparse pauli=False returns Hamiltonian matching input."""
    H = _random_hermitian_s6(4, seed=29)
    ham = pauli_decompose(sps.csr_matrix(H), pauli=False)
    assert isinstance(ham, qp.Hamiltonian)
    M = qp.matrix(ham)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_wire_order_length_mismatch_raises_s6_17():
    """wire_order length must match number of qubits."""
    H = _random_hermitian_s6(4, seed=31)
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(H, wire_order=[0, 1, 2])

def test_qsc_noobs_r2_zero_matrix_sparse_decomposition_s6_18():
    """Zero sparse matrix yields empty PauliSentence."""
    Z0 = sps.csr_matrix((4, 4), dtype=complex)
    ps = pauli_decompose(Z0, pauli=True)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 0

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_hermitian_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _pauli_matrix_s7(word):
    """Build the dense matrix of a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _ps_from_terms(coeffs, obs):
    """Build a PauliSentence from (coeffs, obs) where obs is a list of term lists.

    Each term is a list of (op, wire) pairs.  The wire ordering is normalized so
    that the resulting PauliWord is keyed by wire index.
    """
    ps = PauliSentence({})
    for c, term in zip(coeffs, obs):
        pw = PauliWord({w: o for o, w in term})
        ps[pw] = ps.get(pw, 0) + c
    return ps

def _reconstruct(ps, n_wires):
    """Reconstruct the dense matrix of a PauliSentence on ``n_wires`` wires."""
    d = 2 ** n_wires
    M = np.zeros((d, d), dtype=complex)
    for pw, c in ps.items():
        word = ''.join((pw.get(w, I) for w in range(n_wires)))
        M += c * _pauli_matrix_s7(word)
    return M

def test_qsc_noobs_r2_dense_vs_sparse_decomposition_consistency_s7_1():
    """[O4] Dense and sparse generalized decompositions must agree exactly."""
    H = _random_hermitian_s7(4, seed=7)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    ps_d = _ps_from_terms(coeffs_d, obs_d)
    ps_s = _ps_from_terms(coeffs_s, obs_s)
    np.testing.assert_allclose(_reconstruct(ps_d, 2), H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_reconstruct(ps_s, 2), H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_reconstruct(ps_d, 2), _reconstruct(ps_s, 2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_roundtrip_complex_hermitian_s7_2():
    """[O1][O3] pauli_decompose -> PauliSentence -> matrix round-trip."""
    H = _random_hermitian_s7(4, seed=11)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(_reconstruct(ps, 2), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_sparse_hermitian_s7_3():
    """Sparse Hermitian input decomposes correctly and matches dense."""
    H = _random_hermitian_s7(4, seed=13)
    H_sp = sps.csr_matrix(H)
    ps_sp = pauli_decompose(H_sp, pauli=True)
    ps_d = pauli_decompose(H, pauli=True)
    assert set(ps_sp.keys()) == set(ps_d.keys())
    for pw in ps_d.keys():
        np.testing.assert_allclose(ps_sp[pw], ps_d[pw], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_padding_rectangular_s7_4():
    """padding=True pads rectangular matrices to next power of two."""
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True, padding=True)
    ps = _ps_from_terms(coeffs, obs)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = A
    np.testing.assert_allclose(_reconstruct(ps, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_sparse_padding_rectangular_s7_5():
    """Sparse padding path pads rectangular sparse matrices."""
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(A), pauli=True, padding=True)
    ps = _ps_from_terms(coeffs, obs)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = A
    np.testing.assert_allclose(_reconstruct(ps, 2), expected, rtol=1e-06, atol=1e-07)
