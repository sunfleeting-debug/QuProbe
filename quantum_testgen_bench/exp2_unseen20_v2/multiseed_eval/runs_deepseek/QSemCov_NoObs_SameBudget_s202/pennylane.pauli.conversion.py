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

def _random_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H / np.linalg.norm(H)

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_general(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _pauli_matrix(word):
    """Build the dense matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits."""
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I'] * n_qubits
        for w, p in pw.items():
            word[w] = p.name if hasattr(p, 'name') else str(p)
        total += complex(coeff) * _pauli_matrix(''.join(word))
    return total

def test_qsc_noobs_r1_validate_normalize_inputs_valid_s5_1():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_noobs_r1_validate_normalize_inputs_errors_s5_2():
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
    Hs = sps.csr_matrix(H)
    _check_hermitian_sparse(Hs)
    A = _random_general(4, seed=11)
    As = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(As)

def test_qsc_noobs_r1_generalized_dense_hermitian_reconstruction_s5_5():
    H = _random_hermitian(4, seed=3)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    total = np.zeros_like(H)
    for c, term in zip(coeffs, obs):
        word = ['I'] * 2
        for o, w in term:
            word[w] = o
        total += c * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(total, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_dense_nonhermitian_complex_s5_6():
    A = _random_general(4, seed=5)
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
    total = np.zeros_like(A)
    for c, term in zip(coeffs, obs):
        word = ['I'] * 2
        for o, w in term:
            word[w] = o
        total += c * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(total, A, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(coeffs)) > 1e-08)

def test_qsc_noobs_r1_generalized_dense_padding_s5_7():
    A = _random_general(3, seed=13)
    coeffs, obs = _generalized_pauli_decompose(A, padding=True, pauli=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = A
    total = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ['I'] * 2
        for o, w in term:
            word[w] = o
        total += c * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(total, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_dense_wire_order_s5_8():
    H = _random_hermitian(4, seed=17)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    for term in obs:
        for _, w in term:
            assert w in ('a', 'b')

def test_qsc_noobs_r1_generalized_sparse_matches_dense_s5_9():
    H = _random_hermitian(4, seed=21)
    Hs = sps.csr_matrix(H)
    c_dense, o_dense = _generalized_pauli_decompose(H, pauli=True)
    c_sparse, o_sparse = _generalized_pauli_decompose_sparse(Hs, pauli=True)
    ps_dense = PauliSentence()
    for c, term in zip(c_dense, o_dense):
        pw = PauliWord({w: o for o, w in term})
        ps_dense[pw] = ps_dense.get(pw, 0) + c
    ps_sparse = PauliSentence()
    for c, term in zip(c_sparse, o_sparse):
        pw = PauliWord({w: o for o, w in term})
        ps_sparse[pw] = ps_sparse.get(pw, 0) + c
    M_dense = _reconstruct_from_ps(ps_dense, 2)
    M_sparse = _reconstruct_from_ps(ps_sparse, 2)
    np.testing.assert_allclose(M_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_sparse, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_nonhermitian_complex_s5_10():
    A = _random_general(4, seed=23)
    As = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(As, pauli=True)
    total = np.zeros_like(A)
    for c, term in zip(coeffs, obs):
        word = ['I'] * 2
        for o, w in term:
            word[w] = o
        total += c * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(total, A, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(coeffs)) > 1e-08)

def test_qsc_noobs_r1_generalized_sparse_padding_s5_11():
    A = _random_general(3, seed=29)
    As = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(As, padding=True, pauli=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = A
    total = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ['I'] * 2
        for o, w in term:
            word[w] = o
        total += c * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(total, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_dense_hermitian_s5_12():
    H = _random_hermitian(4, seed=37)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    M = _reconstruct_from_ps(res, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)
    for c in res.values():
        assert abs(np.imag(c)) < 1e-08

def test_qsc_noobs_r1_pauli_decompose_sparse_hermitian_s5_13():
    H = _random_hermitian(4, seed=41)
    Hs = sps.csr_matrix(H)
    res = pauli_decompose(Hs, pauli=True)
    assert isinstance(res, PauliSentence)
    M = _reconstruct_from_ps(res, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_returns_hamiltonian_s5_14():
    H = _random_hermitian(4, seed=43)
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    M = qp.matrix(res)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_nonhermitian_raises_s5_15():
    A = _random_general(4, seed=47)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A, check_hermitian=True)

def test_qsc_noobs_r1_pauli_decompose_nonhermitian_allowed_s5_16():
    A = _random_general(4, seed=53)
    res = pauli_decompose(A, pauli=True, check_hermitian=False)
    M = _reconstruct_from_ps(res, 2)
    np.testing.assert_allclose(M, A, rtol=1e-06, atol=1e-07)
    assert any((abs(np.imag(c)) > 1e-08 for c in res.values()))

def test_qsc_noobs_r1_pauli_decompose_wire_order_s5_17():
    H = _random_hermitian(4, seed=59)
    res = pauli_decompose(H, wire_order=['q0', 'q1'], pauli=True)
    for pw in res:
        for w in pw:
            assert w in ('q0', 'q1')

def test_qsc_noobs_r1_pauli_decompose_rectangular_padding_s5_18():
    A = _random_general(3, seed=67)
    res = pauli_decompose(A, pauli=True, check_hermitian=False)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = A
    M = _reconstruct_from_ps(res, 2)
    np.testing.assert_allclose(M, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_sentence_from_pauli_word_s5_19():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_identity_s5_20():
    ps = pauli_sentence(PauliSentence({PauliWord({0: X}): 2.0}))
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: X})] == 2.0

def test_qsc_noobs_r1_pauli_sentence_from_pauli_ops_s5_21():
    for op, expected in [(qp.PauliX(0), X), (qp.PauliY(1), Y), (qp.PauliZ(2), Z)]:
        ps = pauli_sentence(op)
        assert isinstance(ps, PauliSentence)
        pw = PauliWord({op.wires[0]: expected})
        assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_from_identity_s5_22():
    op = qp.Identity(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({})] == 1.0

def test_qsc_noobs_r1_pauli_sentence_from_prod_s5_23():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: X, 1: Y})
    assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_from_sprod_s5_24():
    op = 2.5 * qp.PauliX(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: X})
    assert ps[pw] == 2.5

def test_qsc_noobs_r1_pauli_sentence_from_sum_s5_25():
    op = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: X})] == 1.0
    assert ps[PauliWord({1: Z})] == 2.0

def test_qsc_noobs_r1_pauli_sentence_from_linear_combination_s5_26():
    op = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: X})] == 1.0
    assert ps[PauliWord({1: Z})] == 2.0

def test_qsc_noobs_r1_pauli_sentence_invalid_op_raises_s5_27():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_qsc_noobs_r1_is_pauli_sentence_true_s5_28():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliY(1)) is True
    assert is_pauli_sentence(qp.PauliZ(2)) is True
    assert is_pauli_sentence(qp.Identity(0)) is True
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliY(1))) is True
    assert is_pauli_sentence(2.0 * qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1)) is True

def test_qsc_noobs_r1_is_pauli_sentence_false_s5_29():
    assert is_pauli_sentence(qp.RX(0.5, wires=0)) is False
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_noobs_r1_pauli_sentence_roundtrip_decompose_s5_30():
    H = _random_hermitian(4, seed=71)
    ps = pauli_decompose(H, pauli=True)
    ps2 = pauli_sentence(ps)
    assert ps2 is ps
    M = _reconstruct_from_ps(ps2, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_sentence_complex_phase_s5_31():
    op = 1j * 0.5 * qp.PauliX(0)
    ps = pauli_sentence(op)
    pw = PauliWord({0: X})
    np.testing.assert_allclose(ps[pw], 0.5j, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_pauli_sentence_multi_qubit_prod_s5_32():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    pw = PauliWord({0: X, 1: Y, 2: Z})
    assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_linear_combination_non_pauli_raises_s5_33():
    op = qp.ops.LinearCombination([1.0], [qp.RX(0.5, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_qsc_noobs_r1_pauli_sentence_odd_y_phase_s5_34():
    op = qp.prod(qp.PauliY(0), qp.PauliX(1), qp.PauliY(2))
    ps = pauli_sentence(op)
    pw = PauliWord({0: Y, 1: X, 2: Y})
    assert ps[pw] == 1.0
    M = _reconstruct_from_ps(ps, 3)
    expected = _pauli_matrix('YXY')
    np.testing.assert_allclose(M, expected, rtol=1e-08, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_hermitian_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H / np.linalg.norm(H)

def _pauli_matrix_s6(word):
    """Build the dense matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps_s6(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits."""
    total = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I'] * n_qubits
        for w, p in pw.items():
            word[w] = p.name if hasattr(p, 'name') else str(p)
        total += complex(coeff) * _pauli_matrix_s6(''.join(word))
    return total

def _term_is_identity(term, n_qubits):
    """Return True if a term (list of (op, wire) pairs) is the all-identity term.

    A term is the identity if every listed operator is 'I' (or I) AND every
    qubit is covered by an identity operator (i.e. the term spans all qubits).
    """
    ops = [o for o, _ in term]
    wires = {w for _, w in term}
    all_identity = all((o == 'I' or o == I for o in ops))
    covers_all = wires == set(range(n_qubits))
    return all_identity and covers_all

def test_qsc_noobs_r1_pauli_decompose_hide_identity_s6_1():
    H = _random_hermitian_s6(4, seed=61)
    res = pauli_decompose(H, hide_identity=True, pauli=True)
    for pw in res:
        assert not (set(pw.keys()) == {0, 1} and all((p == I for p in pw.values())))
    M = _reconstruct_from_ps_s6(res, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_hermitian_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _pauli_matrix_s7(word):
    """Build the dense matrix of a PauliWord (dict wire->char)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, mats[word[w]])
    return out

def _ps_to_matrix(ps, num_qubits):
    """Convert a PauliSentence to a dense matrix on num_qubits wires."""
    d = 2 ** num_qubits
    M = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        full = {w: 'I' for w in range(num_qubits)}
        for w, o in pw.items():
            full[w] = o
        M += coeff * _pauli_matrix_s7(full)
    return M

def test_qsc_noobs_r2_pauli_decompose_line536_rectangular_check_hermitian_s7_1():
    """Line 536: check_hermitian=True with a non-square matrix must raise the
    documented shape error (not the generic square error)."""
    H = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_line536_non_power_of_two_s7_2():
    """Non-power-of-two square matrix with check_hermitian=True hits line 536."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_sentence_sprod_branch_s7_3():
    """Lines 634-636: SProd dispatch scales every PauliWord coefficient."""
    base = qp.PauliX(0) @ qp.PauliZ(1)
    op = 2.5 * base
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): 2.5})
    assert ps == expected
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, 2.5 * _pauli_matrix_s7({0: 'X', 1: 'Z'}), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_sprod_complex_scalar_s7_4():
    """SProd with complex scalar preserves imaginary part in coefficients."""
    op = (1.0 + 2j) * qp.PauliY(0)
    ps = _pauli_sentence(op)
    assert len(ps) == 1
    pw = PauliWord({0: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0 + 2j, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_sum_branch_s7_5():
    """Lines 649-652: Sum dispatch accumulates each term into a PauliSentence."""
    op = qp.PauliX(0) + qp.PauliY(1) + 0.5 * qp.PauliZ(0)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0, PauliWord({0: Z}): 0.5})
    assert ps == expected
    M = _ps_to_matrix(ps, 2)
    ref = _pauli_matrix_s7({0: 'X', 1: 'I'}) + _pauli_matrix_s7({0: 'I', 1: 'Y'}) + 0.5 * _pauli_matrix_s7({0: 'Z', 1: 'I'})
    np.testing.assert_allclose(M, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_sum_with_sprod_terms_s7_6():
    """Sum containing SProd terms exercises both Sum and SProd dispatch."""
    op = 2.0 * qp.PauliX(0) + (1.0 - 1j) * qp.PauliZ(1)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({1: Z}): 1.0 - 1j})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_nested_s7_7():
    """Nested Sum (Sum of Sum) exercises recursive dispatch."""
    inner = qp.PauliX(0) + qp.PauliZ(0)
    outer = inner + qp.PauliY(1)
    ps = _pauli_sentence(outer)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 1.0, PauliWord({1: Y}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sum_empty_identity_s7_8():
    """Sum with Identity term: Identity maps to empty PauliWord."""
    op = qp.Identity(0) + qp.PauliX(0)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0, PauliWord({0: X}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_dense_vs_sparse_decomposition_consistency_s7_9():
    """Dense and sparse generalized decompositions must agree on the same
    Hermitian matrix."""
    H = _random_hermitian_s7(4, seed=7)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    ps_d = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_d, obs_d)})
    ps_s = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_s, obs_s)})
    M_d = _ps_to_matrix(ps_d, 2)
    M_s = _ps_to_matrix(ps_s, 2)
    np.testing.assert_allclose(M_d, H, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(M_s, H, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(M_d, M_s, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_decompose_roundtrip_hermitian_s7_10():
    """pauli_decompose(H, pauli=True) reconstructs H exactly."""
    H = _random_hermitian_s7(4, seed=11)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_decompose_hamiltonian_roundtrip_s7_11():
    """pauli_decompose(H) returns a Hamiltonian whose matrix matches H."""
    H = _random_hermitian_s7(4, seed=13)
    ham = pauli_decompose(H)
    M = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_raises_s7_12():
    """Non-Hermitian dense matrix raises ValueError."""
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_sparse_raises_s7_13():
    """Non-Hermitian sparse matrix raises ValueError."""
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_check_hermitian_false_allows_non_hermitian_s7_14():
    """check_hermitian=False allows non-Hermitian matrices and returns complex coeffs."""
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_validate_inputs_errors_s7_15():
    """_validate_and_normalize_decomposition_inputs raises on bad shapes."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

def test_qsc_noobs_r2_validate_sparse_shape_errors_s7_16():
    """_validate_sparse_matrix_shape raises on empty / non-square / non-pow2."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r2_check_hermitian_sparse_ok_and_fail_s7_17():
    """_check_hermitian_sparse passes for Hermitian and raises otherwise."""
    H = _random_hermitian_s7(4, seed=23)
    _check_hermitian_sparse(sps.csr_matrix(H))
    bad = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(bad)

def test_qsc_noobs_r2_pauli_sentence_dispatch_errors_s7_18():
    """_pauli_sentence raises for non-Pauli operators."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.RX(0.3, wires=0))

def test_qsc_noobs_r2_pauli_sentence_linear_combination_non_pauli_raises_s7_19():
    """LinearCombination containing non-Pauli ops raises."""
    op = qp.RX(0.3, wires=0) + qp.PauliX(0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(op)

def test_qsc_noobs_r2_pauli_sentence_public_api_s7_20():
    """Public pauli_sentence handles PauliWord, PauliSentence, and ops."""
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})
    ps_in = PauliSentence({pw: 2.0})
    assert pauli_sentence(ps_in) is ps_in
    ps_op = pauli_sentence(qp.PauliY(0))
    assert ps_op == PauliSentence({PauliWord({0: Y}): 1.0})

def test_qsc_noobs_r2_is_pauli_sentence_s7_21():
    """is_pauli_sentence returns True for Pauli ops and False for non-Pauli."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.RX(0.3, wires=0)) is False

def test_qsc_noobs_r2_pauli_decompose_padding_rectangular_s7_22():
    """Rectangular matrix with padding=True is padded and decomposed."""
    H = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    H_rect = np.zeros((2, 4), dtype=complex)
    H_rect[0, 0] = 1.0
    H_rect[1, 1] = 1.0
    coeffs, obs = _generalized_pauli_decompose(H_rect, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M[:2, :2], H_rect[:2, :2], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(M[2:, :], 0.0, atol=1e-08)
    np.testing.assert_allclose(M[:, 2:], 0.0, atol=1e-08)

def test_qsc_noobs_r2_sparse_decomposition_padding_s7_23():
    """Sparse generalized decomposition with padding handles rectangular input."""
    H_rect = sps.csr_matrix(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H_rect, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M[:2, :2], np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_decompose_identity_matrix_s7_24():
    """Identity matrix decomposes to a single identity term with coeff 1."""
    H = np.eye(4, dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert len(ps) == 1
    id_word = PauliWord({0: I, 1: I})
    assert id_word in ps
    np.testing.assert_allclose(ps[id_word], 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_pauli_decompose_pauli_operators_s7_25():
    """Decomposing a known Pauli operator recovers its exact coefficient."""
    M = _pauli_matrix_s7({0: 'X', 1: 'Z'})
    ps = pauli_decompose(M, pauli=True)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_decompose_complex_phase_hermitian_s7_26():
    """Hermitian matrix with complex off-diagonals decomposes correctly."""
    M = _pauli_matrix_s7({0: 'Y'})
    ps = pauli_decompose(M, pauli=True)
    expected = PauliSentence({PauliWord({0: Y}): 1.0})
    assert ps == expected
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_pauli_decompose_sparse_identity_s7_27():
    """Sparse identity matrix decomposes to identity term."""
    H = sps.eye(4, dtype=complex, format='csr')
    ps = pauli_decompose(H, pauli=True)
    id_word = PauliWord({0: I, 1: I})
    assert id_word in ps
    np.testing.assert_allclose(ps[id_word], 1.0, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_pauli_decompose_sparse_roundtrip_s7_28():
    """Sparse Hermitian matrix round-trips through pauli_decompose."""
    H = _random_hermitian_s7(4, seed=29)
    H_sp = sps.csr_matrix(H)
    ps = pauli_decompose(H_sp, pauli=True)
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_sentence_prod_dispatch_s7_29():
    """Prod dispatch multiplies PauliWords correctly."""
    op = qp.PauliX(0) @ qp.PauliZ(1)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_prod_with_identity_s7_30():
    """Prod containing Identity maps to empty PauliWord."""
    op = qp.Identity(0) @ qp.PauliX(1)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({1: X}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_identity_dispatch_s7_31():
    """Identity dispatch returns empty PauliWord with coeff 1."""
    ps = _pauli_sentence(qp.Identity(0))
    assert ps == PauliSentence({PauliWord({}): 1.0})

def test_qsc_noobs_r2_pauli_sentence_pauli_x_y_z_dispatch_s7_32():
    """X, Y, Z dispatch each return single-term PauliSentence."""
    assert _pauli_sentence(qp.PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert _pauli_sentence(qp.PauliY(0)) == PauliSentence({PauliWord({0: Y}): 1.0})
    assert _pauli_sentence(qp.PauliZ(0)) == PauliSentence({PauliWord({0: Z}): 1.0})

def test_qsc_noobs_r2_pauli_decompose_hamiltonian_linear_combination_s7_33():
    """pauli_decompose returns a LinearCombination/Hamiltonian with correct coeffs."""
    H = _random_hermitian_s7(4, seed=31)
    ham = pauli_decompose(H)
    assert isinstance(ham, (qp.Hamiltonian, qp.ops.LinearCombination))
    M = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_decompose_abstract_shape_error_s7_34():
    """Non-power-of-two matrix with check_hermitian=True raises shape error."""
    H = np.eye(5, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_sparse_non_power_of_two_s7_35():
    """Sparse non-power-of-two matrix raises shape error."""
    H = sps.eye(3, dtype=complex, format='csr')
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_sparse_empty_s7_36():
    """Sparse empty matrix raises empty error."""
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_sentence_sum_with_identity_and_prod_s7_37():
    """Sum combining Identity, Prod, and SProd exercises all dispatch paths."""
    op = qp.Identity(0) + qp.PauliX(0) @ qp.PauliZ(1) + 3.0 * qp.PauliY(1)
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0, PauliWord({0: X, 1: Z}): 1.0, PauliWord({1: Y}): 3.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_decompose_hermitian_with_imaginary_offdiag_s7_38():
    """Hermitian matrix with imaginary off-diagonals (Y-like) decomposes exactly."""
    H = np.array([[1.0, 2j], [-2j, -1.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)
    y_word = PauliWord({0: Y})
    assert y_word in ps
    np.testing.assert_allclose(ps[y_word], -2.0, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_pauli_decompose_3qubit_hermitian_s7_39():
    """3-qubit Hermitian matrix decomposes and reconstructs exactly."""
    H = _random_hermitian_s7(8, seed=37)
    ps = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(ps, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_3qubit_sparse_s7_40():
    """3-qubit sparse Hermitian matrix decomposes and reconstructs exactly."""
    H = _random_hermitian_s7(8, seed=41)
    H_sp = sps.csr_matrix(H)
    ps = pauli_decompose(H_sp, pauli=True)
    M = _ps_to_matrix(ps, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_sprod_zero_scalar_s7_41():
    """SProd with zero scalar produces zero coefficients."""
    op = 0.0 * qp.PauliX(0)
    ps = _pauli_sentence(op)
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 0.0, atol=1e-12)

def test_qsc_noobs_r2_pauli_sentence_sum_cancellation_s7_42():
    """Sum with cancelling terms produces zero coefficient."""
    op = qp.PauliX(0) + -1.0 * qp.PauliX(0)
    ps = _pauli_sentence(op)
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 0.0, atol=1e-12)

def test_qsc_noobs_r2_pauli_decompose_linear_combination_pauli_false_s7_43():
    """pauli_decompose with pauli=False returns Hamiltonian with correct terms."""
    H = _pauli_matrix_s7({0: 'X', 1: 'Y'})
    ham = pauli_decompose(H, pauli=False)
    M = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)

# === Segment 8 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_hermitian_s8(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _pauli_matrix_s8(word):
    """Build the dense matrix of a PauliWord (dict wire->char)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, mats[word[w]])
    return out

def _ps_to_matrix_s8(ps, num_qubits, wire_labels=None):
    """Convert a PauliSentence to a dense matrix on num_qubits wires.

    ``wire_labels`` optionally maps the labels used in the PauliSentence to
    integer positions 0..num_qubits-1 (in order).
    """
    if wire_labels is None:
        wire_labels = list(range(num_qubits))
    label_to_pos = {lab: i for i, lab in enumerate(wire_labels)}
    d = 2 ** num_qubits
    M = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        full = {i: 'I' for i in range(num_qubits)}
        for w, o in pw.items():
            full[label_to_pos[w]] = o
        M += coeff * _pauli_matrix_s8(full)
    return M

def test_qsc_noobs_r2_pauli_decompose_line536_rectangular_sparse_s8_1():
    """Line 536 also reachable via sparse path when check_hermitian=True."""
    H = sps.csr_matrix(np.zeros((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square|shape'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_wire_order_s8_2():
    """wire_order relabels the wires in the returned PauliSentence."""
    H = _random_hermitian_s8(4, seed=19)
    ps = pauli_decompose(H, pauli=True, wire_order=['a', 'b'])
    for pw in ps:
        for w in pw:
            assert w in ('a', 'b')
    M = _ps_to_matrix_s8(ps, 2, wire_labels=['a', 'b'])
    np.testing.assert_allclose(M, H, rtol=1e-07, atol=1e-08)
