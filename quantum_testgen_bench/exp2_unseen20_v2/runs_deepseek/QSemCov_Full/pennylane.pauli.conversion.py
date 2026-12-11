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

def test_qsc_r1_check_hermitian_sparse_getH_path_s5_1():
    """Exercise the H.getH() branch (L414) with a non-degenerate complex Hermitian sparse matrix."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    assert hasattr(H_sparse, 'getH')
    _check_hermitian_sparse(H_sparse)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_path_s5_2():
    """Exercise the H.transpose().conjugate() fallback branch (L414) with a non-degenerate complex Hermitian matrix."""
    rng = np.random.default_rng(7)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T

    class NoGetH:

        def __init__(self, mat):
            self._m = mat

        def transpose(self):
            return NoGetH(self._m.T)

        def conjugate(self):
            return NoGetH(self._m.conj())

        def __sub__(self, other):
            return NoGetH(self._m - other._m)

        def eliminate_zeros(self):
            return None

        @property
        def nnz(self):
            return int(np.count_nonzero(self._m))

        @property
        def data(self):
            return self._m.flatten()
    obj = NoGetH(H)
    assert not hasattr(obj, 'getH')
    _check_hermitian_sparse(obj)

def test_qsc_r1_check_hermitian_sparse_nonhermitian_raises_s5_3():
    """Non-Hermitian complex sparse matrix must raise with quantitative max diff."""
    rng = np.random.default_rng(11)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A
    H_sparse = sps.csr_matrix(H)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_sparse)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_nonhermitian_raises_s5_4():
    """Fallback branch with non-Hermitian input must raise."""
    rng = np.random.default_rng(13)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

    class NoGetH:

        def __init__(self, mat):
            self._m = mat

        def transpose(self):
            return NoGetH(self._m.T)

        def conjugate(self):
            return NoGetH(self._m.conj())

        def __sub__(self, other):
            return NoGetH(self._m - other._m)

        def eliminate_zeros(self):
            return None

        @property
        def nnz(self):
            return int(np.count_nonzero(self._m))

        @property
        def data(self):
            return self._m.flatten()
    obj = NoGetH(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(obj)

def test_qsc_r1_check_hermitian_sparse_complex_offdiag_getH_s5_5():
    """Complex Hermitian with nonzero imaginary off-diagonals via getH branch."""
    H = np.array([[1.0, 1j, 0.0, 0.0], [-1j, 2.0, 0.5j, 0.0], [0.0, -0.5j, 3.0, 1.0 - 1j], [0.0, 0.0, 1.0 + 1j, 4.0]], dtype=complex)
    H_sparse = sps.csr_matrix(H)
    _check_hermitian_sparse(H_sparse)

def test_qsc_r1_check_hermitian_sparse_complex_offdiag_fallback_s5_6():
    """Complex Hermitian with nonzero imaginary off-diagonals via transpose().conjugate() branch."""
    H = np.array([[1.0, 1j, 0.0, 0.0], [-1j, 2.0, 0.5j, 0.0], [0.0, -0.5j, 3.0, 1.0 - 1j], [0.0, 0.0, 1.0 + 1j, 4.0]], dtype=complex)

    class NoGetH:

        def __init__(self, mat):
            self._m = mat

        def transpose(self):
            return NoGetH(self._m.T)

        def conjugate(self):
            return NoGetH(self._m.conj())

        def __sub__(self, other):
            return NoGetH(self._m - other._m)

        def eliminate_zeros(self):
            return None

        @property
        def nnz(self):
            return int(np.count_nonzero(self._m))

        @property
        def data(self):
            return self._m.flatten()
    _check_hermitian_sparse(NoGetH(H))

def test_qsc_r1_validate_normalize_basic_s5_7():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wires) == [0, 1]

def test_qsc_r1_validate_normalize_wire_order_s5_8():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wires) == ['a', 'b', 'c']

def test_qsc_r1_validate_normalize_non_square_raises_s5_9():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_normalize_non_power_of_two_raises_s5_10():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_normalize_wire_mismatch_raises_s5_11():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_normalize_sparse_empty_raises_s5_12():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_shape_ok_s5_13():
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_r1_validate_sparse_shape_empty_raises_s5_14():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s5_15():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_power_raises_s5_16():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r1_generalized_dense_pauli_x_s5_17():
    """Decompose PauliX exactly: coeffs should be [1.0] with observable X."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(X_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs[0] == [('X', 0)]

def test_qsc_r1_generalized_dense_pauli_y_s5_18():
    """Decompose PauliY exactly: coeffs should be [1.0] with observable Y."""
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(Y_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs[0] == [('Y', 0)]

def test_qsc_r1_generalized_dense_pauli_z_s5_19():
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(Z_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs[0] == [('Z', 0)]

def test_qsc_r1_generalized_dense_complex_combination_s5_20():
    """Decompose a complex linear combination of Paulis and verify exact coefficients."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = 0.5 * X_mat + 0.25 * Y_mat + 0.75 * Z_mat + 1.5 * I_mat
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    d = {}
    for c, o in zip(coeffs, obs):
        key = tuple(o)
        d[key] = c
    np.testing.assert_allclose(d[('I', 0),], 1.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d[('X', 0),], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d[('Y', 0),], 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d[('Z', 0),], 0.75, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_dense_wire_order_s5_21():
    """wire_order should be reflected in the observable labels."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(X_mat, wire_order=['q0'], pauli=True)
    assert obs[0] == [('X', 'q0')]

def test_qsc_r1_generalized_dense_padding_s5_22():
    """Padding a 3x3 matrix to 4x4 should work."""
    M = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, padding=True, pauli=True)
    total = np.zeros((4, 4), dtype=complex)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for c, o in zip(coeffs, obs):
        mat = np.array([[1.0]], dtype=complex)
        for ch, w in o:
            mat = np.kron(mat, pauli_mats[ch])
        total += c * mat
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = M
    np.testing.assert_allclose(total, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_sparse_pauli_x_s5_23():
    X_mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(X_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs[0] == [('X', 0)]

def test_qsc_r1_generalized_sparse_pauli_y_s5_24():
    Y_mat = sps.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(Y_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs[0] == [('Y', 0)]

def test_qsc_r1_generalized_sparse_pauli_z_s5_25():
    Z_mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(Z_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs[0] == [('Z', 0)]

def test_qsc_r1_generalized_sparse_complex_combination_s5_26():
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = 0.5 * X_mat + 0.25 * Y_mat + 0.75 * Z_mat + 1.5 * I_mat
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    d = {}
    for c, o in zip(coeffs, obs):
        d[tuple(o)] = c
    np.testing.assert_allclose(d[('I', 0),], 1.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d[('X', 0),], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d[('Y', 0),], 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(d[('Z', 0),], 0.75, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_sparse_padding_s5_27():
    M = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=complex)
    M_sparse = sps.csr_matrix(M)
    coeffs, obs = _generalized_pauli_decompose_sparse(M_sparse, padding=True, pauli=True)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    total = np.zeros((4, 4), dtype=complex)
    for c, o in zip(coeffs, obs):
        mat = np.array([[1.0]], dtype=complex)
        for ch, w in o:
            mat = np.kron(mat, pauli_mats[ch])
        total += c * mat
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = M
    np.testing.assert_allclose(total, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_dense_hermitian_s5_28():
    """Decompose a Hermitian complex matrix and verify exact Pauli coefficients."""
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = 0.5 * X_mat + 0.25 * Y_mat + 0.75 * Z_mat + 1.5 * I_mat
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    np.testing.assert_allclose(res[PauliWord({0: I})], 1.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: Y})], 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: Z})], 0.75, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_hermitian_s5_29():
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    I_mat = np.eye(2, dtype=complex)
    H = 0.5 * X_mat + 0.25 * Y_mat + 0.75 * Z_mat + 1.5 * I_mat
    H_sparse = sps.csr_matrix(H)
    res = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(res, PauliSentence)
    np.testing.assert_allclose(res[PauliWord({0: I})], 1.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: Y})], 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: Z})], 0.75, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_nonhermitian_raises_s5_30():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_r1_pauli_decompose_nonhermitian_sparse_raises_s5_31():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    A_sparse = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A_sparse)

def test_qsc_r1_pauli_decompose_returns_hamiltonian_s5_32():
    """Default pauli=False returns a Hamiltonian."""
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    res = pauli_decompose(Z_mat)
    assert isinstance(res, qp.Hamiltonian)
    np.testing.assert_allclose(res.matrix(), Z_mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_wire_order_s5_33():
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    res = pauli_decompose(X_mat, wire_order=['a'], pauli=True)
    assert PauliWord({'a': X}) in res
    np.testing.assert_allclose(res[PauliWord({'a': X})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_pauliword_s5_34():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_paulisentence_s5_35():
    pw = PauliWord({0: X})
    ps_in = PauliSentence({pw: 0.5})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r1_pauli_sentence_pauli_x_s5_36():
    op = qp.PauliX(0)
    ps = pauli_sentence(op)
    assert PauliWord({0: X}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_pauli_y_s5_37():
    op = qp.PauliY(0)
    ps = pauli_sentence(op)
    assert PauliWord({0: Y}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_pauli_z_s5_38():
    op = qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert PauliWord({0: Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_identity_s5_39():
    op = qp.Identity(0)
    ps = pauli_sentence(op)
    assert PauliWord({}) in ps
    np.testing.assert_allclose(ps[PauliWord({})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_prod_s5_40():
    op = qp.PauliX(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert PauliWord({0: X, 1: Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_sprod_s5_41():
    op = 0.5 * qp.PauliX(0)
    ps = pauli_sentence(op)
    assert PauliWord({0: X}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_linear_combination_s5_42():
    op = qp.Hamiltonian([0.5, 0.25], [qp.PauliX(0), qp.PauliZ(0)])
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_sum_s5_43():
    op = qp.PauliX(0) + qp.PauliZ(0)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_invalid_raises_s5_44():
    op = qp.RX(0.5, 0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_true_s5_45():
    assert is_pauli_sentence(qp.PauliX(0)) is True

def test_qsc_r1_is_pauli_sentence_false_s5_46():
    assert is_pauli_sentence(qp.RX(0.5, 0)) is False

def test_qsc_r1_is_pauli_sentence_hamiltonian_s5_47():
    op = qp.Hamiltonian([0.5], [qp.PauliX(0)])
    assert is_pauli_sentence(op) is True

def test_qsc_r1_dense_sparse_cross_path_consistency_s5_48():
    """Dense and sparse decompositions of the same complex Hermitian matrix must agree."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    res_dense = pauli_decompose(H, pauli=True)
    res_sparse = pauli_decompose(H_sparse, pauli=True)
    all_words = set(res_dense.keys()) | set(res_sparse.keys())
    for pw in all_words:
        c_d = res_dense.get(pw, 0.0)
        c_s = res_sparse.get(pw, 0.0)
        np.testing.assert_allclose(c_d, c_s, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_phase_observable_s5_49():
    """Decompose a projector onto a complex-phase state and verify exact coefficients."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(rho, pauli=True)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    ex = np.real(np.trace(rho @ X_mat))
    ey = np.real(np.trace(rho @ Y_mat))
    ez = np.real(np.trace(rho @ Z_mat))
    np.testing.assert_allclose(res[PauliWord({0: I})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: X})], 0.5 * ex, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: Y})], 0.5 * ey, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[PauliWord({0: Z})], 0.5 * ez, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_entangled_complex_phase_s5_50():
    """Entangled 2-qubit state with complex phase."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(rho, pauli=True)
    mat = res.to_mat()
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_dispatch_prod_chain_s5_51():
    """Prod of three Paulis."""
    op = qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2)
    ps = pauli_sentence(op)
    assert PauliWord({0: X, 1: Y, 2: Z}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y, 2: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_dispatch_sprod_complex_s5_52():
    """SProd with complex scalar."""
    op = (0.5 + 0.25j) * qp.PauliX(0)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 0.5 + 0.25j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_dispatch_sum_multi_s5_53():
    """Sum of multiple Paulis."""
    op = qp.PauliX(0) + qp.PauliY(0) + qp.PauliZ(0)
    ps = pauli_sentence(op)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_dispatch_linear_combination_invalid_s5_54():
    """LinearCombination with non-Pauli ops should raise."""
    op = qp.Hamiltonian([0.5], [qp.RX(0.5, 0)])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(op)

def test_qsc_r1_pauli_decompose_odd_y_string_s5_55():
    """Decompose a Pauli string with an odd number of Y factors."""
    op = qp.PauliY(0) @ qp.PauliX(1) @ qp.PauliY(2)
    mat = op.matrix()
    res = pauli_decompose(mat, pauli=True)
    assert PauliWord({0: Y, 1: X, 2: Y}) in res
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: X, 2: Y})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_even_y_string_s5_56():
    op = qp.PauliY(0) @ qp.PauliY(1)
    mat = op.matrix()
    res = pauli_decompose(mat, pauli=True)
    assert PauliWord({0: Y, 1: Y}) in res
    np.testing.assert_allclose(res[PauliWord({0: Y, 1: Y})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_sparse_empty_raises_s5_57():
    empty = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        _generalized_pauli_decompose_sparse(empty)

def test_qsc_r1_pauli_decompose_sparse_empty_raises_s5_58():
    empty = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        pauli_decompose(empty)

def test_qsc_r1_pauli_decompose_sparse_non_power_raises_s5_59():
    M = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(M)

def test_qsc_r1_pauli_decompose_check_hermitian_false_s5_60():
    """With check_hermitian=False, non-Hermitian input should still decompose."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    res = pauli_decompose(A, check_hermitian=False, pauli=True)
    mat = res.to_mat()
    np.testing.assert_allclose(mat, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_dense_pauli_false_returns_ops_s5_61():
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(X_mat, pauli=False)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert isinstance(obs[0], qp.PauliX)

def test_qsc_r1_generalized_sparse_pauli_false_returns_ops_s5_62():
    X_mat = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(X_mat, pauli=False)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert isinstance(obs[0], qp.PauliX)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_qsc_r1_generalized_dense_hide_identity_s6_1():
    """Identity matrix decomposes to a single identity term with coeff 1."""
    I_mat = np.eye(2, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(I_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
    assert obs[0][0][0] == 'I'

def test_qsc_r1_generalized_sparse_hide_identity_s6_2():
    I_mat = sps.csr_matrix(np.eye(2, dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(I_mat, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
    assert obs[0][0][0] == 'I'

def test_qsc_r1_pauli_decompose_hide_identity_s6_3():
    I_mat = np.eye(2, dtype=complex)
    res = pauli_decompose(I_mat, pauli=True)
    assert len(res) == 1
    assert PauliWord({0: I}) in res
    np.testing.assert_allclose(res[PauliWord({0: I})], 1.0 + 0j, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_qsc_r2_pauli_decompose_shape_mismatch_line536_s7_1():
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_shape_mismatch_5x5_s7_2():
    H = np.eye(5, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_shape_mismatch_no_check_s7_3():
    H = np.eye(3, dtype=complex)
    res = pauli_decompose(H, check_hermitian=False)
    assert isinstance(res, qp.Hamiltonian)

def test_qsc_r2_pauli_sentence_sum_dispatch_lines649_652_s7_4():
    op = qp.PauliX(0) + qp.PauliZ(1)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})
    assert ps == expected

def test_qsc_r2_pauli_sentence_sum_three_terms_s7_5():
    op = qp.PauliX(0) + qp.PauliY(0) + qp.PauliZ(0)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({0: Y})], 1.0)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)

def test_qsc_r2_pauli_sentence_sum_with_scalar_s7_6():
    op = 2.0 * qp.PauliX(0) + 3.0 * qp.PauliZ(1)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
    assert np.isclose(ps[PauliWord({1: Z})], 3.0)

def test_qsc_r2_pauli_sentence_sum_nested_s7_7():
    op = qp.PauliX(0) + qp.PauliY(1) + qp.PauliZ(2)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({1: Y})], 1.0)
    assert np.isclose(ps[PauliWord({2: Z})], 1.0)

def test_qsc_r2_pauli_sentence_sum_identity_s7_8():
    op = qp.PauliX(0) + qp.Identity(1)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({})], 1.0)

def test_qsc_r2_pauli_sentence_prod_dispatch_s7_9():
    op = qp.ops.Prod(qp.PauliX(0), qp.PauliY(1))
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Y})], 1.0)

def test_qsc_r2_pauli_sentence_identity_dispatch_s7_10():
    op = qp.Identity(0)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({})], 1.0)

def test_qsc_r2_pauli_sentence_linear_combination_dispatch_s7_11():
    op = qp.ops.LinearCombination([2.0, 3.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
    assert np.isclose(ps[PauliWord({1: Z})], 3.0)

def test_qsc_r2_pauli_sentence_linear_combination_non_pauli_raises_s7_12():
    op = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(op)

def test_qsc_r2_pauli_sentence_default_dispatch_raises_s7_13():
    op = qp.Hadamard(0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(op)

def test_qsc_r2_pauli_sentence_public_sum_roundtrip_s7_14():
    op = qp.PauliX(0) + qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({1: Z})], 1.0)

def test_qsc_r2_pauli_sentence_pauliword_input_s7_15():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert np.isclose(ps[pw], 1.0)

def test_qsc_r2_pauli_sentence_paulisentence_input_s7_16():
    ps_in = PauliSentence({PauliWord({0: X}): 2.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r2_is_pauli_sentence_true_false_s7_17():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_r2_pauli_decompose_hermitian_roundtrip_s7_18():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res = pauli_decompose(H, check_hermitian=True)
    mat = qp.matrix(res)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_pauli_true_returns_pauli_sentence_s7_19():
    H = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s7_20():
    H = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_sparse_roundtrip_s7_21():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    Hs = sps.csr_matrix(H)
    res = pauli_decompose(Hs, check_hermitian=True)
    mat = qp.matrix(res)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_non_hermitian_raises_s7_22():
    H = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_validate_sparse_matrix_shape_errors_s7_23():
    with pytest.raises(ValueError, match='empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_validate_and_normalize_errors_s7_24():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

def test_qsc_r2_validate_and_normalize_ok_s7_25():
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wo) == [0, 1]

def test_qsc_r2_check_hermitian_sparse_ok_and_fail_s7_26():
    H = sps.csr_matrix(np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex))
    assert _check_hermitian_sparse(H) is None
    Hn = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(Hn)

def test_qsc_r2_generalized_pauli_decompose_pauli_true_s7_27():
    H = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    assert obs[0] == [('Z', 0)]

def test_qsc_r2_generalized_pauli_decompose_sparse_empty_s7_28():
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty matrix'):
        _generalized_pauli_decompose_sparse(H)

def test_qsc_r2_generalized_pauli_decompose_sparse_pauli_true_s7_29():
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert obs[0] == [('Z', 0)]

def test_qsc_r2_pauli_decompose_wire_order_s7_30():
    H = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    res = pauli_decompose(H, wire_order=[5])
    assert res.wires == qp.wires.Wires([5])

def test_qsc_r2_pauli_decompose_2qubit_roundtrip_s7_31():
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res = pauli_decompose(H, check_hermitian=True)
    np.testing.assert_allclose(qp.matrix(res), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_2qubit_roundtrip_s7_32():
    rng = np.random.default_rng(321)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    Hs = sps.csr_matrix(H)
    res = pauli_decompose(Hs, check_hermitian=True)
    np.testing.assert_allclose(qp.matrix(res), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_dense_sparse_consistency_s7_33():
    rng = np.random.default_rng(99)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res_dense = pauli_decompose(H, check_hermitian=True, pauli=True)
    res_sparse = pauli_decompose(sps.csr_matrix(H), check_hermitian=True, pauli=True)
    assert set(res_dense.keys()) == set(res_sparse.keys())
    for k in res_dense:
        assert np.isclose(res_dense[k], res_sparse[k], rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_imaginary_hermitian_s7_34():
    H = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert np.isclose(ps[PauliWord({0: Y})], 1.0)

def test_qsc_r2_pauli_decompose_identity_only_s7_35():
    H = np.eye(2, dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert np.isclose(ps[PauliWord({})], 1.0)

def test_qsc_r2_pauli_decompose_abstract_skip_hermitian_s7_36():
    H = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    res = pauli_decompose(H, check_hermitian=False)
    assert isinstance(res, qp.Hamiltonian)

# === Segment 8 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_qsc_r2_pauli_sentence_sprod_dispatch_lines634_636_s8_1():
    op = qp.ops.SProd(base=qp.PauliX(0), scalar=2.5)
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 2.5})
    assert ps == expected
    assert np.isclose(ps[PauliWord({0: X})], 2.5)

def test_qsc_r2_pauli_sentence_sprod_complex_scalar_s8_2():
    op = qp.ops.SProd(base=qp.PauliZ(1), scalar=1j * 3.0)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({1: Z})], 1j * 3.0)

def test_qsc_r2_pauli_sentence_sprod_multi_term_base_s8_3():
    base = qp.PauliX(0) + qp.PauliY(1)
    op = qp.ops.SProd(base=base, scalar=0.5)
    ps = _pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 0.5)
    assert np.isclose(ps[PauliWord({1: Y})], 0.5)

def test_qsc_r2_pauli_sentence_public_sprod_roundtrip_s8_4():
    op = qp.ops.SProd(base=qp.PauliX(0), scalar=2.0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
