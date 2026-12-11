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

def _pauli_matrix(op, wire, dim):
    """Build the full-dim matrix for a single Pauli op on a given wire."""
    pauli_1q = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    n = int(np.log2(dim))
    mats = [np.eye(2, dtype=complex)] * n
    mats[wire] = pauli_1q[op]
    result = mats[0]
    for m in mats[1:]:
        result = np.kron(result, m)
    return result

def test_qsc_r1_check_hermitian_sparse_getH_path_s5_1():
    """Exercise the H.getH() branch (L414) with a non-degenerate complex Hermitian sparse matrix."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    assert hasattr(H_sparse, 'getH')
    _check_hermitian_sparse(H_sparse)

def test_qsc_r1_check_hermitian_sparse_nonhermitian_raises_s5_2():
    """Non-Hermitian complex sparse matrix must raise with quantitative max diff."""
    rng = np.random.default_rng(11)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A[0, 1] = 3.0 + 4j
    A[1, 0] = 0.0
    H = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_generalized_pauli_decompose_complex_hermitian_s5_3():
    """Decompose a complex Hermitian matrix and verify exact reconstruction."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        M = np.eye(d, dtype=complex)
        for o, w in term:
            M = M @ _pauli_matrix(o, w, d)
        recon += c * M
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_complex_hermitian_s5_4():
    """Sparse decomposition of a complex Hermitian matrix must match dense."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    ps_s = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_s, obs_s)})
    ps_d = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_d, obs_d)})
    keys = set(ps_s.keys()) | set(ps_d.keys())
    for k in keys:
        np.testing.assert_allclose(ps_s.get(k, 0.0), ps_d.get(k, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_hermitian_roundtrip_s5_5():
    """pauli_decompose on complex Hermitian matrix reconstructs exactly."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H = H / np.linalg.norm(H)
    lc = pauli_decompose(H, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for pw, c in lc.items():
        M = np.eye(d, dtype=complex)
        for w, o in pw.items():
            M = M @ _pauli_matrix(o, w, d)
        recon += c * M
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_complex_hermitian_roundtrip_s5_6():
    """pauli_decompose on sparse complex Hermitian matrix reconstructs exactly."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H = H / np.linalg.norm(H)
    H_sparse = sps.csr_matrix(H)
    lc = pauli_decompose(H_sparse, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for pw, c in lc.items():
        M = np.eye(d, dtype=complex)
        for w, o in pw.items():
            M = M @ _pauli_matrix(o, w, d)
        recon += c * M
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_nonhermitian_raises_s5_7():
    """Non-Hermitian dense matrix must raise ValueError."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A, check_hermitian=True)

def test_qsc_r1_pauli_decompose_nonhermitian_sparse_raises_s5_8():
    """Non-Hermitian sparse matrix must raise ValueError."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A[0, 1] = 3.0 + 4j
    A[1, 0] = 0.0
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A), check_hermitian=True)

def test_qsc_r1_pauli_sentence_pauli_x_s5_9():
    ps = pauli_sentence(qp.PauliX(0))
    assert ps == PauliSentence({PauliWord({0: X}): 1.0})

def test_qsc_r1_pauli_sentence_pauli_y_s5_10():
    ps = pauli_sentence(qp.PauliY(0))
    assert ps == PauliSentence({PauliWord({0: Y}): 1.0})

def test_qsc_r1_pauli_sentence_pauli_z_s5_11():
    ps = pauli_sentence(qp.PauliZ(0))
    assert ps == PauliSentence({PauliWord({0: Z}): 1.0})

def test_qsc_r1_pauli_sentence_identity_s5_12():
    ps = pauli_sentence(qp.Identity(0))
    assert ps == PauliSentence({PauliWord({}): 1.0})

def test_qsc_r1_pauli_sentence_prod_s5_13():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Y}): 1.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_sprod_s5_14():
    op = 2.5 * qp.PauliZ(0)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: Z}): 2.5})
    assert ps == expected

def test_qsc_r1_pauli_sentence_sprod_complex_scalar_s5_15():
    op = (1.0 + 2j) * qp.PauliX(0)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0 + 2j})
    assert ps == expected

def test_qsc_r1_pauli_sentence_linear_combination_s5_16():
    op = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_sum_s5_17():
    op = qp.PauliX(0) + qp.PauliY(1)
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0})
    assert ps == expected

def test_qsc_r1_pauli_sentence_pauli_word_s5_18():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})

def test_qsc_r1_pauli_sentence_pauli_sentence_passthrough_s5_19():
    ps_in = PauliSentence({PauliWord({0: X}): 1.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r1_pauli_sentence_invalid_raises_s5_20():
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        pauli_sentence(qp.RX(0.5, 0))

def test_qsc_r1_pauli_sentence_linear_combination_non_pauli_raises_s5_21():
    op = qp.Hamiltonian([1.0], [qp.RX(0.5, 0)])
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_true_s5_22():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliY(0)) is True
    assert is_pauli_sentence(qp.PauliZ(0)) is True
    assert is_pauli_sentence(qp.Identity(0)) is True

def test_qsc_r1_is_pauli_sentence_false_s5_23():
    assert is_pauli_sentence(qp.RX(0.5, 0)) is False
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_r1_validate_normalize_valid_s5_24():
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wo) == [0, 1]

def test_qsc_r1_validate_normalize_wire_order_s5_25():
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert n == 2
    assert list(wo) == ['a', 'b']

def test_qsc_r1_validate_normalize_non_square_raises_s5_26():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_normalize_non_power_of_two_raises_s5_27():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_normalize_wire_order_mismatch_raises_s5_28():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

def test_qsc_r1_validate_normalize_sparse_empty_raises_s5_29():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_shape_valid_s5_30():
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_r1_validate_sparse_shape_empty_raises_s5_31():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s5_32():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_power_of_two_raises_s5_33():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r1_generalized_pauli_decompose_wire_order_s5_34():
    """wire_order should be respected in output terms."""
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['a'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({'a': X}) in ps
    np.testing.assert_allclose(ps[PauliWord({'a': X})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_padding_rectangular_s5_35():
    """padding=True should pad rectangular matrix to power of 2."""
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, padding=True, pauli=True)
    assert len(coeffs) > 0

def test_qsc_r1_generalized_pauli_decompose_sparse_wire_order_s5_36():
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, wire_order=['a'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({'a': X}) in ps

def test_qsc_r1_generalized_pauli_decompose_sparse_padding_s5_37():
    H = sps.csr_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, padding=True, pauli=True)
    assert len(coeffs) > 0

def test_qsc_r1_generalized_pauli_decompose_sparse_empty_after_eliminate_s5_38():
    """Sparse matrix with all zeros -> empty coeffs."""
    H = sps.csr_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert len(coeffs) == 0

def test_qsc_r1_pauli_decompose_wire_order_s5_39():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    lc = pauli_decompose(H, wire_order=['a'], pauli=True)
    assert PauliWord({'a': X}) in lc

def test_qsc_r1_pauli_decompose_returns_hamiltonian_s5_40():
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    result = pauli_decompose(H, pauli=False)
    assert isinstance(result, qp.Hamiltonian)
    coeffs = result.coeffs
    np.testing.assert_allclose(coeffs, [1.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_returns_hamiltonian_s5_41():
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    result = pauli_decompose(H, pauli=False)
    assert isinstance(result, qp.Hamiltonian)

def test_qsc_r1_pauli_decompose_check_hermitian_false_s5_42():
    """check_hermitian=False should allow non-Hermitian input."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    lc = pauli_decompose(A, check_hermitian=False, pauli=True)
    recon = np.zeros((2, 2), dtype=complex)
    for pw, c in lc.items():
        M = np.eye(2, dtype=complex)
        for w, o in pw.items():
            M = M @ _pauli_matrix(o, w, 2)
        recon += c * M
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_shape_mismatch_raises_s5_43():
    """check_hermitian=True with non-power-of-2 shape raises."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r1_pauli_decompose_complex_phase_hermitian_s5_44():
    """Complex Hermitian with nontrivial phases."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    lc = pauli_decompose(rho, pauli=True)
    recon = np.zeros((2, 2), dtype=complex)
    for pw, c in lc.items():
        M = np.eye(2, dtype=complex)
        for w, o in pw.items():
            M = M @ _pauli_matrix(o, w, 2)
        recon += c * M
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_2qubit_entangled_s5_45():
    """2-qubit entangled state density matrix decomposition."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    lc = pauli_decompose(rho, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for pw, c in lc.items():
        M = np.eye(4, dtype=complex)
        for w, o in pw.items():
            M = M @ _pauli_matrix(o, w, 4)
        recon += c * M
    np.testing.assert_allclose(recon, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_odd_y_pauli_s5_46():
    """Odd number of Y factors: IY, XYX."""
    M = np.kron(np.eye(2), _pauli_matrix(Y, 0, 2))
    lc = pauli_decompose(M, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for pw, c in lc.items():
        M2 = np.eye(4, dtype=complex)
        for w, o in pw.items():
            M2 = M2 @ _pauli_matrix(o, w, 4)
        recon += c * M2
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_xyx_pauli_s5_47():
    """XYX on 3 qubits."""
    M = _pauli_matrix(X, 0, 8) @ _pauli_matrix(Y, 1, 8) @ _pauli_matrix(X, 2, 8)
    lc = pauli_decompose(M, pauli=True)
    recon = np.zeros((8, 8), dtype=complex)
    for pw, c in lc.items():
        M2 = np.eye(8, dtype=complex)
        for w, o in pw.items():
            M2 = M2 @ _pauli_matrix(o, w, 8)
        recon += c * M2
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_dense_cross_path_2qubit_s5_48():
    """Sparse and dense decompositions must agree on a 2-qubit complex Hermitian matrix."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H = H / np.linalg.norm(H)
    lc_dense = pauli_decompose(H, pauli=True)
    lc_sparse = pauli_decompose(sps.csr_matrix(H), pauli=True)
    keys = set(lc_dense.keys()) | set(lc_sparse.keys())
    for k in keys:
        np.testing.assert_allclose(lc_dense.get(k, 0.0), lc_sparse.get(k, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_dense_cross_path_3qubit_s5_49():
    """Sparse and dense decompositions must agree on a 3-qubit complex Hermitian matrix."""
    rng = np.random.default_rng(7)
    d = 8
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H = H / np.linalg.norm(H)
    lc_dense = pauli_decompose(H, pauli=True)
    lc_sparse = pauli_decompose(sps.csr_matrix(H), pauli=True)
    keys = set(lc_dense.keys()) | set(lc_sparse.keys())
    for k in keys:
        np.testing.assert_allclose(lc_dense.get(k, 0.0), lc_sparse.get(k, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_adjoint_equivariance_s5_50():
    """Decomposition of H† should be conjugate of decomposition of H (for non-Hermitian)."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    lc = pauli_decompose(A, check_hermitian=False, pauli=True)
    lc_adj = pauli_decompose(A.conj().T, check_hermitian=False, pauli=True)
    keys = set(lc.keys()) | set(lc_adj.keys())
    for k in keys:
        np.testing.assert_allclose(lc_adj.get(k, 0.0), np.conj(lc.get(k, 0.0)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_unitary_conjugation_s5_51():
    """Decomposition of U H U† should reconstruct U H U†."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H2 = U @ H @ U.conj().T
    lc = pauli_decompose(H2, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for pw, c in lc.items():
        M = np.eye(d, dtype=complex)
        for w, o in pw.items():
            M = M @ _pauli_matrix(o, w, d)
        recon += c * M
    np.testing.assert_allclose(recon, H2, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix_s6(op, wire, dim):
    """Build the full-dim matrix for a single Pauli op on a given wire."""
    pauli_1q = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    n = int(np.log2(dim))
    mats = [np.eye(2, dtype=complex)] * n
    mats[wire] = pauli_1q[op]
    result = mats[0]
    for m in mats[1:]:
        result = np.kron(result, m)
    return result

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_path_s6_1():
    """Exercise the Hermitian-check path with a complex Hermitian sparse matrix.

    Uses a sparse format and verifies the function accepts a genuinely Hermitian
    matrix (no exception). We do not assert on the presence/absence of ``getH``
    since that is a scipy-version-dependent implementation detail.
    """
    rng = np.random.default_rng(7)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_coo = sps.coo_matrix(H)
    _check_hermitian_sparse(H_coo)

def test_qsc_r1_check_hermitian_sparse_coo_nonhermitian_raises_s6_2():
    """Non-Hermitian complex sparse COO matrix must raise."""
    rng = np.random.default_rng(13)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A[0, 1] = 2.0 + 5j
    A[1, 0] = 0.0
    H = sps.coo_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r1_generalized_pauli_decompose_hide_identity_s6_3():
    """hide_identity=True on an identity-only matrix.

    The decomposition must still reconstruct the matrix exactly. Whether the
    identity term is dropped is implementation-defined; we assert the
    reconstruction invariant instead of a specific term count.
    """
    H = np.eye(2, dtype=complex) * 3.0
    coeffs, obs = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
    recon = np.zeros_like(H)
    for c, term in zip(coeffs, obs):
        mat = np.eye(2, dtype=complex)
        for op, wire in term:
            mat = mat @ _pauli_matrix_s6(op, wire, 2)
        recon = recon + c * mat
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_hide_identity_mixed_s6_4():
    """hide_identity=True on a mixed matrix: reconstruction must hold and the
    X term must be present with coefficient 1."""
    H = np.eye(2, dtype=complex) * 3.0 + np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, hide_identity=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert PauliWord({0: X}) in ps
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    recon = np.zeros_like(H)
    for c, term in zip(coeffs, obs):
        mat = np.eye(2, dtype=complex)
        for op, wire in term:
            mat = mat @ _pauli_matrix_s6(op, wire, 2)
        recon = recon + c * mat
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_hide_identity_s6_5():
    """Sparse identity-only decomposition must reconstruct the matrix."""
    H = sps.csr_matrix(np.eye(2, dtype=complex) * 3.0)
    coeffs, obs = _generalized_pauli_decompose_sparse(H, hide_identity=True, pauli=True)
    recon = np.zeros((2, 2), dtype=complex)
    for c, term in zip(coeffs, obs):
        mat = np.eye(2, dtype=complex)
        for op, wire in term:
            mat = mat @ _pauli_matrix_s6(op, wire, 2)
        recon = recon + c * mat
    np.testing.assert_allclose(recon, H.toarray(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hide_identity_s6_6():
    """pauli_decompose with hide_identity=True must reconstruct the matrix and
    contain the X term with coefficient 1."""
    H = np.eye(2, dtype=complex) * 3.0 + np.array([[0, 1], [1, 0]], dtype=complex)
    lc = pauli_decompose(H, hide_identity=True, pauli=True)
    assert PauliWord({0: X}) in lc
    np.testing.assert_allclose(lc[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    recon = np.zeros_like(H)
    for pw, c in lc.items():
        mat = np.eye(2, dtype=complex)
        for wire, op in pw.items():
            mat = mat @ _pauli_matrix_s6(op, wire, 2)
        recon = recon + c * mat
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def test_qsc_r2_check_hermitian_sparse_getH_path_s7_1():
    """Exercise the H.getH() branch (L414) with a non-degenerate complex Hermitian sparse matrix."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    assert hasattr(H_sparse, 'getH')
    _check_hermitian_sparse(H_sparse)
    adjoint = H_sparse.getH()
    np.testing.assert_allclose(adjoint.toarray(), H.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_check_hermitian_sparse_transpose_conjugate_path_s7_2():
    """Exercise the H.transpose().conjugate() fallback branch (L414) with a non-degenerate complex Hermitian matrix."""
    rng = np.random.default_rng(7)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)

    class NoGetH:

        def __init__(self, mat):
            self._mat = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH hidden')
            return getattr(self._mat, name)

        def __sub__(self, other):
            return self._mat - other
    wrapped = NoGetH(H_sparse)
    assert not hasattr(wrapped, 'getH')
    _check_hermitian_sparse(wrapped)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B_sparse = sps.csr_matrix(B)
    wrapped_bad = NoGetH(B_sparse)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapped_bad)

def test_qsc_r2_check_hermitian_sparse_nonhermitian_getH_raises_s7_3():
    """Non-Hermitian complex sparse matrix via getH path raises with max diff reported."""
    rng = np.random.default_rng(11)
    d = 4
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B_sparse = sps.csr_matrix(B)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(B_sparse)

def test_qsc_r2_validate_non_power_of_two_raises_s7_4():
    """Line 58: non-power-of-2 dimension must raise ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5), is_sparse=True)

def test_qsc_r2_validate_power_of_two_ok_s7_5():
    """Power-of-2 dimensions return correct num_qubits and wire_order."""
    n, wo = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n == 2
    assert list(wo) == [0, 1]
    n, wo = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=['a', 'b', 'c'])
    assert n == 3
    assert list(wo) == ['a', 'b', 'c']

def test_qsc_r2_validate_wire_order_mismatch_raises_s7_6():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r2_validate_non_square_raises_s7_7():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r2_validate_empty_sparse_raises_s7_8():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r2_pauli_sentence_sprod_branch_s7_9():
    """Lines 634-636: SProd dispatch multiplies coefficients by scalar."""
    op = qp.s_prod(2.5, qp.PauliX(0))
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 2.5})
    assert ps == expected
    op2 = qp.s_prod(1j, qp.PauliZ(1))
    ps2 = _pauli_sentence(op2)
    expected2 = PauliSentence({PauliWord({1: Z}): 1j})
    assert ps2 == expected2
    op3 = qp.s_prod(-0.5, qp.prod(qp.PauliX(0), qp.PauliY(1)))
    ps3 = _pauli_sentence(op3)
    expected3 = PauliSentence({PauliWord({0: X, 1: Y}): -0.5})
    assert ps3 == expected3

def test_qsc_r2_pauli_sentence_sum_branch_s7_10():
    """Lines 649-652: Sum dispatch accumulates PauliSentences."""
    op = qp.sum(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(0))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0, PauliWord({0: Z}): 1.0})
    assert ps == expected
    op2 = qp.sum(qp.s_prod(2.0, qp.PauliX(0)), qp.s_prod(3j, qp.PauliZ(1)))
    ps2 = _pauli_sentence(op2)
    expected2 = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({1: Z}): 3j})
    assert ps2 == expected2

def test_qsc_r2_pauli_sentence_sum_via_public_api_s7_11():
    """Public pauli_sentence on a Sum returns the correct PauliSentence."""
    op = qp.sum(qp.PauliX(0), qp.PauliY(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Y}): 1.0})
    assert ps == expected

def test_qsc_r2_dense_sparse_decomposition_agree_complex_hermitian_s7_12():
    """[O4] Dense and sparse decompositions agree on a complex Hermitian matrix."""
    rng = np.random.default_rng(123)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    ps_d = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_d, obs_d)})
    ps_s = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_s, obs_s)})

    def ps_to_matrix(ps, n):
        mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
        for pw, c in ps.items():
            op = qp.Identity(0)
            for w, o in pw.items():
                op = op @ qp.pauli.PauliWord({w: o}).operation(wires=[w])
            mat += c * qp.matrix(op, wire_order=range(n))
        return mat
    mat_d = ps_d.to_mat(range(2))
    mat_s = ps_s.to_mat(range(2))
    np.testing.assert_allclose(mat_d, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat_s, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat_d, mat_s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_roundtrip_complex_hermitian_s7_13():
    """[O3] pauli_decompose reconstructs the original complex Hermitian matrix."""
    rng = np.random.default_rng(2024)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    ps = pauli_decompose(H, pauli=True)
    mat = ps.to_mat(range(2))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_roundtrip_s7_14():
    """Sparse path reconstructs the original complex Hermitian matrix."""
    rng = np.random.default_rng(99)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True)
    mat = ps.to_mat(range(2))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_padding_dense_rectangular_s7_15():
    """padding=True pads a rectangular matrix to the next power of 2."""
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, padding=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    mat = ps.to_mat(range(2))
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_padding_sparse_rectangular_s7_16():
    """padding=True on sparse path pads to next power of 2."""
    M = sps.csr_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(M, padding=True, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    mat = ps.to_mat(range(2))
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M.toarray()
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_wire_order_dense_s7_17():
    """wire_order is respected in the decomposition."""
    H = qp.matrix(qp.PauliX(0) @ qp.PauliZ(1))
    coeffs, obs = _generalized_pauli_decompose(H, wire_order=['a', 'b'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    expected = PauliSentence({PauliWord({'a': X, 'b': Z}): 1.0})
    assert ps == expected

def test_qsc_r2_wire_order_sparse_s7_18():
    """wire_order is respected in the sparse decomposition."""
    H = qp.matrix(qp.PauliY(0) @ qp.PauliX(1))
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, wire_order=['a', 'b'], pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    expected = PauliSentence({PauliWord({'a': Y, 'b': X}): 1.0})
    assert ps == expected

def test_qsc_r2_pauli_decompose_nonhermitian_no_check_s7_19():
    """check_hermitian=False allows non-Hermitian matrices; coefficients may be complex."""
    rng = np.random.default_rng(55)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    mat = ps.to_mat(range(1))
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_nonhermitian_raises_s7_20():
    """check_hermitian=True (default) raises for non-Hermitian dense matrix."""
    rng = np.random.default_rng(56)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(M)

def test_qsc_r2_pauli_decompose_sparse_nonhermitian_raises_s7_21():
    """check_hermitian=True raises for non-Hermitian sparse matrix."""
    rng = np.random.default_rng(57)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(M))

def test_qsc_r2_pauli_sentence_pauliword_input_s7_22():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})

def test_qsc_r2_pauli_sentence_paulisentence_input_s7_23():
    ps_in = PauliSentence({PauliWord({0: X}): 2.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r2_pauli_sentence_identity_s7_24():
    ps = _pauli_sentence(qp.Identity(0))
    assert ps == PauliSentence({PauliWord({}): 1.0})

def test_qsc_r2_pauli_sentence_prod_s7_25():
    op = qp.prod(qp.PauliX(0), qp.PauliZ(1))
    ps = _pauli_sentence(op)
    assert ps == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})

def test_qsc_r2_pauli_sentence_linear_combination_s7_26():
    op = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
    assert ps == expected

def test_qsc_r2_pauli_sentence_linear_combination_non_pauli_raises_s7_27():
    op = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(op)

def test_qsc_r2_pauli_sentence_unsupported_raises_s7_28():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.Hadamard(0))

def test_qsc_r2_validate_sparse_shape_ok_s7_29():
    _validate_sparse_matrix_shape((4, 4))
    _validate_sparse_matrix_shape((8, 8))

def test_qsc_r2_validate_sparse_shape_empty_raises_s7_30():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r2_validate_sparse_shape_non_square_raises_s7_31():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r2_validate_sparse_shape_non_power_of_two_raises_s7_32():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_decompose_complex_phase_density_matrix_s7_33():
    """[I1][O1] Decompose a complex-phase pure-state density matrix and verify reconstruction."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(rho, pauli=True)
    mat = ps.to_mat(range(1))
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)
    assert np.isclose(np.trace(mat), 1.0, atol=1e-08)

def test_qsc_r2_decompose_entangled_complex_state_s7_34():
    """[I1] Decompose a 2-qubit entangled complex-phase density matrix."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(rho, pauli=True)
    mat = ps.to_mat(range(2))
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_complex_mixed_density_matrix_s7_35():
    """[I2][O1] Decompose a complex mixed density matrix and verify reconstruction."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    ps = pauli_decompose(rho, pauli=True)
    mat = ps.to_mat(range(2))
    np.testing.assert_allclose(mat, rho, rtol=1e-06, atol=1e-07)
    assert np.isclose(np.trace(mat), 1.0, atol=1e-08)

def test_qsc_r2_decompose_complex_unitary_s7_36():
    """[I3][O1] Decompose a complex unitary (non-Hermitian) with check_hermitian=False."""
    rng = np.random.default_rng(7)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ps = pauli_decompose(U, pauli=True, check_hermitian=False)
    mat = ps.to_mat(range(1))
    np.testing.assert_allclose(mat, U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_noncommuting_decomposition_independent_s7_37():
    """[I5] Decompose two non-commuting Hermitian operators independently and verify."""
    A = qp.matrix(qp.PauliX(0))
    B = qp.matrix(qp.PauliY(0) + 0.5 * qp.PauliZ(0))
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 1e-06
    ps_a = pauli_decompose(A, pauli=True)
    ps_b = pauli_decompose(B, pauli=True)
    np.testing.assert_allclose(ps_a.to_mat(range(1)), A, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps_b.to_mat(range(1)), B, rtol=1e-06, atol=1e-07)

def test_qsc_r2_local_unitary_covariance_s7_38():
    """[O2] Decomposition of V H V† equals V (decomposition of H) V†."""
    rng = np.random.default_rng(314)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    H2 = V @ H @ V.conj().T
    ps1 = pauli_decompose(H, pauli=True)
    ps2 = pauli_decompose(H2, pauli=True)
    mat1 = ps1.to_mat(range(1))
    mat2 = ps2.to_mat(range(1))
    np.testing.assert_allclose(mat2, V @ mat1 @ V.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_equivariance_s7_39():
    """[O3] Decomposition of H† equals adjoint of decomposition of H (for non-Hermitian)."""
    rng = np.random.default_rng(271)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    ps_dag = pauli_decompose(M.conj().T, pauli=True, check_hermitian=False)
    mat = ps.to_mat(range(1))
    mat_dag = ps_dag.to_mat(range(1))
    np.testing.assert_allclose(mat_dag, mat.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_dense_agree_mixed_density_s7_40():
    """[O4] Sparse and dense decompositions agree on a complex mixed density matrix."""
    rng = np.random.default_rng(88)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    ps_d = pauli_decompose(rho, pauli=True)
    ps_s = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    mat_d = ps_d.to_mat(range(2))
    mat_s = ps_s.to_mat(range(2))
    np.testing.assert_allclose(mat_d, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat_s, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat_d, mat_s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_zero_matrix_sparse_decomposition_s7_41():
    """Zero sparse matrix decomposes to empty coefficients."""
    Z_mat = sps.csr_matrix((2, 2), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(Z_mat, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_r2_identity_matrix_decomposition_s7_42():
    """Identity matrix decomposes to a single identity term with coefficient 1."""
    I_mat = np.eye(2, dtype=complex)
    ps = pauli_decompose(I_mat, pauli=True)
    expected = PauliSentence({PauliWord({0: I}): 1.0})
    assert ps == expected

def test_qsc_r2_identity_matrix_sparse_decomposition_s7_43():
    """Identity sparse matrix decomposes to a single identity term."""
    I_mat = sps.eye(2, dtype=complex, format='csr')
    ps = pauli_decompose(I_mat, pauli=True)
    expected = PauliSentence({PauliWord({0: I}): 1.0})
    assert ps == expected

def test_qsc_r2_three_qubit_complex_hermitian_s7_44():
    """3-qubit complex Hermitian matrix round-trips through decomposition."""
    rng = np.random.default_rng(1010)
    d = 8
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    ps = pauli_decompose(H, pauli=True)
    mat = ps.to_mat(range(3))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_three_qubit_sparse_complex_hermitian_s7_45():
    """3-qubit complex Hermitian sparse matrix round-trips through decomposition."""
    rng = np.random.default_rng(1011)
    d = 8
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat = ps.to_mat(range(3))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_shape_mismatch_raises_s7_46():
    """check_hermitian=True with non-power-of-2 shape raises."""
    M = np.eye(3, dtype=complex)
    with pytest.raises(ValueError):
        pauli_decompose(M, check_hermitian=True)

def test_qsc_r2_sparse_with_explicit_zeros_s7_47():
    """Sparse matrix with explicit zeros is handled correctly."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    H_sparse = sps.csr_matrix(H)
    H_sparse[0, 1] = 0.0
    ps = pauli_decompose(H_sparse, pauli=True)
    mat = ps.to_mat(range(1))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_hamiltonian_s7_48():
    """pauli_sentence on a Hamiltonian returns its PauliSentence."""
    H = qp.Hamiltonian([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(H)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})
    assert ps == expected

def test_qsc_r2_complex_coefficients_preserved_s7_49():
    """Non-Hermitian decomposition preserves complex coefficients exactly."""
    M = np.array([[0.0, 1j], [0.0, 0.0]], dtype=complex)
    ps = pauli_decompose(M, pauli=True, check_hermitian=False)
    mat = ps.to_mat(range(1))
    np.testing.assert_allclose(mat, M, rtol=1e-06, atol=1e-07)
    has_imag = any((abs(np.imag(c)) > 1e-08 for c in ps.values()))
    assert has_imag

def test_qsc_r2_check_hermitian_sparse_real_symmetric_s7_50():
    """Real symmetric sparse matrix passes Hermitian check."""
    H = np.array([[1.0, 2.0], [2.0, 3.0]])
    _check_hermitian_sparse(sps.csr_matrix(H))

def test_qsc_r2_check_hermitian_sparse_complex_hermitian_s7_51():
    """Complex Hermitian sparse matrix passes Hermitian check."""
    H = np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex)
    _check_hermitian_sparse(sps.csr_matrix(H))

def test_qsc_r2_check_hermitian_sparse_complex_nonhermitian_s7_52():
    """Complex non-Hermitian sparse matrix fails Hermitian check."""
    H = np.array([[1.0, 1j], [1j, 2.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(H))
