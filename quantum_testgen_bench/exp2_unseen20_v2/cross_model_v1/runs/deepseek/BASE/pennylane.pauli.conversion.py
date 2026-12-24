# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _dense_from_ps(ps, n):
    """Build dense matrix of a PauliSentence on n qubits (wires 0..n-1)."""
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * qp.matrix(qp.pauli.pauli_word_to_string(pw, wire_order=range(n)) and _pw_to_op(pw, n))
    return mat

def _pw_to_op(pw, n):
    """Convert PauliWord to a qp operator on wires 0..n-1."""
    ops = []
    for w in range(n):
        p = pw.get(w, I)
        ops.append({'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}[p](w))
    return qp.prod(*ops) if len(ops) > 1 else ops[0]

def _ps_matrix(ps, n):
    """Dense matrix of a PauliSentence on n qubits."""
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * qp.matrix(_pw_to_op(pw, n))
    return mat

def test_validate_inputs_valid_square_power_of_two_s0_1():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8))
    assert n == 3
    assert list(wires) == [0, 1, 2]

def test_validate_inputs_with_wire_order_s0_2():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert n == 2
    assert list(wires) == ['a', 'b']

def test_validate_inputs_non_square_raises_s0_3():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((4, 8))

def test_validate_inputs_non_power_of_two_raises_s0_4():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))

def test_validate_inputs_empty_sparse_raises_s0_5():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_inputs_wire_order_mismatch_raises_s0_6():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[0, 1])

def test_validate_sparse_shape_ok_s0_7():
    _validate_sparse_matrix_shape((4, 4))

def test_validate_sparse_shape_empty_raises_s0_8():
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_shape_non_square_raises_s0_9():
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((4, 8))

def test_validate_sparse_shape_non_power_of_two_raises_s0_10():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_check_hermitian_sparse_ok_s0_11():
    H = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)

def test_check_hermitian_sparse_non_hermitian_raises_s0_12():
    H = sps.csr_matrix(np.array([[1, 1], [0, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_generalized_decompose_identity_s0_13():
    mat = np.eye(2, dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_generalized_decompose_pauli_x_s0_14():
    mat = qp.matrix(qp.PauliX(0))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_generalized_decompose_pauli_y_s0_15():
    mat = qp.matrix(qp.PauliY(0))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(Y, 0)]

def test_generalized_decompose_pauli_z_s0_16():
    mat = qp.matrix(qp.PauliZ(0))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_generalized_decompose_two_qubit_zz_s0_17():
    mat = qp.matrix(qp.PauliZ(0) @ qp.PauliZ(1))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0), (Z, 1)]

def test_generalized_decompose_linear_combination_s0_18():
    H = 0.5 * qp.PauliX(0) + 0.25 * qp.PauliZ(0)
    mat = qp.matrix(H)
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert np.isclose(ps[PauliWord({0: X})], 0.5)
    assert np.isclose(ps[PauliWord({0: Z})], 0.25)

def test_generalized_decompose_wire_order_s0_19():
    mat = qp.matrix(qp.PauliX(0))
    coeffs, obs = _generalized_pauli_decompose(mat, wire_order=['a'], pauli=True)
    assert obs[0] == [(X, 'a')]

def test_generalized_decompose_non_pauli_returns_operators_s0_20():
    mat = qp.matrix(qp.PauliX(0))
    coeffs, obs = _generalized_pauli_decompose(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert isinstance(obs[0], qp.operation.Operator)

def test_sparse_decompose_identity_s0_21():
    mat = sps.csr_matrix(np.eye(2, dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(I, 0)]

def test_sparse_decompose_pauli_x_s0_22():
    mat = sps.csr_matrix(qp.matrix(qp.PauliX(0)))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(X, 0)]

def test_sparse_decompose_pauli_y_s0_23():
    mat = sps.csr_matrix(qp.matrix(qp.PauliY(0)))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(Y, 0)]

def test_sparse_decompose_pauli_z_s0_24():
    mat = sps.csr_matrix(qp.matrix(qp.PauliZ(0)))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert obs[0] == [(Z, 0)]

def test_sparse_decompose_two_qubit_s0_25():
    H = 0.5 * qp.PauliX(0) @ qp.PauliZ(1) + 0.25 * qp.PauliZ(0) @ qp.PauliZ(1)
    mat = sps.csr_matrix(qp.matrix(H))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 0.5)
    assert np.isclose(ps[PauliWord({0: Z, 1: Z})], 0.25)

def test_sparse_decompose_non_pauli_returns_operators_s0_26():
    mat = sps.csr_matrix(qp.matrix(qp.PauliX(0)))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, pauli=False)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)
    assert isinstance(obs[0], qp.operation.Operator)

def test_pauli_decompose_identity_dense_s0_27():
    H = np.eye(2, dtype=complex)
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    assert np.isclose(res.coeffs[0], 1.0)

def test_pauli_decompose_pauli_x_dense_s0_28():
    H = qp.matrix(qp.PauliX(0))
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    assert np.isclose(res.coeffs[0], 1.0)
    assert res.ops[0].name == 'PauliX'

def test_pauli_decompose_pauli_sentence_output_s0_29():
    H = qp.matrix(0.5 * qp.PauliX(0) + 0.25 * qp.PauliZ(0))
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert np.isclose(res[PauliWord({0: X})], 0.5)
    assert np.isclose(res[PauliWord({0: Z})], 0.25)

def test_pauli_decompose_two_qubit_hamiltonian_s0_30():
    H = 0.5 * qp.PauliX(0) @ qp.PauliY(1) + 0.25 * qp.PauliZ(0) @ qp.PauliZ(1)
    mat = qp.matrix(H)
    res = pauli_decompose(mat, pauli=True)
    assert np.isclose(res[PauliWord({0: X, 1: Y})], 0.5)
    assert np.isclose(res[PauliWord({0: Z, 1: Z})], 0.25)

def test_pauli_decompose_wire_order_s0_31():
    H = qp.matrix(qp.PauliX(0))
    res = pauli_decompose(H, wire_order=['a'], pauli=True)
    assert np.isclose(res[PauliWord({'a': X})], 1.0)

def test_pauli_decompose_non_hermitian_raises_s0_32():
    H = np.array([[1, 1], [0, 2]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_non_hermitian_skipped_s0_33():
    H = np.array([[1, 1], [0, 2]], dtype=complex)
    res = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert isinstance(res, PauliSentence)

def test_pauli_decompose_sparse_identity_s0_34():
    H = sps.csr_matrix(np.eye(2, dtype=complex))
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    assert np.isclose(res[PauliWord({0: I})], 1.0)

def test_pauli_decompose_sparse_pauli_x_s0_35():
    H = sps.csr_matrix(qp.matrix(qp.PauliX(0)))
    res = pauli_decompose(H, pauli=True)
    assert np.isclose(res[PauliWord({0: X})], 1.0)

def test_pauli_decompose_sparse_non_hermitian_raises_s0_36():
    H = sps.csr_matrix(np.array([[1, 1], [0, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H)

def test_pauli_decompose_sparse_hamiltonian_output_s0_37():
    H = sps.csr_matrix(qp.matrix(qp.PauliX(0)))
    res = pauli_decompose(H)
    assert isinstance(res, qp.Hamiltonian)
    assert np.isclose(res.coeffs[0], 1.0)

def test_pauli_decompose_roundtrip_random_hermitian_s0_38():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    res = pauli_decompose(H, pauli=True)
    reconstructed = _ps_matrix(res, 2)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_decompose_roundtrip_sparse_random_hermitian_s0_39():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    H_sparse = sps.csr_matrix(H)
    res = pauli_decompose(H_sparse, pauli=True)
    reconstructed = _ps_matrix(res, 2)
    assert np.allclose(reconstructed, H, atol=1e-08)

def test_pauli_sentence_from_pauli_word_s0_40():
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[pw], 1.0)

def test_pauli_sentence_from_pauli_sentence_s0_41():
    ps_in = PauliSentence({PauliWord({0: X}): 0.5})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_pauli_sentence_from_pauli_x_s0_42():
    op = qp.PauliX(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)

def test_pauli_sentence_from_pauli_y_s0_43():
    op = qp.PauliY(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: Y})], 1.0)

def test_pauli_sentence_from_pauli_z_s0_44():
    op = qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)

def test_pauli_sentence_from_identity_s0_45():
    op = qp.Identity(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({})], 1.0)

def test_pauli_sentence_from_prod_s0_46():
    op = qp.PauliX(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 1.0)

def test_pauli_sentence_from_sprod_s0_47():
    op = 2.5 * qp.PauliX(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.5)

def test_pauli_sentence_from_sum_s0_48():
    op = qp.PauliX(0) + qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 1.0)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)

def test_pauli_sentence_from_linear_combination_s0_49():
    op = qp.ops.LinearCombination([0.5, 0.25], [qp.PauliX(0), qp.PauliZ(0)])
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 0.5)
    assert np.isclose(ps[PauliWord({0: Z})], 0.25)

def test_pauli_sentence_from_linear_combination_non_pauli_raises_s0_50():
    op = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_from_unsupported_op_raises_s0_51():
    op = qp.Hadamard(0)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(op)

def test_pauli_sentence_from_hamiltonian_s0_52():
    H = qp.Hamiltonian([0.5, 0.25], [qp.PauliX(0), qp.PauliZ(0)])
    ps = pauli_sentence(H)
    assert np.isclose(ps[PauliWord({0: X})], 0.5)
    assert np.isclose(ps[PauliWord({0: Z})], 0.25)

def test_pauli_sentence_from_prod_with_sprod_s0_53():
    op = 2.0 * qp.PauliX(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 2.0)

def test_pauli_sentence_from_sum_with_sprod_s0_54():
    op = 2.0 * qp.PauliX(0) + 3.0 * qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
    assert np.isclose(ps[PauliWord({0: Z})], 3.0)

def test_is_pauli_sentence_true_for_pauli_x_s0_55():
    assert is_pauli_sentence(qp.PauliX(0)) is True

def test_is_pauli_sentence_true_for_pauli_sentence_s0_56():
    ps = PauliSentence({PauliWord({0: X}): 1.0})
    assert is_pauli_sentence(ps) is True

def test_is_pauli_sentence_true_for_sum_of_paulis_s0_57():
    op = qp.PauliX(0) + qp.PauliZ(0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_false_for_hadamard_s0_58():
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_is_pauli_sentence_false_for_cnot_s0_59():
    assert is_pauli_sentence(qp.CNOT([0, 1])) is False

def test_is_pauli_sentence_true_for_hamiltonian_s0_60():
    H = qp.Hamiltonian([0.5], [qp.PauliX(0)])
    assert is_pauli_sentence(H) is True

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pw_to_op_s1(pw, n):
    """Convert PauliWord to a qp operator on wires 0..n-1."""
    ops = []
    for w in range(n):
        p = pw.get(w, I)
        ops.append({'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}[p](w))
    return qp.prod(*ops) if len(ops) > 1 else ops[0]

def _ps_matrix_s1(ps, n):
    """Dense matrix of a PauliSentence on n qubits."""
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * qp.matrix(_pw_to_op_s1(pw, n))
    return mat

def _terms_to_ps(coeffs, obs):
    """Convert (coeffs, obs) output of the generalized decompositions to a PauliSentence."""
    ps = PauliSentence()
    for c, term in zip(coeffs, obs):
        pw = PauliWord({w: o for o, w in term})
        ps[pw] = ps.get(pw, 0) + c
    return ps

def test_generalized_decompose_padding_rectangular_s1_1():
    mat = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(mat, padding=True, pauli=True)
    ps = _terms_to_ps(coeffs, obs)
    reconstructed = _ps_matrix_s1(ps, 2)
    assert np.allclose(reconstructed[:2, :2], mat[:2, :2])

def test_sparse_decompose_padding_s1_2():
    mat = sps.csr_matrix(np.array([[1, 0, 0], [0, 1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(mat, padding=True, pauli=True)
    ps = _terms_to_ps(coeffs, obs)
    reconstructed = _ps_matrix_s1(ps, 2)
    assert np.allclose(reconstructed[:2, :2], mat.toarray()[:2, :2])

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pw_to_op_s2(pw, n):
    ops = []
    for w in range(n):
        p = pw.get(w, I)
        ops.append({'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}[p](w))
    return qp.prod(*ops) if len(ops) > 1 else ops[0]

def _ps_matrix_s2(ps, n):
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * qp.matrix(_pw_to_op_s2(pw, n))
    return mat

def test_pauli_decompose_returns_pauli_sentence_when_pauli_true_s2_1():
    """Line 536: pauli=True returns a PauliSentence with correct coefficients."""
    A = np.array([[-2, -2 + 1j, -2, -2], [-2 - 1j, 0, 0, -1], [-2, 0, -2, -1], [-2, -1, -1, 0]])
    ps = pauli_decompose(A, pauli=True)
    assert isinstance(ps, PauliSentence)
    expected = {PauliWord({0: I, 1: I}): -1.0, PauliWord({0: I, 1: X}): -1.5, PauliWord({0: I, 1: Y}): -0.5, PauliWord({0: I, 1: Z}): -1.0, PauliWord({0: X, 1: I}): -1.5, PauliWord({0: X, 1: X}): -1.0, PauliWord({0: X, 1: Z}): -0.5, PauliWord({0: Y, 1: Y}): 1.0, PauliWord({0: Z, 1: X}): -0.5, PauliWord({0: Z, 1: Y}): -0.5}
    assert set(ps.keys()) == set(expected.keys())
    for pw, coeff in expected.items():
        assert np.isclose(ps[pw], coeff, atol=1e-08)
    reconstructed = _ps_matrix_s2(ps, 2)
    assert np.allclose(reconstructed, A, atol=1e-08)

def test_pauli_decompose_pauli_true_wire_order_s2_2():
    """pauli=True respects a custom wire_order."""
    A = np.array([[2.0, 0.0], [0.0, 4.0]])
    ps = pauli_decompose(A, wire_order=['a'], pauli=True)
    assert isinstance(ps, PauliSentence)
    assert PauliWord({'a': I}) in ps
    assert PauliWord({'a': Z}) in ps
    assert np.isclose(ps[PauliWord({'a': I})], 3.0, atol=1e-08)
    assert np.isclose(ps[PauliWord({'a': Z})], -1.0, atol=1e-08)

def test_pauli_decompose_pauli_true_sparse_input_s2_3():
    """pauli=True works for sparse matrix inputs as well."""
    dense = np.array([[2.0, 0.0], [0.0, 4.0]])
    sparse = sps.csr_matrix(dense)
    ps = pauli_decompose(sparse, pauli=True)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: I})], 3.0, atol=1e-08)
    assert np.isclose(ps[PauliWord({0: Z})], -1.0, atol=1e-08)

def test_pauli_sentence_sprod_s2_4():
    """Lines 633-636: SProd dispatch multiplies all coefficients by the scalar."""
    base = qp.PauliX(0) @ qp.PauliZ(1)
    op = qp.s_prod(2.5, base)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X, 1: Z})
    assert pw in ps
    assert np.isclose(ps[pw], 2.5, atol=1e-08)
    assert np.allclose(_ps_matrix_s2(ps, 2), qp.matrix(op), atol=1e-08)

def test_pauli_sentence_sprod_negative_and_complex_scalar_s2_5():
    """SProd dispatch handles negative and complex scalars correctly."""
    base = qp.PauliY(0)
    op = qp.s_prod(-1.5j, base)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw = PauliWord({0: Y})
    assert np.isclose(ps[pw], -1.5j, atol=1e-08)
    assert np.allclose(_ps_matrix_s2(ps, 1), qp.matrix(op), atol=1e-08)

def test_pauli_sentence_sum_s2_6():
    """Lines 649-652: Sum dispatch accumulates PauliSentences of all terms."""
    op = qp.PauliX(0) + 2.0 * qp.PauliZ(0) + qp.PauliY(0) @ qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = {PauliWord({0: X}): 1.0, PauliWord({0: Z}): 2.0, PauliWord({0: Y, 1: Z}): 1.0}
    assert set(ps.keys()) == set(expected.keys())
    for pw, coeff in expected.items():
        assert np.isclose(ps[pw], coeff, atol=1e-08)
    assert np.allclose(_ps_matrix_s2(ps, 2), qp.matrix(op), atol=1e-08)

def test_pauli_sentence_sum_with_identity_and_duplicates_s2_7():
    """Sum dispatch merges duplicate Pauli words and handles identity terms."""
    op = qp.PauliX(0) + qp.PauliX(0) + qp.Identity(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 2.0, atol=1e-08)
    assert np.isclose(ps[PauliWord({0: I})], 1.0, atol=1e-08)
    assert np.allclose(_ps_matrix_s2(ps, 1), qp.matrix(op), atol=1e-08)

def test_pauli_sentence_sum_nested_sprod_s2_8():
    """Sum dispatch recurses into SProd terms."""
    op = qp.PauliX(0) + 3.0 * (qp.PauliZ(0) @ qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 1.0, atol=1e-08)
    assert np.isclose(ps[PauliWord({0: Z, 1: Z})], 3.0, atol=1e-08)
    assert np.allclose(_ps_matrix_s2(ps, 2), qp.matrix(op), atol=1e-08)

def test_pauli_sentence_invalid_linear_combination_raises_s2_9():
    """Non-Pauli LinearCombination raises ValueError."""
    op = qp.Hadamard(0) + qp.PauliX(0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        pauli_sentence(op)

def test_is_pauli_sentence_consistency_s2_10():
    """is_pauli_sentence agrees with pauli_sentence conversion success."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.s_prod(2.0, qp.PauliZ(1))) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliY(1)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _ps_matrix_s3(ps, n):
    """Dense matrix of a PauliSentence on n qubits (wires 0..n-1)."""
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for pw, coeff in ps.items():
        ops = []
        for w in range(n):
            p = pw.get(w, I)
            ops.append({'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}[p](w))
        op = qp.prod(*ops) if len(ops) > 1 else ops[0]
        mat += coeff * qp.matrix(op)
    return mat

def test_pauli_decompose_sparse_returns_linear_combination_s3_1():
    """Line 536: sparse input with pauli=False returns a LinearCombination."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.ops.LinearCombination)
    assert np.allclose(qp.matrix(res), H.toarray(), atol=1e-08)
    assert len(res) == 1
    assert np.isclose(res.coeffs[0], 1.0)

def test_pauli_decompose_sparse_hide_identity_s3_2():
    """Sparse decomposition with hide_identity drops the identity term."""
    H = sps.csr_matrix(np.array([[2.0, 0.0], [0.0, 0.0]], dtype=complex))
    ps = pauli_decompose(H, hide_identity=True, pauli=True)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0)
    assert np.allclose(_ps_matrix_s3(ps, 1), H.toarray(), atol=1e-08)

def test_pauli_decompose_sparse_wire_order_s3_3():
    """Sparse decomposition respects a custom wire_order."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    ps = pauli_decompose(H, wire_order=['a'], pauli=True)
    assert PauliWord({'a': Z}) in ps
    assert np.isclose(ps[PauliWord({'a': Z})], 1.0)

def test_pauli_decompose_sparse_non_hermitian_raises_s3_4():
    """Sparse non-Hermitian matrix raises ValueError when check_hermitian=True."""
    H = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_pauli_decompose_sparse_non_hermitian_allowed_s3_5():
    """Sparse non-Hermitian matrix is accepted when check_hermitian=False."""
    H = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    ps = pauli_decompose(H, check_hermitian=False, pauli=True)
    assert np.allclose(_ps_matrix_s3(ps, 1), H.toarray(), atol=1e-08)

def test_generalized_pauli_decompose_sparse_direct_s3_6():
    """Direct call to _generalized_pauli_decompose_sparse returns coeffs and terms."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert np.allclose(coeffs, [1.0])
    assert terms == [[('Z', 0)]]

def test_generalized_pauli_decompose_sparse_operator_terms_s3_7():
    """_generalized_pauli_decompose_sparse with pauli=False returns operator tensors."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(H, pauli=False)
    assert np.allclose(coeffs, [1.0])
    assert len(terms) == 1
    assert np.allclose(qp.matrix(terms[0]), qp.matrix(qp.PauliZ(0)), atol=1e-08)

def test_generalized_pauli_decompose_sparse_wire_order_s3_8():
    """_generalized_pauli_decompose_sparse respects wire_order."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(H, wire_order=['q0'], pauli=True)
    assert terms == [[('Z', 'q0')]]
    assert np.allclose(coeffs, [1.0])

def test_generalized_pauli_decompose_sparse_empty_raises_s3_9():
    """_generalized_pauli_decompose_sparse raises on empty matrix."""
    H = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty'):
        _generalized_pauli_decompose_sparse(H)

def test_generalized_pauli_decompose_sparse_non_square_raises_s3_10():
    """_generalized_pauli_decompose_sparse raises on non-square without padding."""
    H = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(H, padding=False)

def test_pauli_sentence_sprod_s3_11():
    """Lines 633-636: pauli_sentence on SProd scales the PauliSentence coefficients."""
    op = qp.s_prod(2.5, qp.PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert np.isclose(ps[PauliWord({0: X})], 2.5)
    assert np.allclose(_ps_matrix_s3(ps, 1), 2.5 * qp.matrix(qp.PauliX(0)), atol=1e-08)

def test_pauli_sentence_sprod_complex_scalar_s3_12():
    """SProd with complex scalar scales coefficients correctly."""
    op = qp.s_prod(1.0 + 2j, qp.PauliZ(0))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: Z})], 1.0 + 2j)
    assert np.allclose(_ps_matrix_s3(ps, 1), (1.0 + 2j) * qp.matrix(qp.PauliZ(0)), atol=1e-08)

def test_pauli_sentence_sprod_of_prod_s3_13():
    """SProd wrapping a Prod of Paulis scales all terms."""
    op = qp.s_prod(3.0, qp.prod(qp.PauliX(0), qp.PauliZ(1)))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Z})], 3.0)
    assert np.allclose(_ps_matrix_s3(ps, 2), 3.0 * qp.matrix(qp.prod(qp.PauliX(0), qp.PauliZ(1))), atol=1e-08)

def test_pauli_sentence_sprod_zero_scalar_s3_14():
    """SProd with zero scalar yields zero coefficients."""
    op = qp.s_prod(0.0, qp.PauliY(0))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: Y})], 0.0)

def test_pauli_sentence_sprod_identity_s3_15():
    """SProd of Identity scales the identity term."""
    op = qp.s_prod(4.0, qp.Identity(0))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: I})], 4.0)
    assert np.allclose(_ps_matrix_s3(ps, 1), 4.0 * np.eye(2), atol=1e-08)

def test_pauli_sentence_sprod_negative_scalar_s3_16():
    """SProd with negative scalar flips sign."""
    op = qp.s_prod(-1.5, qp.PauliX(0))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], -1.5)

def test_pauli_sentence_sprod_does_not_mutate_base_s3_17():
    """Scaling via SProd does not mutate the underlying PauliSentence."""
    base = qp.PauliX(0)
    op = qp.s_prod(2.0, base)
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
    ps_base = pauli_sentence(base)
    assert np.isclose(ps_base[PauliWord({0: X})], 1.0)

def test_pauli_sentence_sprod_multi_term_sum_s3_18():
    """SProd of a Sum of Paulis scales each term."""
    op = qp.s_prod(2.0, qp.PauliX(0) + qp.PauliZ(0))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X})], 2.0)
    assert np.isclose(ps[PauliWord({0: Z})], 2.0)
    assert np.allclose(_ps_matrix_s3(ps, 1), 2.0 * (qp.matrix(qp.PauliX(0)) + qp.matrix(qp.PauliZ(0))), atol=1e-08)

def test_pauli_sentence_sprod_nested_s3_19():
    """Nested SProd scales coefficients multiplicatively."""
    op = qp.s_prod(2.0, qp.s_prod(3.0, qp.PauliY(0)))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: Y})], 6.0)

def test_pauli_sentence_sprod_two_qubit_s3_20():
    """SProd on a two-qubit Pauli word scales correctly."""
    op = qp.s_prod(0.5, qp.prod(qp.PauliX(0), qp.PauliY(1)))
    ps = pauli_sentence(op)
    assert np.isclose(ps[PauliWord({0: X, 1: Y})], 0.5)
    assert np.allclose(_ps_matrix_s3(ps, 2), 0.5 * qp.matrix(qp.prod(qp.PauliX(0), qp.PauliY(1))), atol=1e-08)

def test_pauli_sentence_sprod_returns_pauli_sentence_type_s3_21():
    """pauli_sentence on SProd returns a PauliSentence instance."""
    op = qp.s_prod(1.0, qp.PauliZ(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert is_pauli_sentence(op)
