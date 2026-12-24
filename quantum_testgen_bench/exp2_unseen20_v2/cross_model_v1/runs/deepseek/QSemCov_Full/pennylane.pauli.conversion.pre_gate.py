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

# === Segment 4 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix(word):
    """Explicit 2**n x 2**n matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _random_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_unitary(d, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_check_hermitian_sparse_getH_branch_complex_s4_1():
    """Exercise the `H.getH()` branch with a non-degenerate complex Hermitian sparse matrix."""
    d = 4
    H = _random_hermitian(d, seed=11)
    assert np.max(np.abs(H.imag)) > 0.001
    H_sp = sps.csr_matrix(H)
    assert hasattr(H_sp, 'getH')
    assert _check_hermitian_sparse(H_sp) is None

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_branch_s4_2():
    """Exercise the `H.transpose().conjugate()` fallback branch (object without getH)."""

    class _NoGetH:
        """Minimal sparse-like wrapper exposing transpose/conjugate but no getH."""

        def __init__(self, mat):
            self._m = mat

        def transpose(self):
            return _NoGetH(self._m.transpose())

        def conjugate(self):
            return _NoGetH(self._m.conjugate())

        def __sub__(self, other):
            return _NoGetH(self._m - other._m)

        def eliminate_zeros(self):
            pass

        @property
        def nnz(self):
            return int(np.count_nonzero(self._m))

        @property
        def data(self):
            return self._m[self._m != 0]
    d = 4
    H = _random_hermitian(d, seed=13)
    assert np.max(np.abs(H.imag)) > 0.001
    wrapper = _NoGetH(H)
    assert not hasattr(wrapper, 'getH')
    assert _check_hermitian_sparse(wrapper) is None

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_branch_nonhermitian_s4_3():
    """The fallback branch must detect a genuinely non-Hermitian complex matrix."""

    class _NoGetH:

        def __init__(self, mat):
            self._m = mat

        def transpose(self):
            return _NoGetH(self._m.transpose())

        def conjugate(self):
            return _NoGetH(self._m.conjugate())

        def __sub__(self, other):
            return _NoGetH(self._m - other._m)

        def eliminate_zeros(self):
            pass

        @property
        def nnz(self):
            return int(np.count_nonzero(self._m))

        @property
        def data(self):
            return self._m[self._m != 0]
    rng = np.random.default_rng(17)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wrapper = _NoGetH(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapper)

def test_qsc_r1_check_hermitian_sparse_getH_branch_nonhermitian_s4_4():
    """The getH branch must also detect non-Hermiticity with complex entries."""
    rng = np.random.default_rng(19)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A_sp = sps.csr_matrix(A)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(A_sp)

def test_qsc_r1_validate_and_normalize_inputs_ok_s4_5():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8))
    assert n == 3
    assert list(wires) == [0, 1, 2]

def test_qsc_r1_validate_and_normalize_inputs_custom_wire_order_s4_6():
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert n == 2
    assert list(wires) == ['a', 'b']

def test_qsc_r1_validate_and_normalize_inputs_errors_s4_7():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[0, 1])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_matrix_shape_ok_and_errors_s4_8():
    assert _validate_sparse_matrix_shape((4, 4)) is None
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_generalized_decompose_dense_complex_hermitian_s4_9():
    """Reconstruct a complex Hermitian matrix exactly from its Pauli coefficients."""
    d = 4
    H = _random_hermitian(d, seed=23)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_dense_nonhermitian_complex_s4_10():
    """Non-Hermitian complex matrix: coefficients must carry imaginary parts."""
    rng = np.random.default_rng(29)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_decompose_padding_rectangular_s4_11():
    rng = np.random.default_rng(31)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    coeffs, obs = _generalized_pauli_decompose(A, padding=True, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = A
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_sparse_matches_dense_s4_12():
    d = 4
    H = _random_hermitian(d, seed=37)
    H_sp = sps.csr_matrix(H)
    c_dense, o_dense = _generalized_pauli_decompose(H, pauli=True)
    c_sparse, o_sparse = _generalized_pauli_decompose_sparse(H_sp, pauli=True)
    dense_map = {''.join((o for o, _ in t)): c for c, t in zip(c_dense, o_dense)}
    sparse_map = {''.join((o for o, _ in t)): c for c, t in zip(c_sparse, o_sparse)}
    all_words = set(dense_map) | set(sparse_map)
    for w in all_words:
        np.testing.assert_allclose(dense_map.get(w, 0.0), sparse_map.get(w, 0.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_decompose_sparse_nonhermitian_complex_s4_13():
    rng = np.random.default_rng(41)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A_sp = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(A_sp, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_generalized_decompose_sparse_padding_s4_14():
    rng = np.random.default_rng(43)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    A_sp = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(A_sp, padding=True, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = A
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_dense_hermitian_exact_s4_15():
    d = 4
    H = _random_hermitian(d, seed=47)
    ham = pauli_decompose(H)
    mat = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_hermitian_exact_s4_16():
    d = 4
    H = _random_hermitian(d, seed=53)
    H_sp = sps.csr_matrix(H)
    ham = pauli_decompose(H_sp)
    mat = qp.matrix(ham, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_pauli_sentence_output_s4_17():
    d = 2
    H = np.array([[0.3, 0.2 - 0.4j], [0.2 + 0.4j, -0.7]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = qp.matrix(ps, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_nonhermitian_raises_s4_18():
    rng = np.random.default_rng(59)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_r1_pauli_decompose_nonhermitian_sparse_raises_s4_19():
    rng = np.random.default_rng(61)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A))

def test_qsc_r1_pauli_decompose_check_hermitian_false_allows_nonhermitian_s4_20():
    rng = np.random.default_rng(67)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ham = pauli_decompose(A, check_hermitian=False)
    mat = qp.matrix(ham, wire_order=[0])
    np.testing.assert_allclose(mat, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_wire_order_s4_21():
    d = 4
    H = _random_hermitian(d, seed=71)
    ham = pauli_decompose(H, wire_order=['a', 'b'])
    mat = qp.matrix(ham, wire_order=['a', 'b'])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_pauli_word_s4_22():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_identity_roundtrip_s4_23():
    ps = pauli_sentence(PauliSentence({PauliWord({0: Z}): 0.5}))
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: Z})] == 0.5

def test_qsc_r1_pauli_sentence_from_ops_s4_24():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    mat = qp.matrix(ps, wire_order=[0, 1])
    np.testing.assert_allclose(mat, _pauli_matrix('XY'), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_sprod_s4_25():
    op = 0.5 * qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: Z})] == pytest.approx(0.5)

def test_qsc_r1_pauli_sentence_from_sum_s4_26():
    op = qp.PauliX(0) + 0.3 * qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X})] == pytest.approx(1.0)
    assert ps[PauliWord({0: Z})] == pytest.approx(0.3)

def test_qsc_r1_pauli_sentence_from_linear_combination_s4_27():
    lc = qp.ops.LinearCombination([0.5, 0.25], [qp.PauliX(0), qp.PauliZ(0)])
    ps = pauli_sentence(lc)
    assert ps[PauliWord({0: X})] == pytest.approx(0.5)
    assert ps[PauliWord({0: Z})] == pytest.approx(0.25)

def test_qsc_r1_pauli_sentence_invalid_raises_s4_28():
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(lc)

def test_qsc_r1_is_pauli_sentence_true_false_s4_29():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliZ(0) + qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RX(0.3, wires=0)) is False

def test_qsc_r1_roundtrip_matrix_pauli_sentence_matrix_s4_30():
    d = 4
    H = _random_hermitian(d, seed=79)
    ps = pauli_decompose(H, pauli=True)
    mat = qp.matrix(ps, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)
    ps2 = pauli_sentence(ps)
    mat2 = qp.matrix(ps2, wire_order=[0, 1])
    np.testing.assert_allclose(mat2, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_unitary_covariance_s4_31():
    d = 4
    H = _random_hermitian(d, seed=83)
    V = _random_unitary(d, seed=89)
    H2 = V @ H @ V.conj().T
    ham1 = pauli_decompose(H)
    ham2 = pauli_decompose(H2)
    m1 = qp.matrix(ham1, wire_order=[0, 1])
    m2 = qp.matrix(ham2, wire_order=[0, 1])
    np.testing.assert_allclose(m2, V @ m1 @ V.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_odd_y_pauli_string_decomposition_s4_32():
    """A Pauli word with an odd number of Y factors must decompose with exact phase."""
    word = 'IY'
    M = _pauli_matrix(word)
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True)
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        w = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(w)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)
    found = False
    for c, term in zip(coeffs, obs):
        w = ''.join((o for o, _ in term))
        if w == word:
            np.testing.assert_allclose(c, 1.0, rtol=1e-06, atol=1e-07)
            found = True
    assert found

def test_qsc_r1_odd_y_pauli_string_sparse_decomposition_s4_33():
    word = 'XYX'
    M = _pauli_matrix(word)
    M_sp = sps.csr_matrix(M)
    coeffs, obs = _generalized_pauli_decompose_sparse(M_sp, pauli=True)
    recon = np.zeros((8, 8), dtype=complex)
    for c, term in zip(coeffs, obs):
        w = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(w)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)
    found = False
    for c, term in zip(coeffs, obs):
        w = ''.join((o for o, _ in term))
        if w == word:
            np.testing.assert_allclose(c, 1.0, rtol=1e-06, atol=1e-07)
            found = True
    assert found

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_hermitian_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return A + A.conj().T

def _random_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)
_PAULI_MATS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _pauli_matrix_s5(word):
    """Build the dense matrix for a PauliWord (dict wire->char)."""
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, _PAULI_MATS[word[w]])
    return out

def _ps_to_matrix(ps, num_qubits):
    """Convert a PauliSentence to a dense matrix on num_qubits wires."""
    dim = 2 ** num_qubits
    out = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        full = {w: 'I' for w in range(num_qubits)}
        for w, c in pw.items():
            full[w] = c
        out += coeff * _pauli_matrix_s5(full)
    return out

def _ps_to_matrix_wire_order(ps, wire_order):
    """Convert a PauliSentence to a dense matrix in the given wire order."""
    dim = 2 ** len(wire_order)
    out = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        full = {w: 'I' for w in wire_order}
        for w, c in pw.items():
            full[w] = c
        term = np.array([[1.0 + 0j]])
        for w in wire_order:
            term = np.kron(term, _PAULI_MATS[full[w]])
        out += coeff * term
    return out

def test_qsc_r2_pauli_decompose_line536_rectangular_check_hermitian_s5_1():
    """Line 536: shape != (N, N) when check_hermitian=True."""
    H = np.ones((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_line536_non_power_of_two_s5_2():
    """Line 536: non-power-of-two square matrix with check_hermitian=True."""
    H = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_sparse_padding_rectangular_line310_s5_3():
    """Line 310: sparse padding with rectangular matrix (max_dim > 0)."""
    data = np.array([1.0, 2.0, 3.0], dtype=complex)
    rows = np.array([0, 1, 0])
    cols = np.array([0, 1, 3])
    M = sps.coo_matrix((data, (rows, cols)), shape=(2, 4))
    coeffs, obs = _generalized_pauli_decompose_sparse(M, padding=True, pauli=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :4] = M.toarray()
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    reconstructed = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_empty_coeffs_line371_s5_4():
    """Line 371: sparse decomposition where all coefficients cancel to zero."""
    zero = sps.coo_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(zero, pauli=True)
    assert coeffs.shape == (0,)
    assert obs == []
    assert coeffs.dtype == complex

def test_qsc_r2_sparse_zero_matrix_pauli_decompose_s5_5():
    """Zero sparse matrix through public pauli_decompose."""
    zero = sps.coo_matrix((4, 4), dtype=complex)
    res = pauli_decompose(zero, pauli=True)
    assert isinstance(res, PauliSentence)
    assert len(res) == 0

def test_qsc_r2_sprod_pauli_sentence_lines633_636_s5_6():
    """Lines 633-636: SProd dispatch in _pauli_sentence."""
    op = 2.5 * qp.PauliX(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 2.5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sprod_complex_scalar_pauli_sentence_s5_7():
    """Lines 633-636: SProd with complex scalar and multi-term base."""
    base = qp.PauliX(0) + qp.PauliZ(0)
    op = (1.5 + 0.5j) * base
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 2
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.5 + 0.5j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.5 + 0.5j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sprod_pauli_sentence_multi_qubit_s5_8():
    """Lines 633-636: SProd wrapping a multi-qubit Prod."""
    op = 3.0 * (qp.PauliX(0) @ qp.PauliY(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X, 1: Y})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 3.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sprod_pauli_sentence_identity_s5_9():
    """Lines 633-636: SProd wrapping Identity."""
    op = 4.0 * qp.Identity(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 4.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dense_vs_sparse_decomposition_consistency_s5_10():
    """[O4] Dense and sparse Pauli decompositions must agree on the same matrix."""
    H = _random_hermitian_s5(4, seed=7)
    H_sparse = sps.csr_matrix(H)
    ps_dense = pauli_decompose(H, pauli=True)
    ps_sparse = pauli_decompose(H_sparse, pauli=True)
    M_dense = _ps_to_matrix(ps_dense, 2)
    M_sparse = _ps_to_matrix(ps_sparse, 2)
    np.testing.assert_allclose(M_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_sparse, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_dense, M_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dense_vs_sparse_hamiltonian_consistency_s5_11():
    """[O4] Dense and sparse Hamiltonian outputs agree."""
    H = _random_hermitian_s5(4, seed=11)
    H_sparse = sps.csr_matrix(H)
    ham_dense = pauli_decompose(H, pauli=False)
    ham_sparse = pauli_decompose(H_sparse, pauli=False)
    M_dense = qp.matrix(ham_dense)
    M_sparse = qp.matrix(ham_sparse)
    np.testing.assert_allclose(M_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_sparse, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_roundtrip_identity_s5_12():
    """[O3] Decompose then reconstruct a complex Hermitian matrix."""
    H = _random_hermitian_s5(8, seed=13)
    ps = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(ps, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_wire_order_s5_13():
    """wire_order should relabel the Pauli words."""
    H = _random_hermitian_s5(4, seed=19)
    ps = pauli_decompose(H, pauli=True, wire_order=[2, 0])
    M = _ps_to_matrix_wire_order(ps, [2, 0])
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s5_14():
    """Non-Hermitian matrix with check_hermitian=True raises ValueError."""
    H = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_non_hermitian_allowed_s5_15():
    """check_hermitian=False allows non-Hermitian decomposition."""
    H = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_non_hermitian_raises_s5_16():
    """Sparse non-Hermitian matrix raises ValueError."""
    H = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_validate_inputs_errors_s5_17():
    """Validation helper error contracts."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r2_validate_sparse_shape_errors_s5_18():
    """Sparse shape validation error contracts."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_check_hermitian_sparse_ok_and_fail_s5_19():
    """_check_hermitian_sparse passes for Hermitian and fails otherwise."""
    H = _random_hermitian_s5(4, seed=23)
    _check_hermitian_sparse(sps.csr_matrix(H))
    bad = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(bad)

def test_qsc_r2_pauli_sentence_dispatch_types_s5_20():
    """pauli_sentence handles PauliWord, PauliSentence, PauliX/Y/Z, Identity, Prod, Sum."""
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0
    ps_in = PauliSentence({pw: 2.0})
    assert pauli_sentence(ps_in) is ps_in
    for op, char in [(qp.PauliX(0), X), (qp.PauliY(0), Y), (qp.PauliZ(0), Z)]:
        ps = pauli_sentence(op)
        assert PauliWord({0: char}) in ps
        np.testing.assert_allclose(ps[PauliWord({0: char})], 1.0)
    ps = pauli_sentence(qp.Identity(0))
    assert PauliWord({}) in ps
    prod = qp.PauliX(0) @ qp.PauliZ(1)
    ps = pauli_sentence(prod)
    assert PauliWord({0: X, 1: Z}) in ps
    s = qp.PauliX(0) + qp.PauliZ(0)
    ps = pauli_sentence(s)
    assert PauliWord({0: X}) in ps
    assert PauliWord({0: Z}) in ps

def test_qsc_r2_pauli_sentence_invalid_raises_s5_21():
    """Non-Pauli LinearCombination raises ValueError."""
    lc = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='Pauli operators only'):
        pauli_sentence(lc)

def test_qsc_r2_is_pauli_sentence_s5_22():
    """is_pauli_sentence returns True for Pauli ops and False for non-Pauli."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(0)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_r2_generalized_decompose_pauli_flag_s5_23():
    """_generalized_pauli_decompose with pauli=True returns raw tuples."""
    H = _random_hermitian_s5(4, seed=29)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    assert isinstance(coeffs, np.ndarray)
    assert isinstance(obs, list)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generalized_decompose_sparse_pauli_flag_s5_24():
    """_generalized_pauli_decompose_sparse with pauli=True returns raw tuples."""
    H = _random_hermitian_s5(4, seed=31)
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse, pauli=True)
    assert isinstance(coeffs, np.ndarray)
    assert isinstance(obs, list)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_single_pauli_terms_s5_25():
    """Decompose known Pauli matrices and verify exact coefficients."""
    ps = pauli_decompose(qp.matrix(qp.PauliX(0)), pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    ps = pauli_decompose(qp.matrix(qp.PauliY(0)), pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: Y})], 1.0, rtol=1e-06, atol=1e-07)
    ps = pauli_decompose(qp.matrix(qp.PauliZ(0)), pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 1.0, rtol=1e-06, atol=1e-07)
    M = qp.matrix(qp.PauliX(0) @ qp.PauliZ(1))
    ps = pauli_decompose(M, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_odd_y_terms_s5_26():
    """[I6] Pauli strings with odd number of Y factors."""
    M = qp.matrix(qp.Identity(0) @ qp.PauliY(1))
    ps = pauli_decompose(M, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: Y})], 1.0, rtol=1e-06, atol=1e-07)
    M = qp.matrix(qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliX(2))
    ps = pauli_decompose(M, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Y, 2: X})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_complex_hermitian_3qubit_s5_27():
    """[I2] Complex Hermitian 3-qubit matrix round-trip."""
    H = _random_hermitian_s5(8, seed=37)
    ps = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(ps, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)
    for coeff in ps.values():
        np.testing.assert_allclose(np.imag(coeff), 0.0, atol=1e-07)

def test_qsc_r2_sparse_decompose_complex_hermitian_3qubit_s5_28():
    """[I2] Sparse complex Hermitian 3-qubit matrix round-trip."""
    H = _random_hermitian_s5(8, seed=41)
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True)
    M = _ps_to_matrix(ps, 3)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_hamiltonian_type_s5_29():
    """pauli=False returns a Hamiltonian whose matrix matches input."""
    H = _random_hermitian_s5(4, seed=43)
    ham = pauli_decompose(H, pauli=False)
    assert isinstance(ham, qp.Hamiltonian)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dense_padding_rectangular_s5_30():
    """Dense rectangular matrix with padding=True."""
    M = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, padding=True, pauli=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :4] = M
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    reconstructed = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_linearity_s5_31():
    """[O4] Decomposition is linear."""
    A = _random_hermitian_s5(4, seed=47)
    B = _random_hermitian_s5(4, seed=53)
    a, b = (1.5, -0.7)
    ps_A = pauli_decompose(A, pauli=True)
    ps_B = pauli_decompose(B, pauli=True)
    ps_AB = pauli_decompose(a * A + b * B, pauli=True)
    M_AB = _ps_to_matrix(ps_AB, 2)
    M_expected = a * _ps_to_matrix(ps_A, 2) + b * _ps_to_matrix(ps_B, 2)
    np.testing.assert_allclose(M_AB, M_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_adjoint_equivariance_s5_32():
    """[O3] For Hermitian H, decomposition coefficients are real."""
    H = _random_hermitian_s5(4, seed=59)
    ps = pauli_decompose(H, pauli=True)
    for coeff in ps.values():
        np.testing.assert_allclose(np.imag(coeff), 0.0, atol=1e-07)

def test_qsc_r2_sparse_decompose_linearity_s5_33():
    """[O4] Sparse decomposition is linear."""
    A = _random_hermitian_s5(4, seed=61)
    B = _random_hermitian_s5(4, seed=67)
    a, b = (0.8, 1.2)
    ps_A = pauli_decompose(sps.csr_matrix(A), pauli=True)
    ps_B = pauli_decompose(sps.csr_matrix(B), pauli=True)
    ps_AB = pauli_decompose(sps.csr_matrix(a * A + b * B), pauli=True)
    M_AB = _ps_to_matrix(ps_AB, 2)
    M_expected = a * _ps_to_matrix(ps_A, 2) + b * _ps_to_matrix(ps_B, 2)
    np.testing.assert_allclose(M_AB, M_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_sum_dispatch_s5_34():
    """Sum dispatch in _pauli_sentence accumulates terms correctly."""
    s = qp.PauliX(0) + 2.0 * qp.PauliZ(0) + qp.PauliY(1)
    ps = pauli_sentence(s)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({1: Y})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_prod_dispatch_s5_35():
    """Prod dispatch in _pauli_sentence multiplies Pauli words."""
    prod = qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2)
    ps = pauli_sentence(prod)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    pw = PauliWord({0: X, 1: Y, 2: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_sprod_of_sum_s5_36():
    """SProd of Sum: scalar distributes over all terms."""
    op = 2.0 * (qp.PauliX(0) + qp.PauliZ(0))
    ps = pauli_sentence(op)
    assert len(ps) == 2
    np.testing.assert_allclose(ps[PauliWord({0: X})], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z})], 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_sprod_of_prod_s5_37():
    """SProd of Prod: scalar multiplies the single Pauli word."""
    op = -1.5 * (qp.PauliX(0) @ qp.PauliZ(1))
    ps = pauli_sentence(op)
    assert len(ps) == 1
    pw = PauliWord({0: X, 1: Z})
    assert pw in ps
    np.testing.assert_allclose(ps[pw], -1.5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_density_matrix_s5_38():
    """[I2] Decompose a complex mixed density matrix."""
    rho = _random_density(4, seed=71)
    ps = pauli_decompose(rho, pauli=True)
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, rho, rtol=1e-06, atol=1e-07)
    id_word = PauliWord({0: I, 1: I})
    np.testing.assert_allclose(ps[id_word], 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_density_matrix_s5_39():
    """[I2] Sparse decomposition of a complex mixed density matrix."""
    rho = _random_density(4, seed=73)
    ps = pauli_decompose(sps.csr_matrix(rho), pauli=True)
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, rho, rtol=1e-06, atol=1e-07)
    id_word = PauliWord({0: I, 1: I})
    np.testing.assert_allclose(ps[id_word], 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_hermitian_check_abstract_skip_s5_40():
    """check_hermitian=True with non-abstract matrix still validates."""
    H = np.array([[1.0, 1.0 + 1e-10j], [1.0 - 1e-10j, 1.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=True)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_hermitian_tolerance_s5_41():
    """Sparse Hermitian check tolerates tiny asymmetry."""
    H = np.array([[1.0, 1.0 + 1e-10j], [1.0 - 1e-10j, 1.0]], dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True, check_hermitian=True)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_2qubit_entangled_hamiltonian_s5_42():
    """[I1] Decompose a Hamiltonian built from an entangled state projector."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    H = np.outer(psi, psi.conj())
    ps = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: I})], 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_2qubit_entangled_hamiltonian_s5_43():
    """[I1] Sparse decomposition of an entangled state projector."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    H = np.outer(psi, psi.conj())
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M = _ps_to_matrix(ps, 2)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: I})], 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_3qubit_odd_y_s5_44():
    """[I6] 3-qubit Pauli string with odd Y count via sparse and dense."""
    M = qp.matrix(qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2))
    ps_dense = pauli_decompose(M, pauli=True)
    ps_sparse = pauli_decompose(sps.csr_matrix(M), pauli=True)
    pw = PauliWord({0: X, 1: Y, 2: Z})
    np.testing.assert_allclose(ps_dense[pw], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps_sparse[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_4qubit_complex_hermitian_s5_45():
    """4-qubit complex Hermitian matrix round-trip (d=16)."""
    H = _random_hermitian_s5(16, seed=79)
    ps = pauli_decompose(H, pauli=True)
    M = _ps_to_matrix(ps, 4)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_4qubit_complex_hermitian_s5_46():
    """4-qubit sparse complex Hermitian matrix round-trip (d=16)."""
    H = _random_hermitian_s5(16, seed=83)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M = _ps_to_matrix(ps, 4)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_linear_combination_pauli_only_s5_47():
    """LinearCombination of Pauli words dispatches correctly."""
    lc = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(lc)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(ps[PauliWord({0: X})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({1: Z})], 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_sentence_linear_combination_non_pauli_raises_s5_48():
    """LinearCombination with non-Pauli op raises ValueError."""
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='Pauli operators only'):
        pauli_sentence(lc)

def test_qsc_r2_pauli_decompose_zero_sparse_s5_49():
    """Sparse zero matrix decomposes to empty PauliSentence."""
    H = sps.coo_matrix((4, 4), dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 0

def test_qsc_r2_sparse_padding_1x1_s5_50():
    """Sparse 1x1 matrix with padding=True -> target_dim = 1."""
    M = sps.coo_matrix(np.array([[2.0 + 1j]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(M, padding=True, pauli=True)
    assert len(coeffs) == 1
    np.testing.assert_allclose(coeffs[0], 2.0 + 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_1x1_s5_51():
    """1x1 sparse matrix through public pauli_decompose."""
    M = sps.coo_matrix(np.array([[3.0]], dtype=complex))
    ps = pauli_decompose(M, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({})], 3.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_2qubit_non_commuting_terms_s5_52():
    """[I5] Decompose a non-commuting Hamiltonian and verify exact coefficients."""
    H = qp.matrix(qp.PauliX(0) + 0.5 * qp.PauliZ(0) + qp.PauliY(1))
    ps = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: I})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z, 1: I})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: Y})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_2qubit_non_commuting_terms_s5_53():
    """[I5] Sparse decomposition of a non-commuting Hamiltonian."""
    H = qp.matrix(qp.PauliX(0) + 0.5 * qp.PauliZ(0) + qp.PauliY(1))
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: I})], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: Z, 1: I})], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps[PauliWord({0: I, 1: Y})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_qubit_asymmetric_s5_54():
    """[I5] Qubit-asymmetric 2-qubit operator round-trip."""
    M = qp.matrix(qp.PauliX(0) @ qp.PauliZ(1))
    ps = pauli_decompose(M, pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Z})], 1.0, rtol=1e-06, atol=1e-07)
    M_swap = qp.matrix(qp.PauliZ(0) @ qp.PauliX(1))
    ps_swap = pauli_decompose(M_swap, pauli=True)
    assert PauliWord({0: Z, 1: X}) in ps_swap
    assert PauliWord({0: X, 1: Z}) not in ps_swap

def test_qsc_r2_sparse_pauli_decompose_qubit_asymmetric_s5_55():
    """[I5] Sparse qubit-asymmetric 2-qubit operator round-trip."""
    M = qp.matrix(qp.PauliX(0) @ qp.PauliZ(1))
    ps = pauli_decompose(sps.csr_matrix(M), pauli=True)
    assert len(ps) == 1
    np.testing.assert_allclose(ps[PauliWord({0: X, 1: Z})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_wire_order_3qubit_s5_56():
    """wire_order relabeling on 3-qubit matrix."""
    H = _random_hermitian_s5(8, seed=107)
    wire_order = [5, 2, 7]
    ps = pauli_decompose(H, pauli=True, wire_order=wire_order)
    M = _ps_to_matrix_wire_order(ps, wire_order)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_wire_order_3qubit_s5_57():
    """Sparse wire_order relabeling on 3-qubit matrix."""
    H = _random_hermitian_s5(8, seed=109)
    wire_order = [5, 2, 7]
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True, wire_order=wire_order)
    M = _ps_to_matrix_wire_order(ps, wire_order)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_hermitian_check_skipped_s5_58():
    """check_hermitian=False skips Hermitian validation for non-Hermitian."""
    H = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_hermitian_check_skipped_s5_59():
    """Sparse check_hermitian=False skips Hermitian validation."""
    H = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True, check_hermitian=False)
    M = _ps_to_matrix(ps, 1)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_hamiltonian_non_hermitian_skipped_s5_60():
    """Hamiltonian output with check_hermitian=False preserves complex coeffs."""
    H = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    ham = pauli_decompose(H, pauli=False, check_hermitian=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_hamiltonian_non_hermitian_skipped_s5_61():
    """Sparse Hamiltonian output with check_hermitian=False preserves complex coeffs."""
    H = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    ham = pauli_decompose(sps.csr_matrix(H), pauli=False, check_hermitian=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_4qubit_wire_order_s5_62():
    """wire_order relabeling on 4-qubit matrix."""
    H = _random_hermitian_s5(16, seed=151)
    wire_order = [3, 1, 0, 2]
    ps = pauli_decompose(H, pauli=True, wire_order=wire_order)
    M = _ps_to_matrix_wire_order(ps, wire_order)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_4qubit_wire_order_s5_63():
    """Sparse wire_order relabeling on 4-qubit matrix."""
    H = _random_hermitian_s5(16, seed=157)
    wire_order = [3, 1, 0, 2]
    ps = pauli_decompose(sps.csr_matrix(H), pauli=True, wire_order=wire_order)
    M = _ps_to_matrix_wire_order(ps, wire_order)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_4qubit_odd_y_s5_64():
    """[I6] 4-qubit Pauli string with odd Y count."""
    M = qp.matrix(qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2) @ qp.PauliY(3))
    ps = pauli_decompose(M, pauli=True)
    pw = PauliWord({0: X, 1: Y, 2: Z, 3: Y})
    assert len(ps) == 1
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_4qubit_odd_y_s5_65():
    """[I6] Sparse 4-qubit Pauli string with odd Y count."""
    M = qp.matrix(qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2) @ qp.PauliY(3))
    ps = pauli_decompose(sps.csr_matrix(M), pauli=True)
    pw = PauliWord({0: X, 1: Y, 2: Z, 3: Y})
    assert len(ps) == 1
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_4qubit_even_y_s5_66():
    """[I6] 4-qubit Pauli string with even Y count."""
    M = qp.matrix(qp.PauliY(0) @ qp.PauliY(1) @ qp.PauliX(2) @ qp.PauliZ(3))
    ps = pauli_decompose(M, pauli=True)
    pw = PauliWord({0: Y, 1: Y, 2: X, 3: Z})
    assert len(ps) == 1
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_4qubit_even_y_s5_67():
    """[I6] Sparse 4-qubit Pauli string with even Y count."""
    M = qp.matrix(qp.PauliY(0) @ qp.PauliY(1) @ qp.PauliX(2) @ qp.PauliZ(3))
    ps = pauli_decompose(sps.csr_matrix(M), pauli=True)
    pw = PauliWord({0: Y, 1: Y, 2: X, 3: Z})
    assert len(ps) == 1
    np.testing.assert_allclose(ps[pw], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_4qubit_hamiltonian_s5_68():
    """4-qubit Hamiltonian output round-trip."""
    H = _random_hermitian_s5(16, seed=173)
    ham = pauli_decompose(H, pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_4qubit_hamiltonian_s5_69():
    """Sparse 4-qubit Hamiltonian output round-trip."""
    H = _random_hermitian_s5(16, seed=179)
    ham = pauli_decompose(sps.csr_matrix(H), pauli=False)
    np.testing.assert_allclose(qp.matrix(ham), H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_4qubit_wire_order_hamiltonian_s5_70():
    """4-qubit Hamiltonian with wire_order."""
    H = _random_hermitian_s5(16, seed=181)
    wire_order = [3, 1, 0, 2]
    ham = pauli_decompose(H, pauli=False, wire_order=wire_order)
    M = np.zeros((16, 16), dtype=complex)
    for coeff, op in zip(ham.coeffs, ham.ops):
        pw = op.pauli_rep
        for word, c in pw.items():
            full = {w: 'I' for w in wire_order}
            for w, ch in word.items():
                full[w] = ch
            term = np.array([[1.0 + 0j]])
            for w in wire_order:
                term = np.kron(term, _PAULI_MATS[full[w]])
            M += coeff * c * term
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_pauli_decompose_4qubit_wire_order_hamiltonian_s5_71():
    """Sparse 4-qubit Hamiltonian with wire_order."""
    H = _random_hermitian_s5(16, seed=191)
    wire_order = [3, 1, 0, 2]
    ham = pauli_decompose(sps.csr_matrix(H), pauli=False, wire_order=wire_order)
    M = np.zeros((16, 16), dtype=complex)
    for coeff, op in zip(ham.coeffs, ham.ops):
        pw = op.pauli_rep
        for word, c in pw.items():
            full = {w: 'I' for w in wire_order}
            for w, ch in word.items():
                full[w] = ch
            term = np.array([[1.0 + 0j]])
            for w in wire_order:
                term = np.kron(term, _PAULI_MATS[full[w]])
            M += coeff * c * term
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)
