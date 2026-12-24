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

def _random_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return A + A.conj().T

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _pauli_matrix(word):
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _reconstruct_from_ps(ps, n_qubits):
    d = 2 ** n_qubits
    M = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        word = ['I'] * n_qubits
        for w, p in pw.items():
            word[w] = p
        M += coeff * _pauli_matrix(''.join(word))
    return M

def _reconstruct_from_terms(coeffs, obs, n_qubits):
    d = 2 ** n_qubits
    M = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ['I'] * n_qubits
        for o, w in term:
            word[w] = o
        M += c * _pauli_matrix(''.join(word))
    return M

def test_qsc_noobs_r1_validate_inputs_valid_shapes_s4_1():
    n, wires = _validate_and_normalize_decomposition_inputs((8, 8))
    assert n == 3
    assert list(wires) == [0, 1, 2]
    n, wires = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=['a'])
    assert n == 1
    assert list(wires) == ['a']
    n, wires = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[5, 7])
    assert n == 2
    assert list(wires) == [5, 7]

def test_qsc_noobs_r1_validate_inputs_errors_s4_2():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[0, 1])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r1_validate_sparse_shape_errors_s4_3():
    _validate_sparse_matrix_shape((4, 4))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r1_check_hermitian_sparse_s4_4():
    H = _random_hermitian(4, seed=7)
    _check_hermitian_sparse(sps.csr_matrix(H))
    A = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(A))

def test_qsc_noobs_r1_generalized_dense_roundtrip_complex_s4_5():
    rng = np.random.default_rng(11)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    coeffs, obs = _generalized_pauli_decompose(M, pauli=True)
    assert len(coeffs) == len(obs)
    recon = _reconstruct_from_terms(coeffs, obs, 2)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_dense_padding_s4_6():
    M = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(M, padding=True, pauli=True)
    recon = _reconstruct_from_terms(coeffs, obs, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_dense_wire_order_s4_7():
    M = _random_hermitian(4, seed=3)
    coeffs, obs = _generalized_pauli_decompose(M, wire_order=['a', 'b'], pauli=True)
    for term in obs:
        for _, w in term:
            assert w in ('a', 'b')
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ['I', 'I']
        for o, w in term:
            word[0 if w == 'a' else 1] = o
        recon += c * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_roundtrip_complex_s4_8():
    rng = np.random.default_rng(13)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.csr_matrix(M), pauli=True)
    recon = _reconstruct_from_terms(coeffs, obs, 2)
    np.testing.assert_allclose(recon, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_matches_dense_s4_9():
    H = _random_hermitian(4, seed=17)
    c_d, o_d = _generalized_pauli_decompose(H, pauli=True)
    c_s, o_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(_reconstruct_from_terms(c_d, o_d, 2), _reconstruct_from_terms(c_s, o_s, 2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_sparse_padding_s4_10():
    M = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.coo_matrix(M), padding=True, pauli=True)
    recon = _reconstruct_from_terms(coeffs, obs, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hermitian_dense_s4_11():
    H = _random_hermitian(4, seed=23)
    res = pauli_decompose(H, pauli=True)
    assert isinstance(res, PauliSentence)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 2), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hermitian_sparse_s4_12():
    H = _random_hermitian(4, seed=29)
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    assert isinstance(res, PauliSentence)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 2), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_output_s4_13():
    H = _random_hermitian(2, seed=31)
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    M = np.zeros((2, 2), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        M += c * qp.matrix(op)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_non_hermitian_raises_s4_14():
    A = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_non_hermitian_allowed_s4_15():
    A = np.array([[0, 1], [0, 0]], dtype=complex)
    res = pauli_decompose(A, pauli=True, check_hermitian=False)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 1), A, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_wire_order_s4_16():
    H = _random_hermitian(4, seed=37)
    res = pauli_decompose(H, wire_order=['q0', 'q1'], pauli=True)
    for pw in res:
        for w in pw:
            assert w in ('q0', 'q1')
    M = np.zeros((4, 4), dtype=complex)
    for pw, coeff in res.items():
        word = ['I', 'I']
        for w, p in pw.items():
            word[0 if w == 'q0' else 1] = p
        M += coeff * _pauli_matrix(''.join(word))
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_rectangular_padding_s4_17():
    M = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    res = pauli_decompose(M, pauli=True, check_hermitian=False)
    recon = _reconstruct_from_ps(res, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_sentence_pauliword_s4_18():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_noobs_r1_pauli_sentence_paulisentence_identity_s4_19():
    ps = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({1: Z}): -1.0})
    assert pauli_sentence(ps) is ps

def test_qsc_noobs_r1_pauli_sentence_ops_s4_20():
    assert pauli_sentence(qp.PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert pauli_sentence(qp.PauliY(1)) == PauliSentence({PauliWord({1: Y}): 1.0})
    assert pauli_sentence(qp.PauliZ(2)) == PauliSentence({PauliWord({2: Z}): 1.0})
    assert pauli_sentence(qp.Identity(0)) == PauliSentence({PauliWord({}): 1.0})

def test_qsc_noobs_r1_pauli_sentence_prod_s4_21():
    op = qp.prod(qp.PauliX(0), qp.PauliY(1))
    assert pauli_sentence(op) == PauliSentence({PauliWord({0: X, 1: Y}): 1.0})

def test_qsc_noobs_r1_pauli_sentence_sprod_s4_22():
    op = 2.5 * qp.PauliZ(0)
    assert pauli_sentence(op) == PauliSentence({PauliWord({0: Z}): 2.5})

def test_qsc_noobs_r1_pauli_sentence_sum_s4_23():
    op = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    assert pauli_sentence(op) == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})

def test_qsc_noobs_r1_pauli_sentence_linear_combination_s4_24():
    lc = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    assert pauli_sentence(lc) == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})

def test_qsc_noobs_r1_pauli_sentence_invalid_raises_s4_25():
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='Pauli operators only'):
        pauli_sentence(lc)

def test_qsc_noobs_r1_is_pauli_sentence_s4_26():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliY(0)) is True
    assert is_pauli_sentence(qp.PauliZ(0)) is True
    assert is_pauli_sentence(qp.Identity(0)) is True
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliZ(1))) is True
    assert is_pauli_sentence(2.0 * qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RX(0.3, 0)) is False

def test_qsc_noobs_r1_pauli_decompose_complex_phase_hermitian_s4_27():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(rho, pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 1), rho, rtol=1e-06, atol=1e-07)
    assert abs(res.get(PauliWord({0: Y}), 0.0)) > 0.001

def test_qsc_noobs_r1_pauli_decompose_entangled_state_s4_28():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    res = pauli_decompose(rho, pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 2), rho, rtol=1e-06, atol=1e-07)
    assert abs(res.get(PauliWord({0: X, 1: X}), 0.0)) > 0.001
    assert abs(res.get(PauliWord({0: Y, 1: Y}), 0.0)) > 0.001

def test_qsc_noobs_r1_pauli_decompose_unitary_operator_s4_29():
    U = _random_unitary(4, seed=41)
    res = pauli_decompose(U, pauli=True, check_hermitian=False)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 2), U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_odd_y_pauli_s4_30():
    for word in ['IY', 'XYX']:
        M = _pauli_matrix(word)
        res = pauli_decompose(M, pauli=True)
        np.testing.assert_allclose(_reconstruct_from_ps(res, len(word)), M, rtol=1e-06, atol=1e-07)
        pw = PauliWord({i: ch for i, ch in enumerate(word) if ch != 'I'})
        assert np.isclose(res.get(pw, 0.0), 1.0, atol=1e-06)

def test_qsc_noobs_r1_pauli_decompose_adjoint_equivariance_s4_31():
    rng = np.random.default_rng(43)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    res_A = pauli_decompose(A, pauli=True, check_hermitian=False)
    res_Ad = pauli_decompose(A.conj().T, pauli=True, check_hermitian=False)
    M_A = _reconstruct_from_ps(res_A, 2)
    M_Ad = _reconstruct_from_ps(res_Ad, 2)
    np.testing.assert_allclose(M_Ad, M_A.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_dense_equivalence_s4_32():
    H = _random_hermitian(4, seed=47)
    res_d = pauli_decompose(H, pauli=True)
    res_s = pauli_decompose(sps.csr_matrix(H), pauli=True)
    M_d = _reconstruct_from_ps(res_d, 2)
    M_s = _reconstruct_from_ps(res_s, 2)
    np.testing.assert_allclose(M_d, M_s, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_d, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_identity_only_s4_33():
    H = 3.0 * np.eye(4, dtype=complex)
    res = pauli_decompose(H, pauli=True)
    assert len(res) == 1
    assert np.isclose(res[PauliWord({})], 3.0, atol=1e-06)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 2), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_sparse_zero_matrix_s4_34():
    H = sps.csr_matrix((4, 4), dtype=complex)
    res = pauli_decompose(H, pauli=True)
    assert len(res) == 0
    np.testing.assert_allclose(_reconstruct_from_ps(res, 2), np.zeros((4, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_3qubit_complex_s4_35():
    H = _random_hermitian(8, seed=53)
    res = pauli_decompose(H, pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 3), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_3qubit_sparse_s4_36():
    H = _random_hermitian(8, seed=59)
    res = pauli_decompose(sps.csr_matrix(H), pauli=True)
    np.testing.assert_allclose(_reconstruct_from_ps(res, 3), H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_s4_37():
    H = _random_hermitian(4, seed=61)
    res = pauli_decompose(sps.csr_matrix(H), pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    M = np.zeros((4, 4), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        M += c * qp.matrix(op)
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_wire_order_s4_38():
    H = _random_hermitian(4, seed=67)
    res = pauli_decompose(H, wire_order=['a', 'b'], pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    for op in res.ops:
        for w in op.wires:
            assert w in ('a', 'b')

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_rectangular_s4_39():
    M = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    res = pauli_decompose(M, pauli=False, check_hermitian=False)
    assert isinstance(res, qp.Hamiltonian)
    recon = np.zeros((4, 4), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        recon += c * qp.matrix(op)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = M
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_identity_only_s4_40():
    H = 5.0 * np.eye(2, dtype=complex)
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    assert len(res.coeffs) == 1
    assert np.isclose(res.coeffs[0], 5.0, atol=1e-06)
    M = res.coeffs[0] * qp.matrix(res.ops[0])
    np.testing.assert_allclose(M, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_zero_s4_41():
    H = sps.csr_matrix((2, 2), dtype=complex)
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    assert len(res.coeffs) == 0

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_identity_s4_42():
    H = sps.csr_matrix(4.0 * np.eye(2, dtype=complex))
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    assert len(res.coeffs) == 1
    assert np.isclose(res.coeffs[0], 4.0, atol=1e-06)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_wire_order_s4_43():
    H = _random_hermitian(4, seed=71)
    res = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b'], pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    for op in res.ops:
        for w in op.wires:
            assert w in ('a', 'b')

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_non_hermitian_raises_s4_44():
    A = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_non_hermitian_allowed_s4_45():
    A = np.array([[0, 1], [0, 0]], dtype=complex)
    res = pauli_decompose(sps.csr_matrix(A), pauli=False, check_hermitian=False)
    assert isinstance(res, qp.Hamiltonian)
    recon = np.zeros((2, 2), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        recon += c * qp.matrix(op)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_3qubit_s4_46():
    H = _random_hermitian(8, seed=73)
    res = pauli_decompose(sps.csr_matrix(H), pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    recon = np.zeros((8, 8), dtype=complex)
    for c, op in zip(res.coeffs, res.ops):
        recon += c * qp.matrix(op)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_3qubit_wire_order_s4_47():
    H = _random_hermitian(8, seed=83)
    res = pauli_decompose(sps.csr_matrix(H), wire_order=['a', 'b', 'c'], pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    for op in res.ops:
        for w in op.wires:
            assert w in ('a', 'b', 'c')

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_3qubit_zero_s4_48():
    H = sps.csr_matrix((8, 8), dtype=complex)
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    assert len(res.coeffs) == 0

def test_qsc_noobs_r1_pauli_decompose_hamiltonian_sparse_3qubit_identity_s4_49():
    H = sps.csr_matrix(7.0 * np.eye(8, dtype=complex))
    res = pauli_decompose(H, pauli=False)
    assert isinstance(res, qp.Hamiltonian)
    assert len(res.coeffs) == 1
    assert np.isclose(res.coeffs[0], 7.0, atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_hermitian_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _pauli_matrix_s5(word):
    """Build the dense matrix for a PauliWord (dict wire->char)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, mats[word[w]])
    return out

def test_qsc_noobs_r2_pauli_decompose_line536_rectangular_check_hermitian_s5_1():
    """Line 536: check_hermitian=True with a non-square shape must raise the
    documented shape error (2**n, 2**n)."""
    H = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_sentence_prod_branch_s5_2():
    """Lines 627-628: _pauli_sentence dispatch for Prod."""
    op = qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X, 1: Y, 2: Z}): 1.0})
    assert ps == expected
    mat_ps = ps.to_mat(wire_order=[0, 1, 2])
    mat_op = qp.matrix(op, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat_ps, mat_op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_prod_with_identity_s5_3():
    """Prod containing Identity exercises the Identity dispatch inside Prod."""
    op = qp.prod(qp.PauliX(0), qp.Identity(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sprod_branch_s5_4():
    """Lines 633-636: _pauli_sentence dispatch for SProd."""
    scalar = 2.5 - 1.5j
    op = qp.s_prod(scalar, qp.PauliX(0))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): scalar})
    assert ps == expected
    mat_ps = ps.to_mat(wire_order=[0])
    mat_op = qp.matrix(op, wire_order=[0])
    np.testing.assert_allclose(mat_ps, mat_op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_sprod_of_prod_s5_5():
    """SProd wrapping a Prod exercises nested dispatch (lines 633-636 + 627-628)."""
    scalar = 0.7 + 0.3j
    op = qp.s_prod(scalar, qp.prod(qp.PauliX(0), qp.PauliZ(1)))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Z}): scalar})
    assert ps == expected
    mat_ps = ps.to_mat(wire_order=[0, 1])
    mat_op = qp.matrix(op, wire_order=[0, 1])
    np.testing.assert_allclose(mat_ps, mat_op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_sprod_of_sum_s5_6():
    """SProd wrapping a Sum exercises SProd -> Sum dispatch."""
    scalar = 1.2 - 0.4j
    op = qp.s_prod(scalar, qp.sum(qp.PauliX(0), qp.PauliZ(0)))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): scalar, PauliWord({0: Z}): scalar})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_sprod_of_identity_s5_7():
    """SProd of Identity: scalar multiplies the empty PauliWord."""
    scalar = 3.0 + 2j
    op = qp.s_prod(scalar, qp.Identity(0))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): scalar})
    assert ps == expected

def test_qsc_noobs_r2_dense_vs_sparse_decomposition_consistency_s5_8():
    """[O4] Dense and sparse generalized decompositions must agree on the same
    complex Hermitian matrix."""
    H = _random_hermitian_s5(4, seed=7)
    H = (H + H.conj().T) / 2
    coeffs_d, obs_d = _generalized_pauli_decompose(H, pauli=True)
    coeffs_s, obs_s = _generalized_pauli_decompose_sparse(sps.csr_matrix(H), pauli=True)
    ps_d = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_d, obs_d)})
    ps_s = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs_s, obs_s)})
    mat_d = ps_d.to_mat(wire_order=[0, 1])
    mat_s = ps_s.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat_d, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat_s, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat_d, mat_s, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_roundtrip_hermitian_s5_9():
    """[O3] pauli_decompose -> PauliSentence -> matrix round-trip."""
    H = _random_hermitian_s5(4, seed=11)
    H = (H + H.conj().T) / 2
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_sparse_roundtrip_s5_10():
    """Sparse pauli_decompose round-trip."""
    H = _random_hermitian_s5(4, seed=13)
    H = (H + H.conj().T) / 2
    H_sp = sps.csr_matrix(H)
    ps = pauli_decompose(H_sp, pauli=True)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_wire_order_s5_11():
    """wire_order relabels the Pauli words."""
    H = _pauli_matrix_s5({0: 'X'})
    ps = pauli_decompose(H, pauli=True, wire_order=[5])
    assert PauliWord({5: X}) in ps
    np.testing.assert_allclose(ps[PauliWord({5: X})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_raises_s5_12():
    """check_hermitian=True rejects non-Hermitian dense matrices."""
    H = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_sparse_raises_s5_13():
    """check_hermitian=True rejects non-Hermitian sparse matrices."""
    H = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_noobs_r2_pauli_decompose_check_hermitian_false_complex_coeffs_s5_14():
    """check_hermitian=False allows complex coefficients."""
    H = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    mat = ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_validate_inputs_errors_s5_15():
    """_validate_and_normalize_decomposition_inputs error contracts."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r2_validate_inputs_success_s5_16():
    """_validate_and_normalize_decomposition_inputs returns correct num_qubits."""
    n, wo = _validate_and_normalize_decomposition_inputs((8, 8))
    assert n == 3
    assert list(wo) == [0, 1, 2]
    n2, wo2 = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert n2 == 2
    assert list(wo2) == ['a', 'b']

def test_qsc_noobs_r2_validate_sparse_shape_errors_s5_17():
    """_validate_sparse_matrix_shape error contracts."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    assert _validate_sparse_matrix_shape((4, 4)) is None

def test_qsc_noobs_r2_check_hermitian_sparse_errors_s5_18():
    """_check_hermitian_sparse raises on non-Hermitian sparse matrices."""
    H = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)
    Hh = sps.csr_matrix(np.array([[1.0, 2.0], [2.0, 1.0]], dtype=complex))
    assert _check_hermitian_sparse(Hh) is None

def test_qsc_noobs_r2_pauli_sentence_dispatch_errors_s5_19():
    """_pauli_sentence raises for non-Pauli operators."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qp.Hadamard(0))
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.Hadamard(0))

def test_qsc_noobs_r2_pauli_sentence_linear_combination_non_pauli_raises_s5_20():
    """LinearCombination with non-Pauli ops raises."""
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(lc)

def test_qsc_noobs_r2_pauli_sentence_sum_dispatch_s5_21():
    """Sum dispatch accumulates PauliSentences."""
    op = qp.sum(qp.PauliX(0), qp.PauliZ(0), qp.PauliY(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 1.0, PauliWord({0: Z}): 1.0, PauliWord({1: Y}): 1.0})
    assert ps == expected

def test_qsc_noobs_r2_pauli_sentence_pauliword_and_paulisentence_passthrough_s5_22():
    """PauliWord and PauliSentence inputs pass through correctly."""
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})
    ps2 = pauli_sentence(ps)
    assert ps2 is ps

def test_qsc_noobs_r2_is_pauli_sentence_s5_23():
    """is_pauli_sentence returns True for Pauli ops, False for non-Pauli."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliY(0)) is True
    assert is_pauli_sentence(qp.PauliZ(0)) is True
    assert is_pauli_sentence(qp.Identity(0)) is True
    assert is_pauli_sentence(qp.prod(qp.PauliX(0), qp.PauliZ(1))) is True
    assert is_pauli_sentence(qp.s_prod(2.0, qp.PauliX(0))) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_noobs_r2_generalized_decompose_padding_rectangular_s5_24():
    """padding=True handles rectangular matrices by zero-padding."""
    H = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    mat = ps.to_mat(wire_order=[0, 1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = H
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_generalized_decompose_sparse_padding_s5_25():
    """Sparse padding=True handles rectangular sparse matrices."""
    H = sps.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True, padding=True)
    ps = PauliSentence({PauliWord({w: o for o, w in term}): c for c, term in zip(coeffs, obs)})
    mat = ps.to_mat(wire_order=[0, 1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = H.toarray()
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_generalized_decompose_sparse_zero_matrix_s5_26():
    """Sparse zero matrix yields empty coefficient array."""
    H = sps.csr_matrix(np.zeros((2, 2), dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert len(coeffs) == 0
    assert len(obs) == 0

def test_qsc_noobs_r2_pauli_decompose_returns_hamiltonian_s5_27():
    """pauli=False returns a Hamiltonian with correct matrix."""
    H = _random_hermitian_s5(2, seed=17)
    H = (H + H.conj().T) / 2
    ham = pauli_decompose(H, pauli=False)
    mat = qp.matrix(ham, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_sparse_returns_hamiltonian_s5_28():
    """Sparse pauli=False returns a Hamiltonian with correct matrix."""
    H = _random_hermitian_s5(2, seed=19)
    H = (H + H.conj().T) / 2
    ham = pauli_decompose(sps.csr_matrix(H), pauli=False)
    mat = qp.matrix(ham, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_odd_y_strings_s5_29():
    """[I6] Odd-Y Pauli strings convert correctly."""
    for word in [PauliWord({0: Y}), PauliWord({0: X, 1: Y, 2: X})]:
        ps = pauli_sentence(qp.prod(*[getattr(qp, f'Pauli{c}')(w) for w, c in word.items()]))
        assert ps == PauliSentence({word: 1.0})
        mat_ps = ps.to_mat(wire_order=sorted(word.keys()))
        mat_op = _pauli_matrix_s5(word)
        np.testing.assert_allclose(mat_ps, mat_op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_complex_phase_unitary_s5_30():
    """[I3] Decompose a complex-phase unitary (Hermitian part) and verify."""
    U = _random_complex_unitary(4, seed=23)
    H = U + U.conj().T
    ps = pauli_decompose(H, pauli=True)
    mat = ps.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix_s6(word):
    """Build the dense matrix for a PauliWord (dict wire->char)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, mats[word[w]])
    return out

def test_qsc_noobs_r2_pauli_decompose_line536_rectangular_sparse_s6_1():
    """Line 536 also reachable via sparse path when check_hermitian=True and
    shape is not (N, N)."""
    H = sps.csr_matrix(np.zeros((2, 4), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H, check_hermitian=True)
