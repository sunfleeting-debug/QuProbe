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
    """Exercise the H.getH() branch with a non-degenerate complex Hermitian sparse matrix."""
    d = 4
    H = _random_hermitian(d, seed=11)
    assert np.max(np.abs(H.imag)) > 0.001
    H_sp = sps.csr_matrix(H)
    assert hasattr(H_sp, 'getH')
    _check_hermitian_sparse(H_sp)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_branch_s4_2():
    """Exercise the fallback H.transpose().conjugate() branch by hiding getH."""
    d = 4
    H = _random_hermitian(d, seed=13)
    assert np.max(np.abs(H.imag)) > 0.001

    class _NoGetH:
        """Wrapper around a sparse matrix that hides getH to force the fallback path."""

        def __init__(self, mat):
            self._m = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH hidden')
            return getattr(self._m, name)

        def __sub__(self, other):
            return self._m - other
    wrapped = _NoGetH(sps.csr_matrix(H))
    assert not hasattr(wrapped, 'getH')
    _check_hermitian_sparse(wrapped)

def test_qsc_r1_check_hermitian_sparse_fallback_detects_non_hermitian_s4_3():
    """Fallback branch must still detect a non-Hermitian complex sparse matrix."""
    d = 4
    rng = np.random.default_rng(17)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A = A + 0.5 * np.eye(d, dtype=complex) * 1j
    assert not np.allclose(A, A.conj().T)

    class _NoGetH:

        def __init__(self, mat):
            self._m = mat

        def __getattr__(self, name):
            if name == 'getH':
                raise AttributeError('getH hidden')
            return getattr(self._m, name)

        def __sub__(self, other):
            return self._m - other
    wrapped = _NoGetH(sps.csr_matrix(A))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapped)

def test_qsc_r1_check_hermitian_sparse_getH_detects_non_hermitian_s4_4():
    """getH branch must detect a non-Hermitian complex sparse matrix."""
    d = 4
    rng = np.random.default_rng(19)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A = A + 0.5j * np.eye(d, dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sps.csr_matrix(A))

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

def test_qsc_r1_validate_sparse_matrix_shape_errors_s4_8():
    _validate_sparse_matrix_shape((4, 4))
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_generalized_pauli_decompose_dense_complex_hermitian_s4_9():
    """Dense decomposition of a complex Hermitian matrix must reconstruct exactly."""
    d = 4
    H = _random_hermitian(d, seed=23)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_dense_non_hermitian_complex_s4_10():
    """Dense decomposition of a general complex (non-Hermitian) matrix."""
    d = 4
    rng = np.random.default_rng(29)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    coeffs, obs = _generalized_pauli_decompose(A, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_padding_rectangular_s4_11():
    """Rectangular matrix with padding=True should be zero-padded to power of 2."""
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(A, padding=True, pauli=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :2] = A
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_complex_hermitian_s4_12():
    d = 4
    H = _random_hermitian(d, seed=31)
    H_sp = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sp, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_non_hermitian_complex_s4_13():
    d = 4
    rng = np.random.default_rng(37)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_sp = sps.csr_matrix(A)
    coeffs, obs = _generalized_pauli_decompose_sparse(A_sp, pauli=True)
    recon = np.zeros((d, d), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_padding_s4_14():
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(sps.coo_matrix(A), padding=True, pauli=True)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :2] = A
    recon = np.zeros((4, 4), dtype=complex)
    for c, term in zip(coeffs, obs):
        word = ''.join((o for o, _ in term))
        recon += c * _pauli_matrix(word)
    np.testing.assert_allclose(recon, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_dense_hermitian_s4_15():
    d = 4
    H = _random_hermitian(d, seed=41)
    ham = pauli_decompose(H)
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_hermitian_s4_16():
    d = 4
    H = _random_hermitian(d, seed=43)
    ham = pauli_decompose(sps.csr_matrix(H))
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s4_17():
    d = 2
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(A)

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s4_18():
    d = 2
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.csr_matrix(A))

def test_qsc_r1_pauli_decompose_check_hermitian_false_allows_non_hermitian_s4_19():
    d = 2
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    ham = pauli_decompose(A, check_hermitian=False)
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_wire_order_s4_20():
    d = 4
    H = _random_hermitian(d, seed=53)
    ham = pauli_decompose(H, wire_order=['a', 'b'])
    assert set(ham.wires) == {'a', 'b'}
    mat = qp.matrix(ham, wire_order=['a', 'b'])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hide_identity_s4_21():
    d = 2
    H = np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, -0.5]], dtype=complex)
    ham = pauli_decompose(H, hide_identity=True)
    for op in ham.operands:
        assert not isinstance(op, qp.Identity)

def test_qsc_r1_pauli_sentence_from_pauli_word_s4_22():
    pw = PauliWord({0: X, 1: Y})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_from_pauli_sentence_identity_s4_23():
    ps_in = PauliSentence({PauliWord({0: X}): 2.0, PauliWord({1: Z}): -1.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_qsc_r1_pauli_sentence_from_ops_s4_24():
    op = qp.PauliX(0) @ qp.PauliY(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps[PauliWord({0: X, 1: Y})] == 1.0

def test_qsc_r1_pauli_sentence_from_sprod_s4_25():
    op = 2.5 * qp.PauliZ(0)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: Z})] == 2.5

def test_qsc_r1_pauli_sentence_from_sum_s4_26():
    op = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    ps = pauli_sentence(op)
    assert ps[PauliWord({0: X})] == 1.0
    assert ps[PauliWord({1: Z})] == 2.0

def test_qsc_r1_pauli_sentence_from_identity_s4_27():
    ps = pauli_sentence(qp.Identity(0))
    assert ps[PauliWord({})] == 1.0

def test_qsc_r1_pauli_sentence_from_linear_combination_s4_28():
    lc = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(lc)
    assert ps[PauliWord({0: X})] == 1.0
    assert ps[PauliWord({1: Z})] == 2.0

def test_qsc_r1_pauli_sentence_invalid_raises_s4_29():
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='Pauli operators only'):
        pauli_sentence(lc)

def test_qsc_r1_is_pauli_sentence_true_false_s4_30():
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False
    assert is_pauli_sentence(qp.RX(0.3, 0)) is False

def test_qsc_r1_dense_vs_sparse_equivalence_s4_31():
    d = 4
    H = _random_hermitian(d, seed=59)
    ham_dense = pauli_decompose(H)
    ham_sparse = pauli_decompose(sps.csr_matrix(H))
    np.testing.assert_allclose(qp.matrix(ham_dense), qp.matrix(ham_sparse), rtol=1e-06, atol=1e-07)

def test_qsc_r1_decomposition_covariance_under_unitary_s4_32():
    """pauli_decompose(V H V†) reconstructs V H V† exactly."""
    d = 4
    H = _random_hermitian(d, seed=61)
    V = _random_unitary(d, seed=67)
    H2 = V @ H @ V.conj().T
    ham2 = pauli_decompose(H2)
    np.testing.assert_allclose(qp.matrix(ham2), H2, rtol=1e-06, atol=1e-07)
    ham1 = pauli_decompose(H)
    np.testing.assert_allclose(qp.matrix(ham1), H, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix_s5(word):
    """Explicit 2**n x 2**n matrix for a Pauli word string like 'IXYZ'."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    out = np.array([[1.0 + 0j]])
    for ch in word:
        out = np.kron(out, mats[ch])
    return out

def _random_hermitian_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_unitary_s5(d, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_pauli_decompose_pauli_sentence_output_s5_1():
    d = 4
    H = _random_hermitian_s5(d, seed=47)
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = qp.matrix(ps, wire_order=list(range(int(np.log2(d)))))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_odd_y_pauli_strings_reconstruction_s5_2():
    """Decompose a matrix built from odd-Y Pauli strings and verify exact coefficients."""
    H = 0.7 * _pauli_matrix_s5('IIY') + 0.3 * _pauli_matrix_s5('XYX') + 0.5 * _pauli_matrix_s5('ZZI')
    assert np.allclose(H, H.conj().T)
    ps = pauli_decompose(H, pauli=True)
    assert np.isclose(ps[PauliWord({0: I, 1: I, 2: Y})], 0.7, atol=1e-06)
    assert np.isclose(ps[PauliWord({0: X, 1: Y, 2: X})], 0.3, atol=1e-06)
    assert np.isclose(ps[PauliWord({0: Z, 1: Z, 2: I})], 0.5, atol=1e-06)
    np.testing.assert_allclose(qp.matrix(ps, wire_order=[0, 1, 2]), H, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _random_hermitian_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return H

def _random_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _pauli_matrix_s6(word):
    """Build the dense matrix for a PauliWord (dict wire->char)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, mats[word[w]])
    return out

def _reconstruct_from_ps(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits."""
    d = 2 ** n_qubits
    out = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        full = {w: 'I' for w in range(n_qubits)}
        for w, c in pw.items():
            full[w] = c
        out += coeff * _pauli_matrix_s6(full)
    return out

def test_qsc_r2_pauli_decompose_line536_rectangular_check_hermitian_s6_1():
    """Line 536: shape != (N, N) when check_hermitian=True.

    A non-square matrix with check_hermitian=True should hit the shape check
    before the Hermitian check.  We use a rectangular matrix whose shape is
    not (2**n, 2**n) but whose first dim is a power of 2.
    """
    H = np.zeros((4, 8), dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_sparse_padding_empty_matrix_line310_s6_2():
    """Line 310: sparse padding with max_dim == 0 -> target_dim = 1.

    An empty (0, 0) sparse matrix with padding=True should set target_dim=1
    and then fail validation (empty matrix) or produce a 1x1 result.
    """
    empty = sps.coo_matrix((0, 0), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, padding=True, pauli=True)
    assert coeffs.shape == (0,)
    assert obs == []

def test_qsc_r2_sparse_empty_coeffs_line371_s6_3():
    """Line 371: sparse decomposition with all-zero matrix -> empty coeffs."""
    zero = sps.coo_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(zero, pauli=True)
    assert coeffs.shape == (0,)
    assert obs == []
    assert coeffs.dtype == complex

def test_qsc_r2_sparse_empty_coeffs_non_pauli_s6_4():
    """Line 371 with pauli=False: empty coeffs and empty obs list."""
    zero = sps.coo_matrix((4, 4), dtype=complex)
    coeffs, obs = _generalized_pauli_decompose_sparse(zero, pauli=False)
    assert coeffs.shape == (0,)
    assert obs == []

def test_qsc_r2_sprod_pauli_sentence_lines633_636_s6_5():
    """Lines 633-636: SProd dispatch in _pauli_sentence.

    A scalar-multiplied Pauli operator (SProd) should produce a PauliSentence
    with the scalar applied to each coefficient.
    """
    op = 2.5 * qp.PauliX(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: X}): 2.5})
    assert ps == expected
    op2 = (1.0 + 2j) * qp.PauliZ(1)
    ps2 = pauli_sentence(op2)
    expected2 = PauliSentence({PauliWord({1: Z}): 1.0 + 2j})
    assert ps2 == expected2

def test_qsc_r2_sprod_pauli_sentence_multi_term_s6_6():
    """Lines 633-636: SProd wrapping a multi-term Sum/LinearCombination."""
    base = qp.PauliX(0) + 2.0 * qp.PauliZ(1)
    op = 3.0 * base
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X}): 3.0, PauliWord({1: Z}): 6.0})
    assert ps == expected

def test_qsc_r2_sprod_pauli_sentence_prod_s6_7():
    """Lines 633-636: SProd wrapping a Prod of Paulis."""
    op = 2.0 * (qp.PauliX(0) @ qp.PauliY(1))
    ps = pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: X, 1: Y}): 2.0})
    assert ps == expected

def test_qsc_r2_dense_vs_sparse_decomposition_consistency_s6_8():
    """[O4] Dense and sparse Pauli decompositions must agree on the same matrix."""
    H = _random_hermitian_s6(4, seed=7)
    H_sparse = sps.csr_matrix(H)
    ps_dense = pauli_decompose(H, pauli=True)
    ps_sparse = pauli_decompose(H_sparse, pauli=True)
    rec_dense = _reconstruct_from_ps(ps_dense, 2)
    rec_sparse = _reconstruct_from_ps(ps_sparse, 2)
    np.testing.assert_allclose(rec_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_sparse, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_dense, rec_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dense_vs_sparse_8x8_s6_9():
    """[O4] Dense vs sparse consistency on 3-qubit Hermitian matrix."""
    H = _random_hermitian_s6(8, seed=11)
    H_sparse = sps.csr_matrix(H)
    ps_dense = pauli_decompose(H, pauli=True)
    ps_sparse = pauli_decompose(H_sparse, pauli=True)
    rec_dense = _reconstruct_from_ps(ps_dense, 3)
    rec_sparse = _reconstruct_from_ps(ps_sparse, 3)
    np.testing.assert_allclose(rec_dense, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rec_sparse, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_known_pauli_operators_s6_10():
    """[O1] Decompose known Pauli operators and verify exact coefficients."""
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0})
    H = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert ps == PauliSentence({PauliWord({0: Y}): 1.0})
    H = np.array([[1, 0], [0, -1]], dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert ps == PauliSentence({PauliWord({0: Z}): 1.0})
    H = np.eye(2, dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert ps == PauliSentence({PauliWord({0: I}): 1.0})

def test_qsc_r2_pauli_decompose_linear_combination_roundtrip_s6_11():
    """[O3] Round-trip: PauliSentence -> matrix -> pauli_decompose -> PauliSentence."""
    ps_orig = PauliSentence({PauliWord({0: X, 1: Z}): 0.5, PauliWord({0: Y}): -1.25, PauliWord({1: I}): 2.0})
    H = _reconstruct_from_ps(ps_orig, 2)
    ps_back = pauli_decompose(H, pauli=True)
    for pw, coeff in ps_orig.items():
        assert np.isclose(ps_back[pw], coeff, rtol=1e-06, atol=1e-07)
    for pw, coeff in ps_back.items():
        assert np.isclose(ps_orig[pw], coeff, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_wire_order_s6_12():
    """wire_order should relabel the wires in the output."""
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, wire_order=[5])
    assert ps == PauliSentence({PauliWord({5: X}): 1.0})

def test_qsc_r2_pauli_decompose_non_hermitian_raises_s6_13():
    """Non-Hermitian matrix with check_hermitian=True raises ValueError."""
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_non_hermitian_allowed_s6_14():
    """check_hermitian=False allows non-Hermitian decomposition with complex coeffs."""
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    assert np.isclose(ps[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    assert np.isclose(ps[PauliWord({0: Y})], 0.5j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_returns_hamiltonian_s6_15():
    """pauli=False returns a qp.Hamiltonian."""
    H = _random_hermitian_s6(4, seed=3)
    ham = pauli_decompose(H, pauli=False)
    assert isinstance(ham, qp.Hamiltonian)
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_sparse_returns_hamiltonian_s6_16():
    """Sparse path with pauli=False returns a qp.Hamiltonian."""
    H = _random_hermitian_s6(4, seed=5)
    ham = pauli_decompose(sps.csr_matrix(H), pauli=False)
    assert isinstance(ham, qp.Hamiltonian)
    mat = qp.matrix(ham)
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_rectangular_padding_s6_17():
    """Rectangular matrix with padding=True should be padded and decomposed."""
    H = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    ps = pauli_decompose(H, pauli=True, check_hermitian=False)
    rec = _reconstruct_from_ps(ps, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = H
    np.testing.assert_allclose(rec, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_validate_inputs_errors_s6_18():
    """Validation error contracts."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r2_validate_sparse_shape_errors_s6_19():
    """Sparse shape validation error contracts."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((4, 8))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_check_hermitian_sparse_errors_s6_20():
    """Sparse Hermitian check error contract."""
    H = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H)

def test_qsc_r2_check_hermitian_sparse_valid_s6_21():
    """Sparse Hermitian check passes for Hermitian matrix."""
    H = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    _check_hermitian_sparse(H)

def test_qsc_r2_pauli_sentence_dispatch_types_s6_22():
    """pauli_sentence handles PauliWord, PauliSentence, PauliX/Y/Z, Identity, Prod, Sum, SProd."""
    pw = PauliWord({0: X, 1: Z})
    ps = pauli_sentence(pw)
    assert ps == PauliSentence({pw: 1.0})
    ps_in = PauliSentence({PauliWord({0: X}): 2.0})
    assert pauli_sentence(ps_in) is ps_in
    assert pauli_sentence(qp.PauliX(0)) == PauliSentence({PauliWord({0: X}): 1.0})
    assert pauli_sentence(qp.PauliY(1)) == PauliSentence({PauliWord({1: Y}): 1.0})
    assert pauli_sentence(qp.PauliZ(2)) == PauliSentence({PauliWord({2: Z}): 1.0})
    assert pauli_sentence(qp.Identity(0)) == PauliSentence({PauliWord({}): 1.0})
    prod = qp.PauliX(0) @ qp.PauliZ(1)
    assert pauli_sentence(prod) == PauliSentence({PauliWord({0: X, 1: Z}): 1.0})
    s = qp.PauliX(0) + qp.PauliZ(1)
    assert pauli_sentence(s) == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 1.0})

def test_qsc_r2_pauli_sentence_invalid_raises_s6_23():
    """pauli_sentence raises for non-Pauli operators."""
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qp.Hadamard(0))

def test_qsc_r2_is_pauli_sentence_s6_24():
    """is_pauli_sentence returns True for Pauli ops and False for others."""
    assert is_pauli_sentence(qp.PauliX(0)) is True
    assert is_pauli_sentence(qp.PauliX(0) @ qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.PauliX(0) + qp.PauliZ(1)) is True
    assert is_pauli_sentence(qp.Hadamard(0)) is False

def test_qsc_r2_generalized_decompose_pauli_flag_s6_25():
    """_generalized_pauli_decompose with pauli=True returns raw tuples."""
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs == [[('X', 0)]]

def test_qsc_r2_generalized_decompose_sparse_pauli_flag_s6_26():
    """_generalized_pauli_decompose_sparse with pauli=True returns raw tuples."""
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0, rtol=1e-06, atol=1e-07)
    assert obs == [[('X', 0)]]

def test_qsc_r2_sparse_decompose_complex_hermitian_3qubit_s6_27():
    """[O1] Sparse decomposition of a complex 3-qubit Hermitian matrix."""
    H = _random_hermitian_s6(8, seed=13)
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True)
    rec = _reconstruct_from_ps(ps, 3)
    np.testing.assert_allclose(rec, H, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_wire_order_s6_28():
    """Sparse decomposition with custom wire_order."""
    H = sps.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    ps = pauli_decompose(H, pauli=True, wire_order=[3])
    assert ps == PauliSentence({PauliWord({3: X}): 1.0})

def test_qsc_r2_pauli_decompose_adjoint_equivariance_s6_29():
    """[O3] For Hermitian H, decomposition coefficients are real."""
    H = _random_hermitian_s6(4, seed=17)
    ps = pauli_decompose(H, pauli=True)
    for coeff in ps.values():
        assert np.isclose(np.imag(coeff), 0.0, atol=1e-07)

def test_qsc_r2_pauli_decompose_non_hermitian_adjoint_s6_30():
    """[O3] Decompose A and A†; coefficients should be complex conjugates."""
    rng = np.random.default_rng(19)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    ps_A = pauli_decompose(A, pauli=True, check_hermitian=False)
    ps_Adag = pauli_decompose(A.conj().T, pauli=True, check_hermitian=False)
    for pw in set(ps_A.keys()) | set(ps_Adag.keys()):
        cA = ps_A.get(pw, 0.0)
        cAdag = ps_Adag.get(pw, 0.0)
        assert np.isclose(cAdag, np.conj(cA), rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_non_hermitian_allowed_s6_31():
    """Sparse path with check_hermitian=False allows non-Hermitian matrices."""
    A = np.array([[0, 1], [0, 0]], dtype=complex)
    ps = pauli_decompose(sps.csr_matrix(A), pauli=True, check_hermitian=False)
    assert np.isclose(ps[PauliWord({0: X})], 0.5, rtol=1e-06, atol=1e-07)
    assert np.isclose(ps[PauliWord({0: Y})], 0.5j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_decompose_identity_only_s6_32():
    """Decompose pure identity matrix."""
    H = np.eye(4, dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert len(ps) == 1
    assert np.isclose(ps[PauliWord({0: I, 1: I})], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_decompose_zero_matrix_s6_33():
    """Sparse zero matrix returns empty PauliSentence."""
    H = sps.csr_matrix((4, 4), dtype=complex)
    ps = pauli_decompose(H, pauli=True)
    assert len(ps) == 0

def test_qsc_r2_pauli_decompose_linear_combination_input_s6_34():
    """pauli_sentence on a LinearCombination of Pauli words."""
    lc = qp.ops.LinearCombination([1.0, 2.0], [qp.PauliX(0), qp.PauliZ(1)])
    ps = pauli_sentence(lc)
    assert ps == PauliSentence({PauliWord({0: X}): 1.0, PauliWord({1: Z}): 2.0})

def test_qsc_r2_pauli_decompose_linear_combination_non_pauli_raises_s6_35():
    """LinearCombination with non-Pauli ops raises ValueError."""
    lc = qp.ops.LinearCombination([1.0], [qp.Hadamard(0)])
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(lc)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord, I, X, Y, Z

def _pauli_matrix_s7(word):
    """Build the dense matrix for a PauliWord (dict wire->char)."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = sorted(word.keys())
    out = np.array([[1.0 + 0j]])
    for w in wires:
        out = np.kron(out, mats[word[w]])
    return out

def _reconstruct_from_ps_s7(ps, n_qubits):
    """Reconstruct dense matrix from a PauliSentence over n_qubits."""
    d = 2 ** n_qubits
    out = np.zeros((d, d), dtype=complex)
    for pw, coeff in ps.items():
        full = {w: 'I' for w in range(n_qubits)}
        for w, c in pw.items():
            full[w] = c
        out += coeff * _pauli_matrix_s7(full)
    return out

def test_qsc_r2_pauli_decompose_line536_rectangular_sparse_s7_1():
    """Line 536 via sparse path: sparse rectangular matrix with check_hermitian=True."""
    H = sps.csr_matrix(np.zeros((4, 8), dtype=complex))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H, check_hermitian=True)

def test_qsc_r2_pauli_decompose_odd_y_strings_s7_2():
    """[I6] Decompose Pauli strings with odd and even numbers of Y factors."""
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    H_odd = np.kron(np.eye(2, dtype=complex), Y_mat)
    ps_odd = pauli_decompose(H_odd, pauli=True)
    assert np.isclose(ps_odd[PauliWord({0: I, 1: Y})], 1.0, rtol=1e-06, atol=1e-07)
    H_even = np.kron(Y_mat, Y_mat)
    ps_even = pauli_decompose(H_even, pauli=True)
    assert np.isclose(ps_even[PauliWord({0: Y, 1: Y})], 1.0, rtol=1e-06, atol=1e-07)
    H_xyx = np.kron(np.kron(X_mat, Y_mat), X_mat)
    ps_xyx = pauli_decompose(H_xyx, pauli=True)
    assert np.isclose(ps_xyx[PauliWord({0: X, 1: Y, 2: X})], 1.0, rtol=1e-06, atol=1e-07)
