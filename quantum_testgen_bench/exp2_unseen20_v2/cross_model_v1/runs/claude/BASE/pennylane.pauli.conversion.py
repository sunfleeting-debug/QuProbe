# === Segment 0 ===
"""
Unit tests for pennylane.pauli.conversion covering:
  - pauli_decompose  (lines 426–564, branches 528/534/535/538/539/542/552/555)
  - pauli_sentence   (lines 567–589, branches 580/583/586)
  - is_pauli_sentence (lines 592–596, branch 594)
"""
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, LinearCombination, SProd, Sum, Prod

def _build_identity_2x2():
    return np.eye(2, dtype=complex)

def _build_x_matrix():
    return np.array([[0, 1], [1, 0]], dtype=complex)

def _build_y_matrix():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def _build_z_matrix():
    return np.array([[1, 0], [0, -1]], dtype=complex)

def _build_4x4_hermitian():
    """A known Hermitian matrix whose Pauli decomposition we can verify."""
    A = np.array([[-2, -2 + 1j, -2, -2], [-2 - 1j, 0, 0, -1], [-2, 0, -2, -1], [-2, -1, -1, 0]], dtype=complex)
    return A

def _ps_to_matrix(ps, wire_order):
    """Reconstruct a dense matrix from a PauliSentence for verification."""
    n = len(wire_order)
    dim = 2 ** n
    mat = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * qml.matrix(pw.operation(), wire_order=wire_order)
    return mat

def test_pauli_decompose_identity_2x2_returns_linear_combination_s0_1():
    H = _build_identity_2x2()
    result = pauli_decompose(H)
    assert isinstance(result, LinearCombination)

def test_pauli_decompose_identity_2x2_coefficients_s0_2():
    H = _build_identity_2x2()
    result = pauli_decompose(H)
    coeffs, ops = result.terms()
    assert len(coeffs) == 1
    assert abs(coeffs[0] - 1.0) < 1e-10
    assert isinstance(ops[0], Identity)

def test_pauli_decompose_x_matrix_exact_s0_3():
    H = _build_x_matrix()
    result = pauli_decompose(H)
    coeffs, ops = result.terms()
    assert len(coeffs) == 1
    assert abs(coeffs[0] - 1.0) < 1e-10
    assert isinstance(ops[0], PauliX)

def test_pauli_decompose_y_matrix_exact_s0_4():
    H = _build_y_matrix()
    result = pauli_decompose(H)
    coeffs, ops = result.terms()
    assert len(coeffs) == 1
    assert abs(coeffs[0] - 1.0) < 1e-10
    assert isinstance(ops[0], PauliY)

def test_pauli_decompose_z_matrix_exact_s0_5():
    H = _build_z_matrix()
    result = pauli_decompose(H)
    coeffs, ops = result.terms()
    assert len(coeffs) == 1
    assert abs(coeffs[0] - 1.0) < 1e-10
    assert isinstance(ops[0], PauliZ)

def test_pauli_decompose_pauli_flag_returns_pauli_sentence_s0_6():
    H = _build_identity_2x2()
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)

def test_pauli_decompose_pauli_flag_identity_coefficient_s0_7():
    H = _build_identity_2x2()
    result = pauli_decompose(H, pauli=True)
    assert len(result) == 1
    (pw, coeff), = result.items()
    assert isinstance(pw, PauliWord)
    assert abs(coeff - 1.0) < 1e-10

def test_pauli_decompose_x_pauli_flag_s0_8():
    H = _build_x_matrix()
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    (pw, coeff), = result.items()
    assert pw[0] == 'X'
    assert abs(coeff - 1.0) < 1e-10

def test_pauli_decompose_hide_identity_pauli_flag_s0_9():
    H = np.array([[1, 1], [1, -1]], dtype=complex)
    ps = pauli_decompose(H, hide_identity=True, pauli=True)
    assert isinstance(ps, PauliSentence)
    for pw in ps:
        assert len(pw) > 0

def test_pauli_decompose_wire_order_custom_wires_s0_10():
    H = _build_z_matrix()
    result = pauli_decompose(H, wire_order=['a'])
    coeffs, ops = result.terms()
    assert ops[0].wires.tolist() == ['a']

def test_pauli_decompose_wire_order_two_qubit_s0_11():
    A = _build_4x4_hermitian()
    result = pauli_decompose(A, wire_order=[2, 3])
    for op in result.ops:
        for w in op.wires:
            assert w in [2, 3]

def test_pauli_decompose_4x4_reconstruction_s0_12():
    A = _build_4x4_hermitian()
    result = pauli_decompose(A)
    reconstructed = qml.matrix(result, wire_order=[0, 1])
    assert np.allclose(reconstructed, A, atol=1e-10)

def test_pauli_decompose_4x4_pauli_reconstruction_s0_13():
    A = _build_4x4_hermitian()
    ps = pauli_decompose(A, pauli=True)
    reconstructed = _ps_to_matrix(ps, wire_order=[0, 1])
    assert np.allclose(reconstructed, A, atol=1e-10)

def test_pauli_decompose_4x4_known_coefficient_s0_14():
    A = _build_4x4_hermitian()
    ps = pauli_decompose(A, pauli=True)
    identity_pw = PauliWord({})
    assert identity_pw in ps
    assert abs(ps[identity_pw] - -1.0) < 1e-10

def test_pauli_decompose_sparse_identity_s0_15():
    H_sparse = sps.eye(2, format='csr', dtype=complex)
    result = pauli_decompose(H_sparse)
    assert isinstance(result, LinearCombination)
    coeffs, ops = result.terms()
    assert len(coeffs) == 1
    assert abs(coeffs[0] - 1.0) < 1e-10

def test_pauli_decompose_sparse_z_matrix_s0_16():
    H_sparse = sps.diags([1, -1], dtype=complex, format='csr')
    result = pauli_decompose(H_sparse)
    coeffs, ops = result.terms()
    assert len(coeffs) == 1
    assert abs(coeffs[0] - 1.0) < 1e-10
    assert isinstance(ops[0], PauliZ)

def test_pauli_decompose_sparse_pauli_flag_s0_17():
    H_sparse = sps.eye(2, format='csr', dtype=complex)
    result = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1

def test_pauli_decompose_sparse_reconstruction_4x4_s0_18():
    A = _build_4x4_hermitian()
    A_sparse = sps.csr_matrix(A)
    result = pauli_decompose(A_sparse)
    reconstructed = qml.matrix(result, wire_order=[0, 1])
    assert np.allclose(reconstructed, A, atol=1e-10)

def test_pauli_decompose_non_hermitian_check_disabled_s0_19():
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    result = pauli_decompose(H, check_hermitian=False)
    assert isinstance(result, LinearCombination)

def test_pauli_decompose_non_hermitian_check_enabled_raises_s0_20():
    H = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(H, check_hermitian=True)

def test_pauli_decompose_sparse_non_square_raises_s0_21():
    H = sps.eye(2, 4, format='csr')
    with pytest.raises(ValueError, match='[Ss]quare'):
        pauli_decompose(H)

def test_pauli_decompose_non_power_of_two_raises_s0_22():
    H = np.eye(3, dtype=complex)
    with pytest.raises((ValueError, Exception)):
        pauli_decompose(H)

def test_pauli_decompose_3qubit_identity_reconstruction_s0_23():
    H = np.eye(8, dtype=complex)
    result = pauli_decompose(H)
    reconstructed = qml.matrix(result, wire_order=[0, 1, 2])
    assert np.allclose(reconstructed, H, atol=1e-10)

def test_pauli_decompose_3qubit_pauli_sentence_reconstruction_s0_24():
    rng = np.random.default_rng(42)
    M = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    H = M + M.conj().T
    ps = pauli_decompose(H, pauli=True)
    reconstructed = _ps_to_matrix(ps, wire_order=[0, 1, 2])
    assert np.allclose(reconstructed, H, atol=1e-10)

def test_pauli_sentence_from_pauli_word_wraps_in_sentence_s0_25():
    pw = PauliWord({0: 'X'})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    assert result[pw] == 1.0

def test_pauli_sentence_from_empty_pauli_word_s0_26():
    pw = PauliWord({})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert result[pw] == 1.0

def test_pauli_sentence_from_pauli_sentence_returns_same_s0_27():
    pw = PauliWord({0: 'Z'})
    ps = PauliSentence({pw: 2.5})
    result = pauli_sentence(ps)
    assert result is ps

def test_pauli_sentence_from_pauli_sentence_preserves_coefficients_s0_28():
    pw1 = PauliWord({0: 'X'})
    pw2 = PauliWord({0: 'Z'})
    ps = PauliSentence({pw1: 1.0, pw2: -0.5})
    result = pauli_sentence(ps)
    assert abs(result[pw1] - 1.0) < 1e-12
    assert abs(result[pw2] - -0.5) < 1e-12

def test_pauli_sentence_from_pauli_x_op_s0_29():
    op = PauliX(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'X'})
    assert pw in result
    assert abs(result[pw] - 1.0) < 1e-12

def test_pauli_sentence_from_pauli_y_op_s0_30():
    op = PauliY(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'Y'})
    assert pw in result
    assert abs(result[pw] - 1.0) < 1e-12

def test_pauli_sentence_from_pauli_z_op_s0_31():
    op = PauliZ(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'Z'})
    assert pw in result
    assert abs(result[pw] - 1.0) < 1e-12

def test_pauli_sentence_from_identity_op_s0_32():
    op = Identity(0)
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)

def test_pauli_sentence_from_sprod_s0_33():
    op = SProd(3.0, PauliX(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'X'})
    assert pw in result
    assert abs(result[pw] - 3.0) < 1e-12

def test_pauli_sentence_from_sum_of_paulis_s0_34():
    op = Sum(PauliX(0), PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 2
    assert abs(result[PauliWord({0: 'X'})] - 1.0) < 1e-12
    assert abs(result[PauliWord({0: 'Z'})] - 1.0) < 1e-12

def test_pauli_sentence_from_prod_of_paulis_s0_35():
    op = Prod(PauliX(0), PauliZ(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'Y'})
    assert pw in result
    assert abs(abs(result[pw]) - 1.0) < 1e-12

def test_pauli_sentence_fallback_linear_combination_s0_36():
    H = qml.Hamiltonian([0.5, -0.3], [PauliZ(0), PauliX(1)])
    result = pauli_sentence(H)
    assert isinstance(result, PauliSentence)
    assert abs(result[PauliWord({0: 'Z'})] - 0.5) < 1e-12
    assert abs(result[PauliWord({1: 'X'})] - -0.3) < 1e-12

def test_is_pauli_sentence_pauli_x_true_s0_37():
    op = PauliX(0)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_pauli_y_true_s0_38():
    assert is_pauli_sentence(PauliY(1)) is True

def test_is_pauli_sentence_pauli_z_true_s0_39():
    assert is_pauli_sentence(PauliZ(0)) is True

def test_is_pauli_sentence_identity_true_s0_40():
    assert is_pauli_sentence(Identity(0)) is True

def test_is_pauli_sentence_sprod_true_s0_41():
    op = SProd(2.0, PauliZ(0))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_sum_true_s0_42():
    op = Sum(PauliX(0), PauliZ(0))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_prod_true_s0_43():
    op = Prod(PauliX(0), PauliY(1))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_non_pauli_op_false_s0_44():
    op = qml.Hadamard(0)
    assert is_pauli_sentence(op) is False

def test_is_pauli_sentence_rx_false_s0_45():
    op = qml.RX(0.5, 0)
    assert is_pauli_sentence(op) is False

def test_is_pauli_sentence_cnot_false_s0_46():
    op = qml.CNOT(wires=[0, 1])
    assert is_pauli_sentence(op) is False

def test_pauli_decompose_coefficients_are_real_for_hermitian_s0_47():
    rng = np.random.default_rng(42)
    M = rng.standard_normal((4, 4))
    H = M + M.T
    result = pauli_decompose(H)
    coeffs, _ = result.terms()
    for c in coeffs:
        assert abs(c.imag) < 1e-10, f'Non-real coefficient {c}'

def test_pauli_decompose_sum_of_squares_of_coeffs_matches_frobenius_s0_48():
    H = _build_4x4_hermitian()
    ps = pauli_decompose(H, pauli=True)
    n = 2
    frobenius_sq = np.linalg.norm(H, 'fro') ** 2
    coeff_sq_sum = sum((abs(c) ** 2 for c in ps.values()))
    assert abs(2 ** n * coeff_sq_sum - frobenius_sq) < 1e-08

def test_pauli_decompose_traceless_matrix_no_identity_term_s0_49():
    H = _build_x_matrix()
    ps = pauli_decompose(H, pauli=True)
    identity_pw = PauliWord({})
    if identity_pw in ps:
        assert abs(ps[identity_pw]) < 1e-12

def test_pauli_decompose_scaled_matrix_scales_coefficients_s0_50():
    H = _build_z_matrix()
    scale = 3.7
    result_orig = pauli_decompose(H, pauli=True)
    result_scaled = pauli_decompose(scale * H, pauli=True)
    for pw in result_orig:
        assert abs(result_scaled[pw] - scale * result_orig[pw]) < 1e-10

def test_pauli_decompose_sparse_and_dense_agree_s0_51():
    A = _build_4x4_hermitian()
    A_sparse = sps.csr_matrix(A)
    ps_dense = pauli_decompose(A, pauli=True)
    ps_sparse = pauli_decompose(A_sparse, pauli=True)
    for pw in ps_dense:
        assert abs(ps_dense[pw] - ps_sparse.get(pw, 0.0)) < 1e-10

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, LinearCombination, SProd, Sum, Prod

def _sparse_from_dense(mat):
    return sps.csr_matrix(mat)

def test_pauli_sentence_dispatches_to_private_fallback_for_non_pauli_operator_s1_1():
    """An object exposing ``pauli_rep = None`` must reach the ``_pauli_sentence`` fallback."""

    class _NoPauliRep:
        pauli_rep = None
    with pytest.raises(Exception):
        pauli_sentence(_NoPauliRep())

def test_pauli_sentence_passthrough_identity_for_pauli_sentence_s1_2():
    """A PauliSentence input is returned unchanged (same object)."""
    ps = PauliSentence({PauliWord({PauliX(0): 1.0}): 2.5})
    assert pauli_sentence(ps) is ps

def test_pauli_sentence_pauli_word_wrapped_with_unit_coefficient_s1_3():
    """A bare PauliWord is wrapped into a PauliSentence with coefficient 1.0."""
    pw = PauliWord({PauliX(0): 1.0, PauliZ(1): 1.0})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    assert result[pw] == pytest.approx(1.0)

def test_validate_inputs_rejects_non_square_shape_s1_4():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_inputs_rejects_non_power_of_two_dimension_s1_5():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_inputs_rejects_empty_sparse_matrix_s1_6():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_inputs_rejects_incompatible_wire_order_s1_7():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_inputs_normalizes_wire_order_and_qubit_count_s1_8():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]
    num_qubits2, wire_order2 = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=['a'])
    assert num_qubits2 == 1
    assert list(wire_order2) == ['a']

def test_sparse_decompose_rejects_non_square_matrix_s1_9():
    bad = sps.csr_matrix(np.ones((2, 4)))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(bad)

def test_sparse_decompose_rejects_non_power_of_two_without_padding_s1_10():
    mat = np.array([[1.0, 0.5], [0.5, 1.0]])
    a = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 3.0]])
    sp = sps.csr_matrix(a)
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(sp)

def test_sparse_decompose_rejects_empty_matrix_s1_11():
    sp = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(sp)

def test_sparse_decompose_pauli_flag_returns_word_specs_s1_12():
    mat = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    sp = sps.csr_matrix(mat)
    coeffs, terms = _generalized_pauli_decompose_sparse(sp, pauli=True)
    assert len(terms) == 2
    for term in terms:
        assert isinstance(term, list)
        for char, wire in term:
            assert char in ('I', 'X', 'Y', 'Z')
            assert wire == 0

def test_sparse_decompose_custom_wire_order_used_in_terms_s1_13():
    sp = sps.csr_matrix(np.eye(4))
    coeffs, terms = _generalized_pauli_decompose_sparse(sp, wire_order=['a', 'b'], pauli=True)
    for term in terms:
        for char, wire in term:
            assert wire in ('a', 'b')

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, LinearCombination, SProd, Sum, Prod

def _sparse_from_dense_s2(mat):
    return sps.csr_matrix(mat)

def test_pauli_sentence_dispatches_to_private_fallback_for_non_pauli_operator_s2_1():
    """An object exposing ``pauli_rep = None`` must reach the ``_pauli_sentence`` fallback."""

    class _NoPauliRep:
        pauli_rep = None
    with pytest.raises(Exception):
        pauli_sentence(_NoPauliRep())

def test_pauli_sentence_passthrough_identity_for_pauli_sentence_s2_2():
    """A PauliSentence input is returned unchanged (same object)."""
    ps = PauliSentence({PauliWord({PauliX(0): 1.0}): 2.5})
    assert pauli_sentence(ps) is ps

def test_pauli_sentence_pauli_word_wrapped_with_unit_coefficient_s2_3():
    """A bare PauliWord is wrapped into a PauliSentence with coefficient 1.0."""
    pw = PauliWord({PauliX(0): 1.0, PauliZ(1): 1.0})
    result = pauli_sentence(pw)
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    assert result[pw] == pytest.approx(1.0)

def test_validate_inputs_rejects_non_square_shape_s2_4():
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_validate_inputs_rejects_non_power_of_two_dimension_s2_5():
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_validate_inputs_rejects_empty_sparse_matrix_s2_6():
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_inputs_rejects_incompatible_wire_order_s2_7():
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_validate_inputs_normalizes_wire_order_and_qubit_count_s2_8():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]
    num_qubits2, wire_order2 = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=['a'])
    assert num_qubits2 == 1
    assert list(wire_order2) == ['a']

def test_sparse_decompose_rejects_non_square_matrix_s2_9():
    bad = sps.csr_matrix(np.ones((2, 4)))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(bad)

def test_sparse_decompose_rejects_non_power_of_two_without_padding_s2_10():
    a = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 3.0]])
    sp = sps.csr_matrix(a)
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(sp)

def test_sparse_decompose_rejects_empty_matrix_s2_11():
    sp = sps.csr_matrix((0, 0))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(sp)

def test_sparse_decompose_pauli_flag_returns_word_specs_s2_12():
    mat = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    sp = sps.csr_matrix(mat)
    coeffs, terms = _generalized_pauli_decompose_sparse(sp, pauli=True)
    assert len(terms) == 2
    for term in terms:
        assert isinstance(term, list)
        for item in term:
            assert isinstance(item, tuple) and len(item) == 2
            ch, wire = item
            assert ch in ('I', 'X', 'Y', 'Z')
            assert wire == 0

def test_sparse_decompose_hide_identity_drops_identity_factors_s2_13():
    Zm = np.array([[1, 0], [0, -1]], dtype=complex)
    Im = np.eye(2, dtype=complex)
    mat = np.kron(Zm, Im)
    sp = sps.csr_matrix(mat)
    coeffs_full, terms_full = _generalized_pauli_decompose_sparse(sp, wire_order=[0, 1])
    coeffs_hidden, terms_hidden = _generalized_pauli_decompose_sparse(sp, wire_order=[0, 1], hide_identity=True)
    nz = [i for i, c in enumerate(coeffs_full) if abs(c) > 1e-09]
    assert len(nz) == 1
    for term in terms_hidden:
        if isinstance(term, list):
            chars = [ch for ch, _ in term]
            assert 'I' not in chars or len(chars) == 0
        else:
            pass

def test_sparse_decompose_custom_wire_order_used_in_terms_s2_14():
    sp = sps.csr_matrix(np.eye(4))
    coeffs, terms = _generalized_pauli_decompose_sparse(sp, wire_order=['a', 'b'], pauli=True)
    for term in terms:
        for item in term:
            assert isinstance(item, tuple) and len(item) == 2
            _, wire = item
            assert wire in ('a', 'b')

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, LinearCombination, SProd, Sum

def _build_identity_2x2_s3():
    return np.eye(2, dtype=complex)

def _build_x_matrix_s3():
    return np.array([[0, 1], [1, 0]], dtype=complex)

def _build_y_matrix_s3():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def _build_z_matrix_s3():
    return np.array([[1, 0], [0, -1]], dtype=complex)

def _build_4x4_hermitian_s3():
    """A known Hermitian matrix whose Pauli decomposition we can verify."""
    A = np.array([[-2, -2 + 1j, -2, -2], [-2 - 1j, 0, 0, -1], [-2, 0, -2, -1], [-2, -1, -1, 0]], dtype=complex)
    return A

def _ps_to_matrix_s3(ps, wire_order):
    """Convert PauliSentence to matrix for verification."""
    if isinstance(ps, PauliSentence):
        ps = ps.to_linear_combination()
    if isinstance(ps, LinearCombination):
        return ps.matrix(wire_order=wire_order)
    return None

class TestPauliDecomposeSparse:
    """Tests for sparse matrix decomposition covering _generalized_pauli_decompose_sparse."""

    def test_pauli_decompose_sparse_identity(self):
        """Test sparse decomposition of identity matrix."""
        sparse_I = sps.eye(2, format='csr', dtype=complex)
        result = pauli_decompose(sparse_I)
        assert isinstance(result, LinearCombination)
        assert len(result.ops) == 1
        assert isinstance(result.ops[0], Identity)
        assert np.allclose(result.coeffs, [1.0])
        recon = result.matrix()
        expected = sps.eye(2, dtype=complex).toarray()
        assert np.allclose(recon, expected)
    'Tests for sparse matrix decomposition covering _generalized_pauli_decompose_sparse.'

    def test_pauli_decompose_sparse_pauli_x(self):
        """Test sparse decomposition of PauliX matrix."""
        sparse_X = sps.csr_matrix(_build_x_matrix_s3())
        result = pauli_decompose(sparse_X)
        assert isinstance(result, LinearCombination)
        assert len(result.ops) == 1
        assert isinstance(result.ops[0], PauliX)
        assert np.allclose(result.coeffs, [1.0])
        recon = result.matrix()
        assert np.allclose(recon, _build_x_matrix_s3())
    'Tests for sparse matrix decomposition covering _generalized_pauli_decompose_sparse.'

    def test_pauli_decompose_sparse_pauli_y(self):
        """Test sparse decomposition of PauliY matrix."""
        sparse_Y = sps.csr_matrix(_build_y_matrix_s3())
        result = pauli_decompose(sparse_Y)
        assert isinstance(result, LinearCombination)
        assert len(result.ops) == 1
        assert isinstance(result.ops[0], PauliY)
        assert np.allclose(result.coeffs, [1.0])
        recon = result.matrix()
        assert np.allclose(recon, _build_y_matrix_s3())
    'Tests for sparse matrix decomposition covering _generalized_pauli_decompose_sparse.'

    def test_pauli_decompose_sparse_pauli_z(self):
        """Test sparse decomposition of PauliZ matrix."""
        sparse_Z = sps.csr_matrix(_build_z_matrix_s3())
        result = pauli_decompose(sparse_Z)
        assert isinstance(result, LinearCombination)
        assert len(result.ops) == 1
        assert isinstance(result.ops[0], PauliZ)
        assert np.allclose(result.coeffs, [1.0])
        recon = result.matrix()
        assert np.allclose(recon, _build_z_matrix_s3())
    'Tests for sparse matrix decomposition covering _generalized_pauli_decompose_sparse.'

    def test_pauli_decompose_sparse_2qubit_hamiltonian(self):
        """Test sparse decomposition of 2-qubit Hamiltonian."""
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        ZtZ = np.kron(Z, Z)
        XtY = np.kron(X, Y)
        H = 0.5 * ZtZ + 0.3 * XtY
        sparse_H = sps.csr_matrix(H)
        result = pauli_decompose(sparse_H)
        assert isinstance(result, LinearCombination)
        assert len(result.ops) == 2
        assert np.allclose(result.coeffs, [0.5, 0.3])
        recon = result.matrix(wire_order=[0, 1])
        assert np.allclose(recon, H)
    'Tests for sparse matrix decomposition covering _generalized_pauli_decompose_sparse.'

    def test_pauli_decompose_sparse_non_hermitian_raises(self):
        """Test that non-Hermitian sparse matrix raises ValueError."""
        data = np.array([1.0, 1.0], dtype=complex)
        rows = np.array([0, 1])
        cols = np.array([0, 0])
        sparse_H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
        with pytest.raises(ValueError, match='The matrix is not Hermitian'):
            pauli_decompose(sparse_H)

class TestCheckHermitianSparse:
    """Tests for _check_hermitian_sparse function covering uncovered branch."""

    def test_check_hermitian_sparse_non_hermitian_raises(self):
        """Test that non-Hermitian sparse matrix raises ValueError."""
        data = np.array([1.0, 1.0], dtype=complex)
        rows = np.array([0, 1])
        cols = np.array([0, 0])
        sparse_H = sps.csr_matrix((data, (rows, cols)), shape=(2, 2))
        from pennylane.pauli.conversion import _check_hermitian_sparse
        with pytest.raises(ValueError, match='The matrix is not Hermitian'):
            _check_hermitian_sparse(sparse_H)

class TestSProdPauliSentence:
    """Tests for SProd handling in pauli_sentence covering missing lines."""

    def test_pauli_sentence_sprod_pauli_x(self):
        """Test pauli_sentence with SProd(PauliX)."""
        op = SProd(1.5, PauliX(wires=[0]))
        result = pauli_sentence(op)
        assert isinstance(result, PauliSentence)
        assert len(result) == 1
        x_word = PauliWord({0: 'X'})
        assert x_word in result
        assert np.allclose(result[x_word], 1.5)
    'Tests for SProd handling in pauli_sentence covering missing lines.'

    def test_pauli_sentence_sprod_pauli_y(self):
        """Test pauli_sentence with SProd(PauliY)."""
        op = SProd(-0.7, PauliY(wires=[1]))
        result = pauli_sentence(op)
        assert isinstance(result, PauliSentence)
        assert len(result) == 1
        y_word = PauliWord({1: 'Y'})
        assert y_word in result
        assert np.allclose(result[y_word], -0.7)
    'Tests for SProd handling in pauli_sentence covering missing lines.'

    def test_pauli_sentence_sprod_pauli_z(self):
        """Test pauli_sentence with SProd(PauliZ)."""
        op = SProd(3.0, PauliZ(wires=[0]))
        result = pauli_sentence(op)
        assert isinstance(result, PauliSentence)
        assert len(result) == 1
        z_word = PauliWord({0: 'Z'})
        assert z_word in result
        assert np.allclose(result[z_word], 3.0)
    'Tests for SProd handling in pauli_sentence covering missing lines.'

    def test_pauli_sentence_sprod_complex_coefficient(self):
        """Test pauli_sentence with SProd with complex coefficient."""
        op = SProd(1.0 + 2j, PauliX(wires=[0]))
        result = pauli_sentence(op)
        assert isinstance(result, PauliSentence)
        assert len(result) == 1
        x_word = PauliWord({0: 'X'})
        assert x_word in result
        assert np.allclose(result[x_word], 1.0 + 2j)

class TestIsPauliSentence:
    """Tests for is_pauli_sentence function."""

    def test_is_pauli_sentence_pauli_word(self):
        """Test is_pauli_sentence with PauliWord."""
        pw = PauliWord({0: 'X', 1: 'Y'})
        assert is_pauli_sentence(pw) is True
    'Tests for is_pauli_sentence function.'

    def test_is_pauli_sentence_pauli_sentence(self):
        """Test is_pauli_sentence with PauliSentence."""
        ps = PauliSentence({PauliWord({0: 'Z'}): 1.5, PauliWord({1: 'X'}): 0.3})
        assert is_pauli_sentence(ps) is True
    'Tests for is_pauli_sentence function.'

    def test_is_pauli_sentence_linear_combination(self):
        """Test is_pauli_sentence with LinearCombination."""
        lc = LinearCombination([1.0, 2.0], [PauliX(wires=[0]), PauliZ(wires=[1])])
        assert is_pauli_sentence(lc) is True

class TestIntegration:
    """Integration tests covering multiple scenarios."""

    def test_decompose_and_reconstruct_sparse_identity(self):
        """End-to-end test: decompose sparse identity, reconstruct, verify."""
        sparse_I = sps.eye(4, format='csr', dtype=complex)
        result = pauli_decompose(sparse_I, wire_order=[0, 1])
        recon = result.matrix(wire_order=[0, 1])
        expected = sparse_I.toarray()
        assert np.allclose(recon, expected)
    'Integration tests covering multiple scenarios.'

    def test_decompose_sparse_3qubit_state(self):
        """Test decomposition of 3-qubit Hamiltonian."""
        np.random.seed(42)
        dim = 8
        A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
        H = (A + A.conj().T) / 2
        sparse_H = sps.csr_matrix(H)
        result = pauli_decompose(sparse_H)
        recon = result.matrix()
        assert np.allclose(recon, H)
    'Integration tests covering multiple scenarios.'

    def test_sparse_vs_dense_decomposition_consistency(self):
        """Verify sparse and dense decompositions give same results."""
        H_dense = _build_4x4_hermitian_s3()
        H_sparse = sps.csr_matrix(H_dense)
        result_dense = pauli_decompose(H_dense)
        result_sparse = pauli_decompose(H_sparse)
        recon_dense = result_dense.matrix()
        recon_sparse = result_sparse.matrix()
        assert np.allclose(recon_dense, recon_sparse)
        assert np.allclose(recon_dense, H_dense)
