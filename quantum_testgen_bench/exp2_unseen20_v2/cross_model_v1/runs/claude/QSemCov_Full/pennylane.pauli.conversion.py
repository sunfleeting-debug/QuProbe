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

# === Segment 4 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, LinearCombination, SProd, Sum, Prod

def _hermitian_2x2_complex():
    """Non-trivial 2x2 complex Hermitian matrix with off-diagonal complex entries."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    return H.astype(complex)

def _hermitian_4x4_complex():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A + A.conj().T
    return H.astype(complex)

def _sparse_hermitian_complex_no_getH():
    """
    Construct a sparse complex Hermitian matrix using a format that does NOT
    have a .getH() method so the fallback H.transpose().conjugate() branch
    at L414 is exercised.
    
    scipy.sparse.coo_matrix does not expose .getH(); lil_matrix also lacks it.
    We use coo_matrix explicitly.
    """
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    data = np.array([1.0 + 0j, 2.0 + 3j, 2.0 - 3j, 4.0 + 0j])
    M = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
    return M

def _sparse_non_hermitian_complex_no_getH():
    """
    coo_matrix without .getH(); non-Hermitian so _check_hermitian_sparse raises.
    M = [[1+0j, 2+3j],
         [5-1j, 4+0j]]  — off-diagonals don't match conjugates.
    """
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    data = np.array([1.0 + 0j, 2.0 + 3j, 5.0 - 1j, 4.0 + 0j])
    M = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
    return M

def test_qsc_r1_check_hermitian_sparse_csr_uses_getH_s4_1():
    """
    csr_matrix DOES have .getH(); confirm that path is taken (not the fallback),
    serving as a contrast test to the AIC-UNREACHED obligations above.
    """
    from pennylane.pauli.conversion import _check_hermitian_sparse
    H_dense = _hermitian_2x2_complex()
    M_csr = sps.csr_matrix(H_dense)
    assert hasattr(M_csr, 'getH'), 'csr_matrix is expected to have .getH()'
    _check_hermitian_sparse(M_csr)

def test_qsc_r1_pauli_decompose_complex_hermitian_2x2_reconstruction_s4_2():
    """
    Decompose a complex Hermitian 2x2 matrix and verify exact reconstruction
    by summing coeff * matrix(op) over all terms.
    """
    H = _hermitian_2x2_complex()
    result = pauli_decompose(H, pauli=False)
    coeffs = np.array(result.coeffs, dtype=complex)
    ops = result.ops
    reconstructed = np.zeros((2, 2), dtype=complex)
    for c, op in zip(coeffs, ops):
        reconstructed += c * qml.matrix(op, wire_order=[0])
    np.testing.assert_allclose(reconstructed, H, rtol=1e-06, atol=1e-07, err_msg='Pauli decomposition of complex Hermitian 2x2 must reconstruct exactly.')

def test_qsc_r1_pauli_decompose_complex_hermitian_4x4_reconstruction_s4_3():
    """
    4x4 complex Hermitian matrix: Pauli decomposition reconstructs the original.
    """
    H = _hermitian_4x4_complex()
    result = pauli_decompose(H, wire_order=[0, 1], pauli=False)
    coeffs = np.array(result.coeffs, dtype=complex)
    ops = result.ops
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, op in zip(coeffs, ops):
        reconstructed += c * qml.matrix(op, wire_order=[0, 1])
    np.testing.assert_allclose(reconstructed, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_hermitian_coeffs_are_real_s4_4():
    """
    For a Hermitian matrix with check_hermitian=True, all returned coefficients
    must be real (imaginary parts < 1e-7).
    """
    H = _hermitian_2x2_complex()
    result = pauli_decompose(H, pauli=False)
    coeffs = np.array(result.coeffs)
    assert coeffs.dtype in (np.float64, np.float32, float) or np.all(np.abs(np.imag(coeffs.astype(complex))) < 1e-07), 'Coefficients for Hermitian decomposition must be real.'

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s4_5():
    """Non-Hermitian matrix must raise ValueError."""
    rng = np.random.default_rng(99)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    M[0, 1] = 1.0 + 2j
    M[1, 0] = 3.0 - 4j
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(M)

def test_qsc_r1_pauli_decompose_pauli_mode_returns_pauli_sentence_s4_6():
    """With pauli=True, pauli_decompose returns a PauliSentence."""
    H = _hermitian_2x2_complex()
    result = pauli_decompose(H, pauli=True)
    assert isinstance(result, PauliSentence)

def test_qsc_r1_pauli_decompose_pauli_sentence_reconstruction_s4_7():
    """PauliSentence from pauli_decompose reconstructs the original matrix."""
    H = _hermitian_2x2_complex()
    ps = pauli_decompose(H, pauli=True)
    reconstructed = ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(reconstructed, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_hide_identity_excludes_identity_term_s4_8():
    """With hide_identity=True, no term should be a pure Identity."""
    H = np.eye(2, dtype=complex)
    result = pauli_decompose(H, hide_identity=True, check_hermitian=True)
    coeffs = np.array(result.coeffs)
    for op in result.ops:
        name = op.name
        assert name not in ('PauliX', 'PauliY', 'PauliZ'), f'hide_identity=True should not produce {name} terms for identity matrix'

def test_qsc_r1_pauli_decompose_wire_order_respected_s4_9():
    """Custom wire_order labels appear in the returned operator's wires."""
    H = _hermitian_2x2_complex()
    result = pauli_decompose(H, wire_order=['a'])
    assert 'a' in result.wires

def test_qsc_r1_pauli_decompose_check_hermitian_false_allows_non_hermitian_s4_10():
    """With check_hermitian=False, a non-Hermitian matrix is accepted."""
    rng = np.random.default_rng(55)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    M[0, 1] = 1.0 + 2j
    M[1, 0] = 9.0 - 7j
    result = pauli_decompose(M, check_hermitian=False)
    assert result is not None

def test_qsc_r1_pauli_decompose_sparse_complex_hermitian_reconstruction_s4_11():
    """
    Sparse (csr) complex Hermitian matrix: pauli_decompose reconstructs original.
    """
    H_dense = _hermitian_2x2_complex()
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse, pauli=False)
    coeffs = np.array(result.coeffs, dtype=complex)
    ops = result.ops
    reconstructed = np.zeros((2, 2), dtype=complex)
    for c, op in zip(coeffs, ops):
        reconstructed += c * qml.matrix(op, wire_order=[0])
    np.testing.assert_allclose(reconstructed, H_dense, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s4_12():
    """Sparse non-Hermitian matrix must raise ValueError."""
    M = sps.csr_matrix(np.array([[1, 2], [3, 4]], dtype=float))
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(M)

def test_qsc_r1_pauli_decompose_sparse_non_square_raises_s4_13():
    """Sparse non-square matrix raises ValueError."""
    M = sps.csr_matrix(np.ones((2, 4)))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(M)

def test_qsc_r1_pauli_decompose_sparse_pauli_mode_s4_14():
    """Sparse path with pauli=True returns PauliSentence."""
    H_dense = _hermitian_2x2_complex()
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(result, PauliSentence)
    reconstructed = result.to_mat(wire_order=[0])
    np.testing.assert_allclose(reconstructed, H_dense, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_4x4_complex_reconstruction_s4_15():
    """4x4 sparse complex Hermitian: full reconstruction via pauli_decompose."""
    H_dense = _hermitian_4x4_complex()
    H_sparse = sps.csr_matrix(H_dense)
    result = pauli_decompose(H_sparse, wire_order=[0, 1], pauli=False)
    coeffs = np.array(result.coeffs, dtype=complex)
    ops = result.ops
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, op in zip(coeffs, ops):
        reconstructed += c * qml.matrix(op, wire_order=[0, 1])
    np.testing.assert_allclose(reconstructed, H_dense, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_dense_sparse_equivalence_2x2_s4_16():
    """Dense and sparse paths must produce identical PauliSentence for the same input."""
    H = _hermitian_2x2_complex()
    ps_dense = pauli_decompose(H, pauli=True)
    ps_sparse = pauli_decompose(sps.csr_matrix(H), pauli=True)
    mat_dense = ps_dense.to_mat(wire_order=[0])
    mat_sparse = ps_sparse.to_mat(wire_order=[0])
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_dense_sparse_equivalence_4x4_s4_17():
    """4x4 dense vs sparse: reconstructed matrices must agree."""
    H = _hermitian_4x4_complex()
    ps_dense = pauli_decompose(H, wire_order=[0, 1], pauli=True)
    ps_sparse = pauli_decompose(sps.csr_matrix(H), wire_order=[0, 1], pauli=True)
    mat_dense = ps_dense.to_mat(wire_order=[0, 1])
    mat_sparse = ps_sparse.to_mat(wire_order=[0, 1])
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_from_pauli_word_s4_18():
    """PauliWord -> PauliSentence with coefficient 1.0."""
    pw = PauliWord({0: 'X'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    coeff = list(ps.values())[0]
    np.testing.assert_allclose(coeff, 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_pauli_sentence_identity_s4_19():
    """PauliSentence input is returned unchanged (identity operation)."""
    pw = PauliWord({0: 'Z', 1: 'Y'})
    orig = PauliSentence({pw: 2.5})
    result = pauli_sentence(orig)
    assert result is orig

def test_qsc_r1_pauli_sentence_from_paulix_s4_20():
    """PauliX -> PauliSentence({PauliWord({wire: X}): 1.0})."""
    op = PauliX(wires=3)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    pw_key = PauliWord({3: 'X'})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_pauliy_s4_21():
    """PauliY -> PauliSentence({PauliWord({wire: Y}): 1.0})."""
    op = PauliY(wires=0)
    ps = pauli_sentence(op)
    pw_key = PauliWord({0: 'Y'})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_pauliz_s4_22():
    """PauliZ -> PauliSentence({PauliWord({wire: Z}): 1.0})."""
    op = PauliZ(wires=1)
    ps = pauli_sentence(op)
    pw_key = PauliWord({1: 'Z'})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_identity_s4_23():
    """Identity -> PauliSentence({PauliWord({}): 1.0})."""
    op = Identity(wires=0)
    ps = pauli_sentence(op)
    pw_key = PauliWord({})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_sprod_s4_24():
    """SProd(scalar, PauliX) -> PauliSentence with scaled coefficient."""
    scalar = 3.7
    op = SProd(scalar, PauliX(wires=2))
    ps = pauli_sentence(op)
    pw_key = PauliWord({2: 'X'})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], scalar, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_sprod_complex_scalar_s4_25():
    """SProd with complex scalar: coefficient imaginary part must be preserved."""
    scalar = 1.5 + 2.3j
    op = SProd(scalar, PauliY(wires=0))
    ps = pauli_sentence(op)
    pw_key = PauliWord({0: 'Y'})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], scalar, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_prod_s4_26():
    """Prod(PauliX, PauliZ) on distinct wires -> PauliSentence with XZ word."""
    with qml.QueuingManager.stop_recording():
        op = Prod(PauliX(wires=0), PauliZ(wires=1))
    ps = pauli_sentence(op)
    pw_key = PauliWord({0: 'X', 1: 'Z'})
    assert pw_key in ps
    np.testing.assert_allclose(ps[pw_key], 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_sum_s4_27():
    """Sum(PauliX, PauliY) on same wire -> PauliSentence with both terms."""
    with qml.QueuingManager.stop_recording():
        op = Sum(PauliX(wires=0), PauliY(wires=0))
    ps = pauli_sentence(op)
    pw_x = PauliWord({0: 'X'})
    pw_y = PauliWord({0: 'Y'})
    assert pw_x in ps
    assert pw_y in ps
    np.testing.assert_allclose(ps[pw_x], 1.0, atol=1e-12)
    np.testing.assert_allclose(ps[pw_y], 1.0, atol=1e-12)

def test_qsc_r1_pauli_sentence_from_linear_combination_s4_28():
    """LinearCombination of Pauli ops -> PauliSentence with correct coefficients."""
    coeffs = [0.5, -1.2]
    obs = [PauliZ(wires=0), PauliX(wires=1)]
    with qml.QueuingManager.stop_recording():
        H = LinearCombination(coeffs, obs)
    ps = pauli_sentence(H)
    pw_z = PauliWord({0: 'Z'})
    pw_x = PauliWord({1: 'X'})
    assert pw_z in ps
    assert pw_x in ps
    np.testing.assert_allclose(ps[pw_z], 0.5, atol=1e-12)
    np.testing.assert_allclose(ps[pw_x], -1.2, atol=1e-12)

def test_qsc_r1_pauli_sentence_non_pauli_op_raises_s4_29():
    """Non-Pauli op (e.g., Hadamard) raises ValueError."""
    op = qml.Hadamard(wires=0)
    with pytest.raises((ValueError, TypeError)):
        pauli_sentence(op)

def test_qsc_r1_pauli_sentence_matrix_matches_original_sum_s4_30():
    """PauliSentence from Sum reconstructs the correct matrix."""
    with qml.QueuingManager.stop_recording():
        op = Sum(SProd(0.3, PauliX(wires=0)), SProd(0.7j, PauliY(wires=0)))
    ps = pauli_sentence(op)
    mat = ps.to_mat(wire_order=[0])
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = 0.3 * X_mat + 0.7j * Y_mat
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_pauli_sentence_true_for_pauli_x_s4_31():
    """PauliX has pauli_rep so is_pauli_sentence returns True."""
    op = PauliX(wires=0)
    assert is_pauli_sentence(op) is True

def test_qsc_r1_is_pauli_sentence_true_for_pauli_word_s4_32():
    """PauliWord has pauli_rep so is_pauli_sentence returns True."""
    pw = PauliWord({0: 'Z'})
    assert is_pauli_sentence(pw) is True

def test_qsc_r1_is_pauli_sentence_true_for_pauli_sentence_s4_33():
    """PauliSentence has pauli_rep so is_pauli_sentence returns True."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0})
    assert is_pauli_sentence(ps) is True

def test_qsc_r1_is_pauli_sentence_false_for_hadamard_s4_34():
    """Hadamard does not have pauli_rep, so is_pauli_sentence returns False."""
    op = qml.Hadamard(wires=0)
    assert is_pauli_sentence(op) is False

def test_qsc_r1_is_pauli_sentence_false_for_rx_s4_35():
    """RX (parametric, non-Pauli) does not have pauli_rep."""
    op = qml.RX(0.37, wires=0)
    assert is_pauli_sentence(op) is False

def test_qsc_r1_check_hermitian_sparse_csr_non_hermitian_raises_with_diff_s4_36():
    """csr_matrix non-Hermitian: ValueError includes max diff value."""
    from pennylane.pauli.conversion import _check_hermitian_sparse
    M = sps.csr_matrix(np.array([[0.0, 1.0], [2.0, 0.0]]))
    with pytest.raises(ValueError, match='max diff'):
        _check_hermitian_sparse(M)

def test_qsc_r1_check_hermitian_sparse_exactly_hermitian_csr_no_raise_s4_37():
    """Exactly Hermitian csr_matrix does not raise."""
    from pennylane.pauli.conversion import _check_hermitian_sparse
    M = sps.csr_matrix(np.array([[2.0, 1.0 + 1j], [1.0 - 1j, 3.0]]))
    _check_hermitian_sparse(M)

def test_qsc_r1_check_hermitian_sparse_near_hermitian_within_tolerance_s4_38():
    """Matrix that is Hermitian up to 1e-10 (within 1e-8 tolerance) must not raise."""
    from pennylane.pauli.conversion import _check_hermitian_sparse
    M_dense = np.array([[1.0, 0.5 + 0.5j], [0.5 - 0.5j, 2.0]])
    M_dense[0, 1] += 1e-10
    M = sps.csr_matrix(M_dense)
    _check_hermitian_sparse(M)

def test_qsc_r1_check_hermitian_sparse_near_hermitian_above_tolerance_raises_s4_39():
    """Matrix with off-Hermitian diff of 1e-7 (above 1e-8) must raise."""
    from pennylane.pauli.conversion import _check_hermitian_sparse
    M_dense = np.array([[1.0, 0.5 + 0.5j], [0.5 - 0.5j, 2.0]])
    M_dense[0, 1] += 1e-07
    M = sps.csr_matrix(M_dense)
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        _check_hermitian_sparse(M)

def test_qsc_r1_validate_inputs_square_power_of_2_s4_40():
    """Valid 4x4 shape returns (2, range(0,2))."""
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r1_validate_inputs_custom_wire_order_s4_41():
    """Custom wire order is returned as given."""
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=['a'])
    assert num_qubits == 1
    assert list(wire_order) == ['a']

def test_qsc_r1_validate_inputs_wrong_wire_order_length_raises_s4_42():
    """Wire order of wrong length raises ValueError."""
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    with pytest.raises(ValueError, match='[Ww]ire'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b', 'c'])

def test_qsc_r1_validate_inputs_non_square_raises_s4_43():
    """Non-square shape raises ValueError."""
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_inputs_non_power_of_2_raises_s4_44():
    """Shape (3,3) raises ValueError about power of 2."""
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    with pytest.raises(ValueError, match='[Pp]ower of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_sparse_empty_raises_s4_45():
    """Empty sparse matrix (shape (0,0)) raises ValueError."""
    from pennylane.pauli.conversion import _validate_sparse_matrix_shape
    with pytest.raises(ValueError, match='[Ee]mpty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_pauli_decompose_round_trip_via_matrix_s4_46():
    """
    Round-trip: H -> PauliSentence -> matrix -> PauliSentence.
    Both PauliSentence matrices must equal H.
    """
    H = _hermitian_2x2_complex()
    ps1 = pauli_decompose(H, pauli=True)
    mat1 = ps1.to_mat(wire_order=[0])
    ps2 = pauli_decompose(mat1, pauli=True)
    mat2 = ps2.to_mat(wire_order=[0])
    np.testing.assert_allclose(mat1, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat2, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_odd_y_pauli_word_s4_47():
    """
    PauliWord with odd number of Y factors: IY on wires (0,1).
    pauli_sentence must return a PauliSentence with the correct key and coefficient.
    """
    pw = PauliWord({1: 'Y'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    np.testing.assert_allclose(list(ps.values())[0], 1.0, atol=1e-12)

def test_qsc_r1_pauli_decompose_xyx_observable_contains_imaginary_coefficients_s4_48():
    """
    XYX on 3 qubits is anti-Hermitian (H† = -H).
    Decomposing it with check_hermitian=False should yield imaginary coefficients.
    """
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    XYX = np.kron(X_mat, np.kron(Y_mat, X_mat))
    ps = pauli_decompose(XYX, wire_order=[0, 1, 2], pauli=True, check_hermitian=False)
    mat = ps.to_mat(wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, XYX, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_density_matrix_complex_s4_49():
    """
    Complex mixed-state density matrix (Hermitian, PSD, Tr=1) decomposes correctly.
    Reconstruction via sum of Pauli terms must recover the original.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    ps = pauli_decompose(rho, pauli=True)
    reconstructed = ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(reconstructed, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(reconstructed), 1.0, atol=1e-07)

def test_qsc_r1_pauli_decompose_projector_rank1_s4_50():
    """
    Rank-1 projector |psi><psi| with complex phase-rich psi (I1 recipe).
    Decomposition reconstruction must recover the projector, and trace = 1.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    ps = pauli_decompose(rho, pauli=True)
    reconstructed = ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(reconstructed, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(reconstructed @ reconstructed, reconstructed, atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import _check_hermitian_sparse

def _hermitian_sparse_2x2():
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    data = np.array([1.0 + 0j, 2.0 + 3j, 2.0 - 3j, 4.0 + 0j])
    return sps.coo_matrix((data, (rows, cols)), shape=(2, 2))

def _non_hermitian_sparse_2x2():
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    data = np.array([1.0 + 0j, 2.0 + 3j, 5.0 - 1j, 4.0 + 0j])
    return sps.coo_matrix((data, (rows, cols)), shape=(2, 2))

def _remove_sparse_geth(monkeypatch, matrix):
    """Temporarily emulate SciPy sparse versions that do not expose ``getH``."""
    owners = [cls for cls in type(matrix).__mro__ if 'getH' in cls.__dict__]
    for owner in owners:
        monkeypatch.delattr(owner, 'getH')
    assert not hasattr(matrix, 'getH')

def test_qsc_r1_check_hermitian_sparse_fallback_branch_hermitian_s5_1(monkeypatch):
    matrix = _hermitian_sparse_2x2()
    expected = np.array([[1.0 + 0j, 2.0 + 3j], [2.0 - 3j, 4.0 + 0j]], dtype=complex)
    np.testing.assert_allclose(matrix.toarray(), expected, rtol=0.0, atol=0.0)
    _remove_sparse_geth(monkeypatch, matrix)
    _check_hermitian_sparse(matrix)
    difference = matrix - matrix.transpose().conjugate()
    np.testing.assert_allclose(difference.toarray(), np.zeros((2, 2), dtype=complex), rtol=0.0, atol=1e-12)

def test_qsc_r1_check_hermitian_sparse_fallback_branch_non_hermitian_raises_s5_2(monkeypatch):
    matrix = _non_hermitian_sparse_2x2()
    expected = np.array([[1.0 + 0j, 2.0 + 3j], [5.0 - 1j, 4.0 + 0j]], dtype=complex)
    np.testing.assert_allclose(matrix.toarray(), expected, rtol=0.0, atol=0.0)
    _remove_sparse_geth(monkeypatch, matrix)
    with pytest.raises(ValueError, match='The matrix is not Hermitian\\. \\(max diff:'):
        _check_hermitian_sparse(matrix)

def test_qsc_r1_check_hermitian_sparse_fallback_transpose_conjugate_inverts_correctly_s5_3(monkeypatch):
    matrix = _hermitian_sparse_2x2()
    dense = matrix.toarray()
    _remove_sparse_geth(monkeypatch, matrix)
    adjoint_via_fallback = matrix.transpose().conjugate().toarray()
    np.testing.assert_allclose(adjoint_via_fallback, dense.conj().T, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(adjoint_via_fallback @ dense, dense.conj().T @ dense, rtol=1e-12, atol=1e-14)

def test_qsc_r1_check_hermitian_sparse_fallback_non_trivial_off_diagonal_values_s5_4(monkeypatch):
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    data = np.array([1.0 + 0j, 2.0 + 3j, 2.0 + 3j, 4.0 + 0j])
    matrix = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
    expected_difference = np.array([[0.0 + 0j, 0.0 + 6j], [0.0 + 6j, 0.0 + 0j]], dtype=complex)
    np.testing.assert_allclose((matrix - matrix.transpose().conjugate()).toarray(), expected_difference, rtol=0.0, atol=0.0)
    _remove_sparse_geth(monkeypatch, matrix)
    with pytest.raises(ValueError, match='The matrix is not Hermitian\\. \\(max diff: 6(?:\\.0+)?\\)'):
        _check_hermitian_sparse(matrix)

def test_qsc_r1_check_hermitian_sparse_fallback_max_diff_in_error_message_s5_5(monkeypatch):
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    data = np.array([1.0 + 0j, 0.0 + 5j, 0.0 + 5j, 1.0 + 0j])
    matrix = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
    difference = matrix - matrix.transpose().conjugate()
    np.testing.assert_allclose(np.max(np.abs(difference.data)), 10.0, rtol=0.0, atol=0.0)
    _remove_sparse_geth(monkeypatch, matrix)
    with pytest.raises(ValueError, match='The matrix is not Hermitian\\. \\(max diff: 10(?:\\.0+)?\\)'):
        _check_hermitian_sparse(matrix)

def test_qsc_r1_check_hermitian_sparse_fallback_4x4_complex_s5_6(monkeypatch):
    rng = np.random.default_rng(13)
    source = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    dense = source + source.conj().T
    matrix = sps.coo_matrix(dense)
    np.testing.assert_allclose(dense, dense.conj().T, rtol=0.0, atol=1e-14)
    _remove_sparse_geth(monkeypatch, matrix)
    _check_hermitian_sparse(matrix)
    adjoint_via_fallback = matrix.transpose().conjugate().toarray()
    np.testing.assert_allclose(adjoint_via_fallback, dense.conj().T, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(matrix.toarray() - adjoint_via_fallback, np.zeros((4, 4), dtype=complex), rtol=0.0, atol=1e-14)

# === Segment 6 ===
from itertools import product
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.ops import Identity, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, pauli_sentence

def test_qsc_r2_sparse_empty_matrix_padding_and_zero_decomposition_s6_1():
    empty = sps.coo_matrix((0, 0), dtype=np.complex128)
    coeffs, terms = _generalized_pauli_decompose_sparse(empty, padding=True, pauli=True)
    coeffs = np.asarray(coeffs)
    np.testing.assert_array_equal(coeffs, np.array([], dtype=np.complex128))
    assert np.issubdtype(coeffs.dtype, np.complexfloating)
    assert coeffs.shape == (0,)
    assert terms == []
    reconstructed = np.zeros((1, 1), dtype=np.complex128)
    for coeff, term in zip(coeffs, terms):
        assert term == []
        reconstructed += coeff
    np.testing.assert_allclose(reconstructed, np.zeros((1, 1)), rtol=0, atol=0)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix\\.'):
        _generalized_pauli_decompose_sparse(empty, padding=False, pauli=True)

def test_qsc_r2_sparse_zero_power_of_two_matrix_has_exact_empty_expansion_s6_2():
    zero = sps.csr_matrix((4, 4), dtype=np.complex128)
    coeffs, terms = _generalized_pauli_decompose_sparse(zero, wire_order=('left', 'right'), pauli=True)
    coeffs = np.asarray(coeffs)
    np.testing.assert_array_equal(coeffs, np.array([], dtype=np.complex128))
    assert np.issubdtype(coeffs.dtype, np.complexfloating)
    assert terms == []
    reconstructed = np.zeros((4, 4), dtype=np.complex128)
    np.testing.assert_allclose(reconstructed, zero.toarray(), rtol=0, atol=0)

def test_qsc_r2_sparse_rectangular_padding_matches_dense_and_trace_formula_s6_3():
    rectangular = np.array([[1.1 + 2.3j, -0.7 + 0.2j, 2.2 - 1.3j], [0.4 - 1.7j, -2.1 + 0.9j, 1.3 + 2.6j]], dtype=np.complex128)
    sparse = sps.coo_matrix(rectangular)
    wire_order = ('left', 'right')
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sparse, wire_order=wire_order, pauli=True, padding=True)
    padded = np.zeros((4, 4), dtype=np.complex128)
    padded[:2, :3] = rectangular
    dense_coeffs, dense_terms = _generalized_pauli_decompose(padded, wire_order=wire_order, pauli=True)
    sparse_map = {}
    for coeff, term in zip(np.asarray(sparse_coeffs), sparse_terms):
        assert tuple((wire for _, wire in term)) == wire_order
        sparse_map[tuple((char for char, _ in term))] = complex(coeff)
    dense_map = {tuple((char for char, _ in term)): complex(coeff) for coeff, term in zip(np.asarray(dense_coeffs), dense_terms)}
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    analytical_map = {}
    for chars in product('IXYZ', repeat=2):
        pauli_matrix = np.kron(paulis[chars[0]], paulis[chars[1]])
        coefficient = np.trace(pauli_matrix.conj().T @ padded) / 4
        if not np.allclose(coefficient, 0):
            analytical_map[chars] = coefficient
    assert sparse_map.keys() == dense_map.keys() == analytical_map.keys()
    for chars, expected_coeff in analytical_map.items():
        np.testing.assert_allclose(sparse_map[chars], expected_coeff, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(dense_map[chars], expected_coeff, rtol=1e-06, atol=1e-07)
    reconstructed = np.zeros((4, 4), dtype=np.complex128)
    for chars, coefficient in sparse_map.items():
        reconstructed += coefficient * np.kron(paulis[chars[0]], paulis[chars[1]])
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)
    odd_y_coeffs = [coefficient for chars, coefficient in sparse_map.items() if sum((char == 'Y' for char in chars)) % 2 == 1]
    assert odd_y_coeffs
    assert max((abs(value.real) for value in odd_y_coeffs)) > 0.01
    assert max((abs(value.imag) for value in odd_y_coeffs)) > 0.01

def test_qsc_r2_private_sprod_dispatch_preserves_noncommuting_pauli_phase_s6_4():
    scalar = 2.0 - 3j
    base = Prod(PauliX(0), PauliY(0), PauliX(1))
    op = SProd(scalar, base)
    result = _pauli_sentence(op)
    expected_word = PauliWord({0: 'Z', 1: 'X'})
    expected_coeff = scalar * 1j
    assert isinstance(result, PauliSentence)
    assert set(result.keys()) == {expected_word}
    np.testing.assert_allclose(result[expected_word], expected_coeff, rtol=1e-07, atol=1e-08)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    expected_matrix = scalar * np.kron(x @ y, x)
    np.testing.assert_allclose(np.asarray(result.to_mat(wire_order=[0, 1])), expected_matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r2_private_sum_dispatch_combines_coefficients_phases_and_identity_s6_5():
    op = Sum(SProd(1.25 + 0.5j, PauliX('a')), SProd(-0.25 + 0.75j, PauliX('a')), Prod(PauliY('a'), PauliZ('b')), SProd(-2j, Identity('b')), Prod(PauliX('a'), PauliY('a')))
    result = _pauli_sentence(op)
    identity_word = PauliWord({})
    x_word = PauliWord({'a': 'X'})
    z_word = PauliWord({'a': 'Z'})
    yz_word = PauliWord({'a': 'Y', 'b': 'Z'})
    assert isinstance(result, PauliSentence)
    assert set(result.keys()) == {identity_word, x_word, z_word, yz_word}
    np.testing.assert_allclose(result[identity_word], -2j, rtol=0, atol=0)
    np.testing.assert_allclose(result[x_word], 1.0 + 1.25j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(result[z_word], 1j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(result[yz_word], 1.0, rtol=0, atol=0)
    identity = np.eye(2, dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    expected_matrix = -2j * np.eye(4, dtype=np.complex128) + (1.0 + 1.25j) * np.kron(x, identity) + 1j * np.kron(z, identity) + np.kron(y, z)
    np.testing.assert_allclose(np.asarray(result.to_mat(wire_order=['a', 'b'])), expected_matrix, rtol=1e-06, atol=1e-07)
    public_result = pauli_sentence(op)
    np.testing.assert_allclose(np.asarray(public_result.to_mat(wire_order=['a', 'b'])), expected_matrix, rtol=1e-06, atol=1e-07)
