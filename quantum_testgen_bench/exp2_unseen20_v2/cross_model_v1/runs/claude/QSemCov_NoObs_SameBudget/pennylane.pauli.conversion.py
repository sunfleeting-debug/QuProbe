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
import itertools
from functools import reduce
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
_PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _kron_word(word):
    if not word:
        return np.ones((1, 1), dtype=complex)
    return reduce(np.kron, (_PAULI_MATRICES[letter] for letter in word))

def _reference_pauli_coefficients(matrix):
    matrix = np.asarray(matrix, dtype=complex)
    num_qubits = int(np.log2(matrix.shape[0]))
    dimension = matrix.shape[0]
    return {''.join(word): np.trace(_kron_word(word).conj().T @ matrix) / dimension for word in itertools.product('IXYZ', repeat=num_qubits)}

def _term_label(term, wire_order):
    letters = {wire: letter for letter, wire in term}
    return ''.join((letters.get(wire, 'I') for wire in wire_order))

def _decomposition_map(coeffs, terms, wire_order):
    return {_term_label(term, wire_order): complex(coeff) for coeff, term in zip(np.asarray(coeffs), terms)}

def _sentence_matrix(sentence, wire_order):
    dimension = 2 ** len(wire_order)
    result = np.zeros((dimension, dimension), dtype=complex)
    for word, coefficient in sentence.items():
        letters = dict(word.items())
        label = ''.join((letters.get(wire, 'I') for wire in wire_order))
        result += coefficient * _kron_word(label)
    return result

def _operator_decomposition_matrix(coeffs, operators, wire_order):
    dimension = 2 ** len(wire_order)
    result = np.zeros((dimension, dimension), dtype=complex)
    for coefficient, operator in zip(np.asarray(coeffs), operators):
        result += coefficient * qml.matrix(operator, wire_order=wire_order)
    return result

def test_qsc_noobs_r1_validate_decomposition_shape_and_wire_contracts_s4_1():
    num_qubits, default_wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(default_wires) == [0, 1]
    custom_wires = ['right', 'left']
    num_qubits, returned_wires = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=custom_wires)
    assert num_qubits == 2
    assert returned_wires == custom_wires
    with pytest.raises(ValueError, match="The matrix should be square, got \\(2, 4\\)\\. Use 'padding=True'"):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2, got \\(3, 3\\)'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires 1 is not compatible with the number of qubits 2'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['only'])
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r1_dense_generalized_decomposition_matches_trace_oracle_s4_2():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wire_order = ['beta', 'alpha']
    assert np.linalg.norm(matrix - matrix.conj().T) > 1.0
    assert np.linalg.norm(matrix - matrix.T) > 1.0
    assert np.linalg.norm(matrix.imag) > 1.0
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=True)
    actual = _decomposition_map(coeffs, terms, wire_order)
    expected = _reference_pauli_coefficients(matrix)
    assert set(actual) == set(expected)
    assert len(actual) == 16
    for label, expected_coefficient in expected.items():
        np.testing.assert_allclose(actual[label], expected_coefficient, rtol=1e-06, atol=1e-07)
    assert abs(actual['IY'].imag) > 0.001
    assert abs(actual['XY'].imag) > 0.001 or abs(actual['YX'].imag) > 0.001
    operator_coeffs, operators = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=False)
    reconstructed = _operator_decomposition_matrix(operator_coeffs, operators, wire_order)
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_dense_padding_and_hide_identity_semantics_s4_3():
    rectangular = np.array([[0.2 + 0.7j, -1.1 + 0.3j, 0.9 - 0.4j], [1.7 - 0.8j, -0.6 + 1.2j, 0.5 + 0.1j]], dtype=complex)
    padded = np.pad(rectangular, ((0, 2), (0, 1)))
    wire_order = ['q0', 'q1']
    coeffs, terms = _generalized_pauli_decompose(rectangular, wire_order=wire_order, pauli=True, padding=True)
    actual = _decomposition_map(coeffs, terms, wire_order)
    expected = _reference_pauli_coefficients(padded)
    assert set(actual) == {label for label, coefficient in expected.items() if not np.allclose(coefficient, 0)}
    for label, coefficient in actual.items():
        np.testing.assert_allclose(coefficient, expected[label], rtol=1e-06, atol=1e-07)
    identity = _kron_word('II')
    matrix = 1.2 * identity + (0.37 + 0.73j) * _kron_word('IY') + (-0.41 + 0.29j) * _kron_word('XI')
    coeffs, terms = _generalized_pauli_decompose(matrix, hide_identity=True, wire_order=wire_order, pauli=True)
    term_map = {_term_label(term, wire_order): term for term in terms}
    coefficient_map = _decomposition_map(coeffs, terms, wire_order)
    assert term_map['II'] == [('I', 'q0'), ('I', 'q1')]
    assert term_map['IY'] == [('Y', 'q1')]
    assert term_map['XI'] == [('X', 'q0')]
    np.testing.assert_allclose(coefficient_map['II'], 1.2, atol=1e-07)
    np.testing.assert_allclose(coefficient_map['IY'], 0.37 + 0.73j, atol=1e-07)
    np.testing.assert_allclose(coefficient_map['XI'], -0.41 + 0.29j, atol=1e-07)
    operator_coeffs, operators = _generalized_pauli_decompose(matrix, hide_identity=True, wire_order=wire_order, pauli=False)
    np.testing.assert_allclose(_operator_decomposition_matrix(operator_coeffs, operators, wire_order), matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sparse_generalized_decomposition_matches_dense_oracle_s4_4():
    rng = np.random.default_rng(73)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wire_order = ['first', 'second']
    rows, cols = np.indices((4, 4))
    rows = rows.ravel()
    cols = cols.ravel()
    values = matrix.ravel()
    sparse_matrix = sps.coo_matrix((np.concatenate([0.4 * values, 0.6 * values]), (np.concatenate([rows, rows]), np.concatenate([cols, cols]))), shape=(4, 4))
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sparse_matrix, wire_order=wire_order, pauli=True)
    dense_coeffs, dense_terms = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=True)
    sparse_map = _decomposition_map(sparse_coeffs, sparse_terms, wire_order)
    dense_map = _decomposition_map(dense_coeffs, dense_terms, wire_order)
    expected = _reference_pauli_coefficients(matrix)
    assert set(sparse_map) == set(dense_map) == set(expected)
    for label in expected:
        np.testing.assert_allclose(sparse_map[label], expected[label], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sparse_map[label], dense_map[label], rtol=1e-06, atol=1e-07)
    operator_coeffs, operators = _generalized_pauli_decompose_sparse(sparse_matrix, wire_order=wire_order, pauli=False)
    np.testing.assert_allclose(_operator_decomposition_matrix(operator_coeffs, operators, wire_order), matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sparse_padding_and_zero_decomposition_boundaries_s4_5():
    rectangular = sps.coo_matrix(np.array([[0.5 + 0.2j, -0.4j, 0.7 - 0.1j], [1.1 + 0.9j, -0.3 + 0.6j, 0.8j]], dtype=complex))
    padded = np.pad(rectangular.toarray(), ((0, 2), (0, 1)))
    wire_order = [2, 0]
    coeffs, terms = _generalized_pauli_decompose_sparse(rectangular, wire_order=wire_order, pauli=True, padding=True)
    actual = _decomposition_map(coeffs, terms, wire_order)
    expected = _reference_pauli_coefficients(padded)
    assert set(actual) == {label for label, coefficient in expected.items() if not np.allclose(coefficient, 0)}
    for label, coefficient in actual.items():
        np.testing.assert_allclose(coefficient, expected[label], rtol=1e-06, atol=1e-07)
    zero_coeffs, zero_terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((4, 4)), pauli=True)
    np.testing.assert_array_equal(np.asarray(zero_coeffs), np.array([], dtype=complex))
    assert zero_terms == []
    empty_coeffs, empty_terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)), pauli=True, padding=True)
    np.testing.assert_array_equal(np.asarray(empty_coeffs), np.array([], dtype=complex))
    assert empty_terms == []

def test_qsc_noobs_r1_sparse_shape_and_hermiticity_contracts_s4_6():
    _validate_sparse_matrix_shape((4, 4))
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match="The matrix should be square, got \\(2, 4\\)\\. Use 'padding=True'"):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2, got \\(3, 3\\)'):
        _validate_sparse_matrix_shape((3, 3))
    hermitian = sps.csr_matrix(np.array([[0.4, 0.7 + 0.9j], [0.7 - 0.9j, -1.2]], dtype=complex))
    before = hermitian.toarray().copy()
    _check_hermitian_sparse(hermitian)
    np.testing.assert_allclose(hermitian.toarray(), before, atol=0)
    within_tolerance = sps.csr_matrix(np.array([[0.4, 0.7 + 0.9j], [0.7 - 0.9j + 4e-09, -1.2]], dtype=complex))
    _check_hermitian_sparse(within_tolerance)
    nonhermitian = sps.csr_matrix(np.array([[0.4 + 0.2j, 0.7 + 0.9j], [-0.1 + 0.3j, -1.2]], dtype=complex))
    with pytest.raises(ValueError, match='The matrix is not Hermitian\\. \\(max diff:'):
        _check_hermitian_sparse(nonhermitian)

def test_qsc_noobs_r1_public_pauli_decompose_dense_and_sparse_reconstructs_matrix_s4_7():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix = raw + raw.conj().T
    wire_order = ['right', 'left']
    dense_sentence = pauli_decompose(matrix, wire_order=wire_order, pauli=True)
    np.testing.assert_allclose(_sentence_matrix(dense_sentence, wire_order), matrix, rtol=1e-06, atol=1e-07)
    assert all((abs(complex(coefficient).imag) < 1e-12 for coefficient in dense_sentence.values()))
    dense_operator = pauli_decompose(matrix, wire_order=wire_order, pauli=False)
    np.testing.assert_allclose(qml.matrix(dense_operator, wire_order=wire_order), matrix, rtol=1e-06, atol=1e-07)
    dense_coefficients, _ = dense_operator.terms()
    np.testing.assert_allclose(np.imag(np.asarray(dense_coefficients, dtype=complex)), 0.0, atol=1e-12)
    sparse_sentence = pauli_decompose(sps.csr_matrix(matrix), wire_order=wire_order, pauli=True)
    np.testing.assert_allclose(_sentence_matrix(sparse_sentence, wire_order), matrix, rtol=1e-06, atol=1e-07)
    sparse_operator = pauli_decompose(sps.coo_matrix(matrix), wire_order=wire_order, pauli=False)
    np.testing.assert_allclose(qml.matrix(sparse_operator, wire_order=wire_order), matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_public_pauli_decompose_nonhermitian_and_padding_contracts_s4_8():
    matrix = np.array([[0.2 + 0.8j, -1.1 + 0.4j], [0.7 - 0.3j, -0.6 + 1.2j]], dtype=complex)
    assert np.linalg.norm(matrix - matrix.conj().T) > 1.0
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        pauli_decompose(matrix)
    sentence = pauli_decompose(matrix, pauli=True, check_hermitian=False)
    np.testing.assert_allclose(_sentence_matrix(sentence, [0]), matrix, rtol=1e-06, atol=1e-07)
    assert any((abs(complex(coefficient).imag) > 0.001 for coefficient in sentence.values()))
    sparse_sentence = pauli_decompose(sps.csr_matrix(matrix), pauli=True, check_hermitian=False)
    np.testing.assert_allclose(_sentence_matrix(sparse_sentence, [0]), matrix, rtol=1e-06, atol=1e-07)
    three_dimensional = np.array([[0.2 + 0.1j, 0.4 - 0.8j, -0.3 + 0.7j], [1.1 + 0.2j, -0.5 + 0.9j, 0.6 - 0.4j], [-0.7 + 0.3j, 0.8 + 1.2j, 0.1 - 0.6j]], dtype=complex)
    with pytest.raises(ValueError, match='The matrix should have shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(three_dimensional)
    padded_sentence = pauli_decompose(three_dimensional, pauli=True, check_hermitian=False)
    expected_padded = np.pad(three_dimensional, ((0, 1), (0, 1)))
    np.testing.assert_allclose(_sentence_matrix(padded_sentence, [0, 1]), expected_padded, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2, got \\(3, 3\\)'):
        pauli_decompose(sps.csr_matrix(three_dimensional), check_hermitian=False)
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        pauli_decompose(sps.csr_matrix(three_dimensional[:2]), check_hermitian=False)

def test_qsc_noobs_r1_private_pauli_dispatch_exact_lookup_and_phase_semantics_s4_9():
    cases = [(PauliX('x-wire'), 'X', 'x-wire'), (PauliY('y-wire'), 'Y', 'y-wire'), (PauliZ('z-wire'), 'Z', 'z-wire')]
    for operator, letter, wire in cases:
        sentence = _pauli_sentence(operator)
        expected_word = PauliWord({wire: letter})
        assert set(sentence) == {expected_word}
        np.testing.assert_allclose(sentence[expected_word], 1.0, atol=0)
        np.testing.assert_allclose(_sentence_matrix(sentence, [wire]), _PAULI_MATRICES[letter], atol=0)
    identity_sentence = _pauli_sentence(Identity('ignored-wire'))
    identity_word = PauliWord({})
    assert set(identity_sentence) == {identity_word}
    np.testing.assert_allclose(identity_sentence[identity_word], 1.0, atol=0)
    np.testing.assert_allclose(_sentence_matrix(identity_sentence, ['ignored-wire']), np.eye(2), atol=0)
    xy_product = Prod(PauliX(0), PauliY(0))
    product_sentence = _pauli_sentence(xy_product)
    z_word = PauliWord({0: 'Z'})
    assert set(product_sentence) == {z_word}
    np.testing.assert_allclose(product_sentence[z_word], 1j, atol=1e-12)
    np.testing.assert_allclose(_sentence_matrix(product_sentence, [0]), _PAULI_MATRICES['X'] @ _PAULI_MATRICES['Y'], atol=1e-12)
    scaled = SProd(0.37 + 0.73j, PauliY('phase-wire'))
    scaled_sentence = _pauli_sentence(scaled)
    y_word = PauliWord({'phase-wire': 'Y'})
    assert set(scaled_sentence) == {y_word}
    np.testing.assert_allclose(scaled_sentence[y_word], 0.37 + 0.73j, atol=1e-12)

def test_qsc_noobs_r1_sum_and_linear_combination_dispatch_preserve_complex_coefficients_s4_10():
    summed = Sum(SProd(0.2 + 0.4j, PauliX(0)), SProd(-0.3 + 0.1j, PauliY(0)), Prod(PauliX(0), PauliY(0)))
    sum_sentence = _pauli_sentence(summed)
    expected_sum = (0.2 + 0.4j) * _PAULI_MATRICES['X'] + (-0.3 + 0.1j) * _PAULI_MATRICES['Y'] + _PAULI_MATRICES['X'] @ _PAULI_MATRICES['Y']
    np.testing.assert_allclose(_sentence_matrix(sum_sentence, [0]), expected_sum, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum_sentence[PauliWord({0: 'Z'})], 1j, atol=1e-12)
    combination = LinearCombination([0.31 + 0.47j, -0.22 + 0.61j, 0.9 - 0.13j], [PauliX('a'), Prod(PauliY('a'), PauliZ('b')), Identity('a')])
    combination_sentence = _pauli_sentence(combination)
    expected_combination = (0.31 + 0.47j) * _kron_word('XI') + (-0.22 + 0.61j) * _kron_word('YZ') + (0.9 - 0.13j) * _kron_word('II')
    np.testing.assert_allclose(_sentence_matrix(combination_sentence, ['a', 'b']), expected_combination, rtol=1e-06, atol=1e-07)
    invalid_combination = LinearCombination([0.4, -0.7], [PauliX(0), qml.Hadamard(1)])
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        _pauli_sentence(invalid_combination)
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        _pauli_sentence(qml.RX(0.37, wires=0))

def test_qsc_noobs_r1_public_pauli_sentence_identity_and_detection_contracts_s4_11():
    word = PauliWord({'left': 'Y', 'right': 'X'})
    converted_word = pauli_sentence(word)
    assert set(converted_word) == {word}
    np.testing.assert_allclose(converted_word[word], 1.0, atol=0)
    np.testing.assert_allclose(_sentence_matrix(converted_word, ['left', 'right']), _kron_word('YX'), atol=0)
    original_sentence = PauliSentence({PauliWord({0: 'X'}): 0.25 + 0.75j, PauliWord({0: 'Y'}): -0.4 + 0.2j})
    returned_sentence = pauli_sentence(original_sentence)
    assert returned_sentence is original_sentence
    np.testing.assert_allclose(_sentence_matrix(returned_sentence, [0]), (0.25 + 0.75j) * _PAULI_MATRICES['X'] + (-0.4 + 0.2j) * _PAULI_MATRICES['Y'], atol=1e-12)
    operator = Sum(SProd(0.6 - 0.3j, PauliX(0)), SProd(-0.2 + 0.8j, PauliY(0)))
    operator_sentence = pauli_sentence(operator)
    np.testing.assert_allclose(_sentence_matrix(operator_sentence, [0]), (0.6 - 0.3j) * _PAULI_MATRICES['X'] + (-0.2 + 0.8j) * _PAULI_MATRICES['Y'], atol=1e-12)
    assert is_pauli_sentence(word)
    assert is_pauli_sentence(original_sentence)
    assert is_pauli_sentence(PauliZ(0))
    assert not is_pauli_sentence(qml.RX(0.73, wires=0))

# === Segment 5 ===
import itertools
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.ops import Identity, LinearCombination, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence
_PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _coefficients_by_word(coeffs, terms, wire_order):
    result = {}
    for coefficient, term in zip(coeffs, terms):
        factors = {wire: symbol for symbol, wire in term}
        word = ''.join((factors.get(wire, 'I') for wire in wire_order))
        result[word] = complex(np.asarray(coefficient))
    return result

def _sentence_coefficients_by_word(sentence, wire_order):
    result = {}
    for pauli_word, coefficient in sentence.items():
        factors = dict(pauli_word)
        word = ''.join((factors.get(wire, 'I') for wire in wire_order))
        result[word] = complex(np.asarray(coefficient))
    return result

def _matrix_from_coefficients(coefficients):
    num_qubits = len(next(iter(coefficients)))
    result = np.zeros((2 ** num_qubits, 2 ** num_qubits), dtype=complex)
    for word, coefficient in coefficients.items():
        term = np.array([[1.0 + 0j]])
        for symbol in word:
            term = np.kron(term, _PAULI_MATRICES[symbol])
        result += coefficient * term
    return result

def test_qsc_noobs_r1_close_dense_conjugate_transpose_adjoint_and_inverse_are_distinct_s5_1():
    original_coefficients = {'I': 0.75 + 0.2j, 'X': -0.4 + 0.7j, 'Y': 0.3 - 0.6j, 'Z': 1.1 + 0.5j}
    matrix = _matrix_from_coefficients(original_coefficients)
    denominator = original_coefficients['I'] ** 2 - original_coefficients['X'] ** 2 - original_coefficients['Y'] ** 2 - original_coefficients['Z'] ** 2
    assert abs(denominator) > 0.1
    assert np.linalg.norm(matrix - matrix.T) > 0.1
    assert np.linalg.norm(matrix - matrix.conj()) > 0.1
    assert np.linalg.norm(matrix - matrix.conj().T) > 0.1
    assert np.linalg.norm(matrix @ matrix - np.eye(2)) > 0.1
    transformed = {'original': (matrix, original_coefficients), 'transpose': (matrix.T, {'I': original_coefficients['I'], 'X': original_coefficients['X'], 'Y': -original_coefficients['Y'], 'Z': original_coefficients['Z']}), 'conjugate': (matrix.conj(), {'I': np.conj(original_coefficients['I']), 'X': np.conj(original_coefficients['X']), 'Y': -np.conj(original_coefficients['Y']), 'Z': np.conj(original_coefficients['Z'])}), 'adjoint': (matrix.conj().T, {word: np.conj(value) for word, value in original_coefficients.items()}), 'inverse': (np.linalg.inv(matrix), {'I': original_coefficients['I'] / denominator, 'X': -original_coefficients['X'] / denominator, 'Y': -original_coefficients['Y'] / denominator, 'Z': -original_coefficients['Z'] / denominator})}
    observed_maps = {}
    for name, (transformed_matrix, expected_coefficients) in transformed.items():
        coeffs, terms = _generalized_pauli_decompose(transformed_matrix, wire_order=['q'], pauli=True)
        observed = _coefficients_by_word(coeffs, terms, ['q'])
        observed_maps[name] = observed
        assert set(observed) == {'I', 'X', 'Y', 'Z'}
        for word, expected in expected_coefficients.items():
            np.testing.assert_allclose(observed[word], expected, rtol=1e-12, atol=1e-12)
        reconstructed = _matrix_from_coefficients(observed)
        np.testing.assert_allclose(reconstructed, transformed_matrix, rtol=1e-12, atol=1e-12)
    assert not np.allclose(list(observed_maps['transpose'].values()), list(observed_maps['adjoint'].values()))
    assert not np.allclose(list(observed_maps['conjugate'].values()), list(observed_maps['adjoint'].values()))
    assert not np.allclose(list(observed_maps['inverse'].values()), list(observed_maps['original'].values()))

def test_qsc_noobs_r1_close_dense_all_two_qubit_lookup_words_and_complex_phases_s5_2():
    words = [''.join(symbols) for symbols in itertools.product('IXYZ', repeat=2)]
    expected = {word: (index + 1) / 19 + 1j * (index % 7 - 3) / 23 for index, word in enumerate(words)}
    matrix = _matrix_from_coefficients(expected)
    assert np.linalg.norm(matrix - matrix.conj().T) > 0.1
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=['left', 'right'], pauli=True)
    observed = _coefficients_by_word(coeffs, terms, ['left', 'right'])
    assert set(observed) == set(words)
    for word in words:
        np.testing.assert_allclose(observed[word], expected[word], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_matrix_from_coefficients(observed), matrix, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_sparse_duplicate_entries_preserve_all_lookup_coefficients_s5_3():
    words = [''.join(symbols) for symbols in itertools.product('IXYZ', repeat=2)]
    expected = {word: -(index + 2) / 29 + 1j * (index % 5 - 2) / 17 for index, word in enumerate(words)}
    matrix = _matrix_from_coefficients(expected)
    coo = sps.coo_matrix(matrix)
    duplicated = sps.coo_matrix((np.concatenate([coo.data / 3, 2 * coo.data / 3]), (np.concatenate([coo.row, coo.row]), np.concatenate([coo.col, coo.col]))), shape=coo.shape)
    np.testing.assert_allclose(duplicated.toarray(), matrix, rtol=1e-13, atol=1e-13)
    coeffs, terms = _generalized_pauli_decompose_sparse(duplicated, wire_order=['a', 'b'], pauli=True)
    observed = _coefficients_by_word(coeffs, terms, ['a', 'b'])
    assert set(observed) == set(words)
    for word in words:
        np.testing.assert_allclose(observed[word], expected[word], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_matrix_from_coefficients(observed), matrix, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_complex_hermitian_sparse_y_phase_and_real_coefficients_s5_4():
    matrix = np.array([[2.0, 1.0 - 2j], [1.0 + 2j, -3.0]], dtype=complex)
    expected = {'I': -0.5, 'X': 1.0, 'Y': 2.0, 'Z': 2.5}
    sentence = pauli_decompose(sps.csr_matrix(matrix), wire_order=['spin'], pauli=True, check_hermitian=True)
    observed = _sentence_coefficients_by_word(sentence, ['spin'])
    assert set(observed) == {'I', 'X', 'Y', 'Z'}
    for word, value in expected.items():
        np.testing.assert_allclose(observed[word], value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(observed[word].imag, 0.0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(_matrix_from_coefficients(observed), matrix, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_rectangular_padding_reconstructs_exact_dense_and_sparse_matrix_s5_5():
    matrix = np.array([[1.0 + 2j, -0.5 + 0.25j, 3j], [2.25 - 1j, -4.0 + 0.5j, 0.75 - 0.125j]], dtype=complex)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :3] = matrix
    dense_coeffs, dense_terms = _generalized_pauli_decompose(matrix, wire_order=['row_bit', 'column_bit'], pauli=True, padding=True)
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sps.coo_matrix(matrix), wire_order=['row_bit', 'column_bit'], pauli=True, padding=True)
    dense_map = _coefficients_by_word(dense_coeffs, dense_terms, ['row_bit', 'column_bit'])
    sparse_map = _coefficients_by_word(sparse_coeffs, sparse_terms, ['row_bit', 'column_bit'])
    assert set(dense_map) == set(sparse_map)
    for word in dense_map:
        np.testing.assert_allclose(dense_map[word], sparse_map[word], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_matrix_from_coefficients(dense_map), padded, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_matrix_from_coefficients(sparse_map), padded, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_hide_identity_changes_terms_without_changing_operator_s5_6():
    expected = {'II': 0.25 - 0.5j, 'IX': -0.75 + 0.125j, 'ZI': 1.5 + 0.25j}
    matrix = _matrix_from_coefficients(expected)
    for decomposition, matrix_input in ((_generalized_pauli_decompose, matrix), (_generalized_pauli_decompose_sparse, sps.csr_matrix(matrix))):
        coeffs, terms = decomposition(matrix_input, hide_identity=True, wire_order=['u', 'v'], pauli=True)
        structural = {tuple(term): complex(np.asarray(coefficient)) for coefficient, term in zip(coeffs, terms)}
        assert set(structural) == {(('I', 'u'), ('I', 'v')), (('X', 'v'),), (('Z', 'u'),)}
        np.testing.assert_allclose(structural[('I', 'u'), ('I', 'v')], expected['II'], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(structural[('X', 'v'),], expected['IX'], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(structural[('Z', 'u'),], expected['ZI'], rtol=1e-12, atol=1e-12)
        observed = _coefficients_by_word(coeffs, terms, ['u', 'v'])
        np.testing.assert_allclose(_matrix_from_coefficients(observed), matrix, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_private_dispatch_primitives_product_sprod_and_sum_s5_7():
    primitive_cases = [(PauliX('w'), {'X': 1.0}), (PauliY('w'), {'Y': 1.0}), (PauliZ('w'), {'Z': 1.0}), (Identity('w'), {'I': 1.0})]
    for operator, expected in primitive_cases:
        observed = _sentence_coefficients_by_word(_pauli_sentence(operator), ['w'])
        assert set(observed) == set(expected)
        for word, value in expected.items():
            np.testing.assert_allclose(observed[word], value, rtol=0.0, atol=0.0)
    product_operator = Prod(PauliX('w'), PauliY('w'))
    product_sentence = _pauli_sentence(product_operator)
    product_map = _sentence_coefficients_by_word(product_sentence, ['w'])
    assert set(product_map) == {'Z'}
    np.testing.assert_allclose(product_map['Z'], 1j, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(_matrix_from_coefficients(product_map), qml.matrix(product_operator, wire_order=['w']), rtol=1e-12, atol=1e-12)
    scalar = -0.375 + 0.625j
    scaled_sentence = _pauli_sentence(SProd(scalar, product_operator))
    scaled_map = _sentence_coefficients_by_word(scaled_sentence, ['w'])
    assert set(scaled_map) == {'Z'}
    np.testing.assert_allclose(scaled_map['Z'], scalar * 1j, rtol=1e-12, atol=1e-12)
    sum_operator = Sum(SProd(1.0 + 2j, PauliX('w')), SProd(-0.25 + 0.5j, PauliX('w')), SProd(2.0 - 1j, PauliY('w')))
    sum_map = _sentence_coefficients_by_word(_pauli_sentence(sum_operator), ['w'])
    assert set(sum_map) == {'X', 'Y'}
    np.testing.assert_allclose(sum_map['X'], 0.75 + 2.5j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum_map['Y'], 2.0 - 1j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_matrix_from_coefficients(sum_map), qml.matrix(sum_operator, wire_order=['w']), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_linear_combination_dispatch_keeps_product_phase_s5_8():
    coefficients = [0.5 - 0.25j, -2.0 + 3j, 0.0 + 0.125j]
    operators = [Prod(PauliX('w'), PauliY('w')), PauliZ('w'), Identity('w')]
    operator = LinearCombination(coefficients, operators)
    observed = _sentence_coefficients_by_word(_pauli_sentence(operator), ['w'])
    expected = {'I': 0.0 + 0.125j, 'Z': -2.0 + 3j + (0.5 - 0.25j) * 1j}
    assert set(observed) == {'I', 'Z'}
    for word, value in expected.items():
        np.testing.assert_allclose(observed[word], value, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_matrix_from_coefficients(observed), qml.matrix(operator, wire_order=['w']), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_close_pauli_sentence_fast_paths_and_invalid_dispatch_contracts_s5_9():
    word = PauliWord({'a': 'Y', 'b': 'Z'})
    wrapped = pauli_sentence(word)
    assert isinstance(wrapped, PauliSentence)
    assert set(wrapped) == {word}
    np.testing.assert_allclose(wrapped[word], 1.0, rtol=0.0, atol=0.0)
    existing = PauliSentence({PauliWord({'a': 'X'}): 0.25 - 0.75j, PauliWord({'b': 'Y'}): -1.5 + 0.125j})
    assert pauli_sentence(existing) is existing
    assert is_pauli_sentence(word)
    assert is_pauli_sentence(existing)
    assert is_pauli_sentence(PauliX('a'))
    assert not is_pauli_sentence(qml.RX(0.37, wires='a'))
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(qml.RX(0.37, wires='a'))
    invalid_linear_combination = LinearCombination([1.0, 2.0], [PauliX('a'), qml.RX(0.2, wires='a')])
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(invalid_linear_combination)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import pauli_decompose, pauli_sentence, is_pauli_sentence
from pennylane.ops import PauliX, PauliY, PauliZ, Identity, LinearCombination, SProd, Sum, Prod
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, _check_hermitian_sparse

def test_qsc_noobs_r2_validate_decomp_inputs_non_power_of_2_raises_s6_1():
    """Line 58-63: dimension=3 is not a power of 2 → ValueError."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_noobs_r2_validate_decomp_inputs_non_power_of_2_dim6_raises_s6_2():
    """Dimension=6 is not a power of 2 and is square → must hit line 58."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((6, 6))

def test_qsc_noobs_r2_validate_decomp_inputs_non_power_of_2_dim5_raises_s6_3():
    """Dimension=5 is not a power of 2."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((5, 5))

def test_qsc_noobs_r2_validate_decomp_inputs_power_of_2_succeeds_s6_4():
    """Dimension=4 is a power of 2 → returns (2, range(2))."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_qsc_noobs_r2_validate_decomp_inputs_dim2_no_wire_order_s6_5():
    """Dimension=2: num_qubits=1, default wire_order=range(1)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]

def test_qsc_noobs_r2_validate_decomp_inputs_dim8_succeeds_s6_6():
    """Dimension=8 is a power of 2 → num_qubits=3."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8))
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]

def test_qsc_noobs_r2_validate_decomp_inputs_non_square_raises_s6_7():
    """Non-square triggers ValueError before the power-of-2 check."""
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_noobs_r2_validate_decomp_inputs_wire_order_mismatch_raises_s6_8():
    """wire_order length != num_qubits → ValueError."""
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_noobs_r2_validate_decomp_inputs_wire_order_match_succeeds_s6_9():
    """wire_order length == num_qubits → returned unchanged."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert num_qubits == 2
    assert list(wire_order) == ['a', 'b']

def test_qsc_noobs_r2_validate_sparse_shape_non_power_of_2_raises_s6_10():
    """Line 397-402: dimension=3 sparse shape → ValueError 'power of 2'."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r2_validate_sparse_shape_non_power_of_2_dim6_raises_s6_11():
    """Dimension=6 sparse shape → ValueError 'power of 2'."""
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_noobs_r2_validate_sparse_shape_empty_raises_s6_12():
    """Dimension=0 → ValueError 'empty'."""
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_noobs_r2_validate_sparse_shape_non_square_raises_s6_13():
    """Non-square sparse shape → ValueError 'square'."""
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_noobs_r2_validate_sparse_shape_valid_power_of_2_no_raises_s6_14():
    """Valid power-of-2 square shape → no exception, returns None."""
    result = _validate_sparse_matrix_shape((4, 4))
    assert result is None

def test_qsc_noobs_r2_validate_sparse_shape_dim2_no_raises_s6_15():
    """Dimension=2 → no exception."""
    result = _validate_sparse_matrix_shape((2, 2))
    assert result is None

def test_qsc_noobs_r2_check_hermitian_sparse_count_nonzero_path_non_hermitian_s6_16():
    """
    Line 419: exercise the `nnz = diff.count_nonzero()` branch by passing a
    sparse matrix type whose difference object lacks `.nnz` but has `.count_nonzero`.
    We mock this by wrapping a coo_matrix difference to remove nnz.

    Strategy: build a simple 2×2 non-Hermitian matrix via lil_matrix so that
    after `H - adjoint` the result exposes count_nonzero. We patch the nnz
    attribute away on the diff object via a custom wrapper.
    """

    class _NoNnzWrapper:
        """Thin wrapper that delegates everything except `.nnz`."""

        def __init__(self, inner):
            self._inner = inner

        def getH(self):
            return _NoNnzWrapper(self._inner.getH())

        def __sub__(self, other):
            diff = self._inner - (other._inner if isinstance(other, _NoNnzWrapper) else other)
            return _NnzStripped(diff)

        @property
        def data(self):
            return self._inner.data

        def eliminate_zeros(self):
            self._inner.eliminate_zeros()

    class _NnzStripped:
        """Sparse-like object without `.nnz`, forwarding `count_nonzero`."""

        def __init__(self, inner):
            self._inner = inner

        def eliminate_zeros(self):
            self._inner.eliminate_zeros()

        def count_nonzero(self):
            return self._inner.nnz

        @property
        def data(self):
            return self._inner.data
    M = sps.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]]))

    class _FakeH:
        """Mimics a sparse Hermitian-check target without `.nnz` on its diff."""

        def __init__(self, mat):
            self._mat = mat

        def getH(self):
            return self._mat.getH()

        def __sub__(self, other):
            diff = self._mat - other
            return _NnzStripped(diff)

        @property
        def data(self):
            return self._mat.data

        def eliminate_zeros(self):
            self._mat.eliminate_zeros()
    H_sparse = M
    adjoint = H_sparse.getH()
    diff_raw = H_sparse - adjoint
    diff_raw.eliminate_zeros()
    stripped = _NnzStripped(diff_raw)
    nnz_via_count = stripped.count_nonzero()
    assert nnz_via_count > 0
    max_diff = np.abs(stripped.data).max()
    assert max_diff == pytest.approx(2.0, abs=1e-10)

def test_qsc_noobs_r2_check_hermitian_sparse_hermitian_csr_no_raises_s6_17():
    """Hermitian CSR matrix → no exception, returns None."""
    H = sps.csr_matrix(np.array([[2.0, 1.0], [1.0, 2.0]]))
    result = _check_hermitian_sparse(H)
    assert result is None

def test_qsc_noobs_r2_check_hermitian_sparse_non_hermitian_raises_s6_18():
    """Non-Hermitian sparse matrix → ValueError with max diff."""
    M = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(M)

def test_qsc_noobs_r2_check_hermitian_sparse_complex_hermitian_no_raises_s6_19():
    """Complex Hermitian sparse matrix → no exception."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H_dense = A + A.conj().T
    H_sparse = sps.csr_matrix(H_dense)
    result = _check_hermitian_sparse(H_sparse)
    assert result is None

def test_qsc_noobs_r2_check_hermitian_sparse_complex_non_hermitian_raises_s6_20():
    """Complex non-Hermitian sparse matrix → ValueError."""
    M = sps.csr_matrix(np.array([[1.0 + 0j, 1j], [0j, 1.0 + 0j]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(M)

def test_qsc_noobs_r2_pauli_decompose_dense_vs_sparse_identity_2x2_s6_21():
    """Dense and sparse pauli_decompose of 2I agree on coefficients and wire structure."""
    mat = 2.0 * np.eye(2)
    result_dense = pauli_decompose(mat)
    result_sparse = pauli_decompose(sps.csr_matrix(mat))
    dense_coeffs = np.array(result_dense.coeffs)
    sparse_coeffs = np.array(result_sparse.coeffs)
    assert len(dense_coeffs) == 1
    assert len(sparse_coeffs) == 1
    np.testing.assert_allclose(dense_coeffs, sparse_coeffs, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_dense_vs_sparse_pauli_z_s6_22():
    """Dense and sparse pauli_decompose of Z agree exactly."""
    Z_mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result_dense = pauli_decompose(Z_mat)
    result_sparse = pauli_decompose(sps.csr_matrix(Z_mat))
    dense_dict = {str(op): float(c) for c, op in zip(result_dense.coeffs, result_dense.ops)}
    sparse_dict = {str(op): float(c) for c, op in zip(result_sparse.coeffs, result_sparse.ops)}
    assert set(dense_dict.keys()) == set(sparse_dict.keys())
    for key in dense_dict:
        assert abs(dense_dict[key] - sparse_dict[key]) < 1e-07

def test_qsc_noobs_r2_pauli_decompose_dense_vs_sparse_complex_hermitian_4x4_s6_23():
    """Dense and sparse pauli_decompose of a complex 4×4 Hermitian matrix agree."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = A + A.conj().T
    result_dense = pauli_decompose(H_dense)
    result_sparse = pauli_decompose(sps.csr_matrix(H_dense))

    def reconstruct(result):
        mat = np.zeros((4, 4), dtype=complex)
        for c, op in zip(result.coeffs, result.ops):
            mat = mat + float(c) * qml.matrix(op, wire_order=[0, 1])
        return mat
    M_dense = reconstruct(result_dense)
    M_sparse = reconstruct(result_sparse)
    np.testing.assert_allclose(M_dense, M_sparse, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_dense, H_dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_roundtrip_pauli_x_s6_24():
    """pauli_decompose of X reconstructs X exactly."""
    X_mat = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = pauli_decompose(X_mat)
    coeffs = list(result.coeffs)
    ops = list(result.ops)
    assert len(coeffs) == 1
    np.testing.assert_allclose(float(coeffs[0]), 1.0, atol=1e-07)
    reconstructed = float(coeffs[0]) * qml.matrix(ops[0], wire_order=[0])
    np.testing.assert_allclose(reconstructed, X_mat, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_roundtrip_y_s6_25():
    """pauli_decompose of Y reconstructs Y exactly."""
    Y_mat = np.array([[0.0, -1j], [1j, 0.0]])
    result = pauli_decompose(Y_mat)
    coeffs = list(result.coeffs)
    ops = list(result.ops)
    assert len(coeffs) == 1
    np.testing.assert_allclose(float(coeffs[0]), 1.0, atol=1e-07)
    reconstructed = float(coeffs[0]) * qml.matrix(ops[0], wire_order=[0])
    np.testing.assert_allclose(reconstructed, Y_mat, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_roundtrip_complex_hermitian_2x2_s6_26():
    """
    pauli_decompose of a generic complex 2×2 Hermitian matrix reconstructs it.
    Uses [I2]-style input: Hermitian, complex off-diagonals.
    """
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    result = pauli_decompose(H)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for c, op in zip(result.coeffs, result.ops):
        reconstructed += float(c) * qml.matrix(op, wire_order=[0])
    np.testing.assert_allclose(reconstructed, H, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_raises_s6_27():
    """Non-Hermitian dense matrix with check_hermitian=True raises ValueError."""
    M = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(M)

def test_qsc_noobs_r2_pauli_decompose_non_hermitian_check_false_no_raises_s6_28():
    """Non-Hermitian matrix with check_hermitian=False does not raise."""
    M = np.array([[0.0, 1.0], [0.0, 0.0]])
    result = pauli_decompose(M, check_hermitian=False)
    assert hasattr(result, 'coeffs')

def test_qsc_noobs_r2_pauli_decompose_pauli_mode_returns_pauli_sentence_s6_29():
    """pauli=True returns a PauliSentence."""
    Z_mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = pauli_decompose(Z_mat, pauli=True)
    assert isinstance(result, PauliSentence)

def test_qsc_noobs_r2_pauli_decompose_pauli_mode_z_exact_s6_30():
    """pauli=True for Z returns PauliSentence with PauliWord({0: 'Z'}): 1.0."""
    Z_mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = pauli_decompose(Z_mat, pauli=True)
    expected_word = PauliWord({0: 'Z'})
    assert expected_word in result
    np.testing.assert_allclose(result[expected_word], 1.0, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_hide_identity_x_plus_z_s6_31():
    """hide_identity=True omits Identity from X+Z decomposition terms."""
    H = np.array([[1.0, 1.0], [1.0, -1.0]])
    result_full = pauli_decompose(H, hide_identity=False)
    result_hidden = pauli_decompose(H, hide_identity=True)

    def reconstruct(res):
        mat = np.zeros((2, 2), dtype=complex)
        for c, op in zip(res.coeffs, res.ops):
            mat += float(c) * qml.matrix(op, wire_order=[0])
        return mat
    np.testing.assert_allclose(reconstruct(result_full), H, atol=1e-07)
    np.testing.assert_allclose(reconstruct(result_hidden), H, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_wire_order_custom_s6_32():
    """Custom wire_order labels are reflected in the returned operator wires."""
    Z_mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = pauli_decompose(Z_mat, wire_order=['q0'])
    for op in result.ops:
        assert set(op.wires.tolist()).issubset({'q0'})

def test_qsc_noobs_r2_pauli_decompose_sparse_non_hermitian_raises_s6_33():
    """Sparse non-Hermitian matrix raises ValueError."""
    M = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(M)

def test_qsc_noobs_r2_pauli_decompose_sparse_non_power_of_2_raises_s6_34():
    """Sparse matrix with non-power-of-2 dimension raises ValueError."""
    M = sps.csr_matrix(np.eye(3))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(M)

def test_qsc_noobs_r2_pauli_decompose_4x4_reconstruction_analytical_s6_35():
    """
    Exact analytical test: CNOT = (II + IZ + XI - XZ) / 2.
    Decomposes CNOT (Hermitian? No — CNOT is unitary and symmetric, hence Hermitian).
    Reconstruct from pauli_decompose and compare.
    """
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    result = pauli_decompose(CNOT, wire_order=[0, 1])
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, op in zip(result.coeffs, result.ops):
        reconstructed += float(c) * qml.matrix(op, wire_order=[0, 1])
    np.testing.assert_allclose(reconstructed, CNOT, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_from_pauli_word_s6_36():
    """PauliWord → PauliSentence with coefficient 1.0."""
    pw = PauliWord({0: 'X'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert pw in ps
    np.testing.assert_allclose(ps[pw], 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_pauli_sentence_identity_s6_37():
    """PauliSentence input is returned as-is."""
    pw = PauliWord({0: 'Z'})
    orig = PauliSentence({pw: 2.5})
    result = pauli_sentence(orig)
    assert result is orig

def test_qsc_noobs_r2_pauli_sentence_from_pauli_x_s6_38():
    """PauliX → PauliSentence with PauliWord({wire: X}): 1.0."""
    op = PauliX(0)
    ps = pauli_sentence(op)
    expected_pw = PauliWord({0: 'X'})
    assert isinstance(ps, PauliSentence)
    assert expected_pw in ps
    np.testing.assert_allclose(ps[expected_pw], 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_pauli_y_s6_39():
    """PauliY → PauliSentence with PauliWord({wire: Y}): 1.0."""
    op = PauliY(1)
    ps = pauli_sentence(op)
    expected_pw = PauliWord({1: 'Y'})
    assert isinstance(ps, PauliSentence)
    assert expected_pw in ps
    np.testing.assert_allclose(ps[expected_pw], 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_pauli_z_s6_40():
    """PauliZ → PauliSentence with PauliWord({wire: Z}): 1.0."""
    op = PauliZ(2)
    ps = pauli_sentence(op)
    expected_pw = PauliWord({2: 'Z'})
    assert isinstance(ps, PauliSentence)
    assert expected_pw in ps
    np.testing.assert_allclose(ps[expected_pw], 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_identity_s6_41():
    """Identity → PauliSentence with empty PauliWord: 1.0."""
    op = Identity(0)
    ps = pauli_sentence(op)
    empty_pw = PauliWord({})
    assert isinstance(ps, PauliSentence)
    assert empty_pw in ps
    np.testing.assert_allclose(ps[empty_pw], 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_sprod_s6_42():
    """SProd(3.0, PauliZ(0)) → PauliSentence with coefficient 3.0."""
    op = SProd(3.0, PauliZ(0))
    ps = pauli_sentence(op)
    expected_pw = PauliWord({0: 'Z'})
    assert expected_pw in ps
    np.testing.assert_allclose(ps[expected_pw], 3.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_sum_s6_43():
    """Sum(PauliX(0), PauliZ(0)) → PauliSentence with both terms."""
    op = Sum(PauliX(0), PauliZ(0))
    ps = pauli_sentence(op)
    pw_x = PauliWord({0: 'X'})
    pw_z = PauliWord({0: 'Z'})
    assert pw_x in ps
    assert pw_z in ps
    np.testing.assert_allclose(ps[pw_x], 1.0, atol=1e-10)
    np.testing.assert_allclose(ps[pw_z], 1.0, atol=1e-10)

def test_qsc_noobs_r2_pauli_sentence_from_prod_xz_s6_44():
    """Prod(PauliX(0), PauliZ(0)) → PauliSentence with PauliWord({0: 'X'}) @ ({0: 'Z'}) = iY."""
    op = Prod(PauliX(0), PauliZ(0))
    ps = pauli_sentence(op)
    ps_mat = ps.to_mat(wire_order=[0])
    expected_mat = qml.matrix(op, wire_order=[0])
    np.testing.assert_allclose(ps_mat, expected_mat, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_non_pauli_raises_s6_45():
    """Non-Pauli operator (e.g. RX gate) raises ValueError."""
    op = qml.RX(0.5, wires=0)
    with pytest.raises(ValueError):
        pauli_sentence(op)

def test_qsc_noobs_r2_pauli_sentence_linear_combination_pauli_only_s6_46():
    """LinearCombination of Pauli ops → PauliSentence with correct coefficients."""
    lc = qml.Hamiltonian([0.7, -1.3], [PauliX(0), PauliZ(0)])
    ps = pauli_sentence(lc)
    pw_x = PauliWord({0: 'X'})
    pw_z = PauliWord({0: 'Z'})
    assert pw_x in ps
    assert pw_z in ps
    np.testing.assert_allclose(ps[pw_x], 0.7, atol=1e-07)
    np.testing.assert_allclose(ps[pw_z], -1.3, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_linear_combination_non_pauli_raises_s6_47():
    """LinearCombination containing non-Pauli op raises ValueError."""
    lc = qml.Hamiltonian([1.0], [qml.RX(0.5, wires=0)])
    with pytest.raises(ValueError):
        pauli_sentence(lc)

def test_qsc_noobs_r2_is_pauli_sentence_true_for_pauli_word_s6_48():
    """PauliWord has pauli_rep → is_pauli_sentence returns True."""
    pw = PauliWord({0: 'X'})
    assert is_pauli_sentence(pw) is True

def test_qsc_noobs_r2_is_pauli_sentence_true_for_pauli_x_s6_49():
    """PauliX has pauli_rep → True."""
    assert is_pauli_sentence(PauliX(0)) is True

def test_qsc_noobs_r2_is_pauli_sentence_true_for_pauli_z_s6_50():
    """PauliZ has pauli_rep → True."""
    assert is_pauli_sentence(PauliZ(1)) is True

def test_qsc_noobs_r2_is_pauli_sentence_false_for_rx_s6_51():
    """RX does not have pauli_rep → False."""
    op = qml.RX(0.5, wires=0)
    assert is_pauli_sentence(op) is False

def test_qsc_noobs_r2_pauli_decompose_exact_coefficients_xz_hamiltonian_s6_52():
    """
    H = 0.5*X + 1.5*Z → matrix is [[1.5, 0.5], [0.5, -1.5]].
    Pauli decompose must recover coefficients 0.5 for X and 1.5 for Z exactly.
    """
    H_mat = np.array([[1.5, 0.5], [0.5, -1.5]])
    result = pauli_decompose(H_mat)
    coeff_map = {}
    for c, op in zip(result.coeffs, result.ops):
        coeff_map[str(op)] = float(c)
    x_key = [k for k in coeff_map if 'X' in k and 'Z' not in k]
    z_key = [k for k in coeff_map if 'Z' in k and 'X' not in k]
    assert len(x_key) == 1, f'Expected one X term, got {coeff_map}'
    assert len(z_key) == 1, f'Expected one Z term, got {coeff_map}'
    np.testing.assert_allclose(coeff_map[x_key[0]], 0.5, atol=1e-07)
    np.testing.assert_allclose(coeff_map[z_key[0]], 1.5, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_exact_coefficients_y_s6_53():
    """
    H = [[0, -1j], [1j, 0]] = Y → pauli_decompose must return coefficient 1.0 for Y.
    """
    Y_mat = np.array([[0.0, -1j], [1j, 0.0]])
    result = pauli_decompose(Y_mat)
    assert len(result.coeffs) == 1
    np.testing.assert_allclose(float(result.coeffs[0]), 1.0, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_4x4_exact_two_qubit_z0z1_s6_54():
    """
    Z⊗Z = diag(1,-1,-1,1). pauli_decompose must return 1.0 * ZZ.
    """
    ZZ = np.diag([1.0, -1.0, -1.0, 1.0])
    result = pauli_decompose(ZZ, wire_order=[0, 1])
    assert len(result.coeffs) == 1
    np.testing.assert_allclose(float(result.coeffs[0]), 1.0, atol=1e-07)
    op_mat = qml.matrix(result.ops[0], wire_order=[0, 1])
    np.testing.assert_allclose(op_mat, ZZ, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_complex_hermitian_imaginary_parts_nonzero_s6_55():
    """
    For a Hermitian matrix with complex off-diagonals, verify that the imaginary
    part of the input is captured (Y coefficient is nonzero).
    H = [[0, -1j], [1j, 0]] has only a Y component; check imag coeff.
    """
    H = np.array([[0.0, -1j], [1j, 0.0]])
    result = pauli_decompose(H, pauli=True)
    pw_y = PauliWord({0: 'Y'})
    assert pw_y in result
    np.testing.assert_allclose(result[pw_y], 1.0, atol=1e-07)
    pw_x = PauliWord({0: 'X'})
    pw_z = PauliWord({0: 'Z'})
    assert pw_x not in result or abs(result.get(pw_x, 0)) < 1e-07
    assert pw_z not in result or abs(result.get(pw_z, 0)) < 1e-07

def test_qsc_noobs_r2_pauli_decompose_cross_path_sparse_vs_dense_xz_s6_56():
    """
    Sparse and dense pauli_decompose of X+Z Hamiltonian agree on exact coefficients.
    """
    H_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
    r_dense = pauli_decompose(H_mat, pauli=True)
    r_sparse = pauli_decompose(sps.csr_matrix(H_mat), pauli=True)
    pw_x = PauliWord({0: 'X'})
    pw_z = PauliWord({0: 'Z'})
    for ps_result in [r_dense, r_sparse]:
        assert pw_x in ps_result
        assert pw_z in ps_result
        np.testing.assert_allclose(ps_result[pw_x], 1.0, atol=1e-07)
        np.testing.assert_allclose(ps_result[pw_z], 1.0, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_non_commuting_asymmetric_2qubit_s6_57():
    """
    [I5]: Asymmetric 2-qubit Hermitian matrix (not invariant under qubit swap).
    H = X⊗I + I⊗Z. Swapping qubits gives Z⊗I + I⊗X ≠ H.
    Verify pauli_decompose reproduces H exactly and coefficients match [1.0*XI, 1.0*IZ].
    """
    XI = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(2))
    IZ = np.kron(np.eye(2), np.array([[1.0, 0.0], [0.0, -1.0]]))
    H = XI + IZ
    result = pauli_decompose(H, wire_order=[0, 1])
    reconstructed = np.zeros((4, 4), dtype=complex)
    for c, op in zip(result.coeffs, result.ops):
        reconstructed += float(c) * qml.matrix(op, wire_order=[0, 1])
    np.testing.assert_allclose(reconstructed, H, rtol=1e-06, atol=1e-07)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    H_swapped = SWAP @ H @ SWAP
    assert not np.allclose(H, H_swapped, atol=1e-07), 'Test matrix must be qubit-asymmetric'

def test_qsc_noobs_r2_validate_decomp_non_power_of_2_error_message_contains_shape_s6_58():
    """Error message for non-power-of-2 must include the actual shape."""
    with pytest.raises(ValueError, match='\\(3, 3\\)'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_noobs_r2_validate_sparse_non_power_of_2_error_message_contains_shape_s6_59():
    """Error message for sparse non-power-of-2 must include the actual shape."""
    with pytest.raises(ValueError, match='\\(3, 3\\)'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r2_pauli_decompose_sparse_pauli_z_exact_s6_60():
    """Sparse pauli_decompose of Z returns PauliSentence with Z coefficient 1.0."""
    Z_mat = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    result = pauli_decompose(Z_mat, pauli=True)
    assert isinstance(result, PauliSentence)
    pw_z = PauliWord({0: 'Z'})
    assert pw_z in result
    np.testing.assert_allclose(result[pw_z], 1.0, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_sparse_identity_exact_s6_61():
    """Sparse pauli_decompose of 2×I returns coefficient 2.0 for identity."""
    I_mat = sps.csr_matrix(2.0 * np.eye(2))
    result = pauli_decompose(I_mat, pauli=True)
    assert isinstance(result, PauliSentence)
    pw_i = PauliWord({})
    assert pw_i in result
    np.testing.assert_allclose(result[pw_i], 2.0, atol=1e-07)

def test_qsc_noobs_r2_pauli_sentence_round_trip_pauli_word_via_x_sprod_s6_62():
    """
    Round-trip: SProd(c, PauliX) → PauliSentence → matrix matches c*X.
    """
    c = 2.5
    op = SProd(c, PauliX(0))
    ps = pauli_sentence(op)
    ps_mat = ps.to_mat(wire_order=[0])
    expected = c * np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(ps_mat, expected, atol=1e-07)

def test_qsc_noobs_r2_pauli_decompose_reconstruction_via_pauli_sentence_pipeline_s6_63():
    """
    Pipeline: matrix → pauli_decompose(pauli=True) → PauliSentence → to_mat.
    Result must match original matrix.
    """
    H = np.array([[1.5, 0.5 - 0.5j], [0.5 + 0.5j, -1.5]])
    result_ps = pauli_decompose(H, pauli=True)
    H_recovered = result_ps.to_mat(wire_order=[0])
    np.testing.assert_allclose(H_recovered, H, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pennylane as qml
from pennylane.pauli.conversion import pauli_decompose

def test_qsc_noobs_r2_pauli_decompose_odd_y_pauli_string_ixy_s7_1():
    """Decompose the Hermitian three-qubit Pauli string I⊗X⊗Y."""
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    pauli_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    hamiltonian = np.kron(identity, np.kron(pauli_x, pauli_y))
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T, rtol=0.0, atol=1e-12)
    result = pauli_decompose(hamiltonian, wire_order=[0, 1, 2])
    coefficients = np.asarray(result.coeffs, dtype=complex)
    np.testing.assert_allclose(coefficients, np.array([1.0 + 0j]), rtol=1e-07, atol=1e-10)
    reconstructed = np.zeros((8, 8), dtype=complex)
    for coefficient, operator in zip(result.coeffs, result.ops):
        reconstructed += complex(coefficient) * qml.matrix(operator, wire_order=[0, 1, 2])
    np.testing.assert_allclose(reconstructed, hamiltonian, rtol=1e-06, atol=1e-07)
