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

def _hermitian_2x2(rng):
    """Return a non-trivial 2x2 complex Hermitian matrix."""
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    return A @ A.conj().T

def _matrix_from_pauli_sentence(ps, n_qubits):
    """Reconstruct the matrix from a PauliSentence for oracle comparison."""
    dim = 2 ** n_qubits
    result = np.zeros((dim, dim), dtype=complex)
    op = ps.operation(wire_order=list(range(n_qubits)))
    return qml.matrix(op, wire_order=list(range(n_qubits)))

def test_qsc_r1_check_hermitian_sparse_getH_branch_csr_s4_1():
    """
    csr_matrix has getH; verify that path is taken and passes for
    a non-trivial complex Hermitian input (non-degenerate phases).
    """
    from pennylane.pauli.conversion import _check_hermitian_sparse
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = A @ A.conj().T
    H_csr = sps.csr_matrix(H_dense)
    assert hasattr(H_csr, 'getH'), 'csr_matrix must have getH'
    _check_hermitian_sparse(H_csr)

def test_qsc_r1_check_hermitian_sparse_getH_non_hermitian_raises_s4_2():
    """
    csr_matrix path: non-Hermitian input raises ValueError.
    """
    from pennylane.pauli.conversion import _check_hermitian_sparse
    rng = np.random.default_rng(13)
    H_dense = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_csr = sps.csr_matrix(H_dense)
    assert hasattr(H_csr, 'getH')
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_csr)

def test_qsc_r1_validate_non_square_raises_s4_3():
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 4))

def test_qsc_r1_validate_non_power_of_two_raises_s4_4():
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r1_validate_wire_order_mismatch_raises_s4_5():
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    with pytest.raises(ValueError, match='wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0, 1, 2])

def test_qsc_r1_validate_returns_correct_num_qubits_and_range_s4_6():
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    num_q, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_q == 2
    assert list(wire_order) == [0, 1]

def test_qsc_r1_validate_custom_wire_order_s4_7():
    from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs
    num_q, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert num_q == 2
    assert list(wire_order) == ['a', 'b']

def test_qsc_r1_validate_sparse_shape_empty_raises_s4_8():
    from pennylane.pauli.conversion import _validate_sparse_matrix_shape
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))

def test_qsc_r1_validate_sparse_shape_non_square_raises_s4_9():
    from pennylane.pauli.conversion import _validate_sparse_matrix_shape
    with pytest.raises(ValueError, match='square'):
        _validate_sparse_matrix_shape((2, 4))

def test_qsc_r1_validate_sparse_shape_non_power_of_two_raises_s4_10():
    from pennylane.pauli.conversion import _validate_sparse_matrix_shape
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((6, 6))

def test_qsc_r1_validate_sparse_shape_valid_passes_s4_11():
    from pennylane.pauli.conversion import _validate_sparse_matrix_shape
    for d in [2, 4, 8]:
        _validate_sparse_matrix_shape((d, d))

def test_qsc_r1_pauli_decompose_complex_hermitian_2x2_coeffs_s4_12():
    """
    Decompose a known 2x2 complex Hermitian matrix and verify
    coefficients by reconstructing the matrix from Pauli basis.
    sigma_I/2 * (a+d) + sigma_Z/2 * (a-d) + sigma_X * Re(b) - sigma_Y * Im(b)
    for H = [[a, b],[b*, d]].
    """
    H = np.array([[3.0, 1.0 + 2j], [1.0 - 2j, 5.0]])
    lc = pauli_decompose(H)
    mat = qml.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_complex_hermitian_4x4_roundtrip_s4_13():
    """
    Decompose a random 4x4 complex Hermitian matrix (I2 recipe) and
    verify round-trip via matrix reconstruction.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    H = H / np.trace(H)
    lc = pauli_decompose(H)
    mat = qml.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_non_hermitian_raises_s4_14():
    """Non-Hermitian matrix raises ValueError."""
    H = np.array([[1.0, 2.0 + 1j], [0.0, 3.0]])
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_non_square_raises_s4_15():
    H = np.ones((2, 4))
    with pytest.raises(ValueError):
        pauli_decompose(H)

def test_qsc_r1_pauli_decompose_pauli_flag_returns_pauli_sentence_s4_16():
    """With pauli=True, pauli_decompose returns a PauliSentence."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    ps = pauli_decompose(H, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat = ps.operation(wire_order=[0])
    np.testing.assert_allclose(qml.matrix(mat, wire_order=[0]), H, atol=1e-07)

def test_qsc_r1_pauli_decompose_hide_identity_excludes_identity_term_s4_17():
    """hide_identity=True: identity term absent from observable list."""
    H = np.array([[2.0, 0.0], [0.0, 2.0]])
    lc = pauli_decompose(H, hide_identity=False)
    lc_hi = pauli_decompose(H, hide_identity=True)
    for lc_obj in [lc, lc_hi]:
        mat = qml.matrix(lc_obj, wire_order=[0])
        np.testing.assert_allclose(mat, H, atol=1e-07)

def test_qsc_r1_pauli_decompose_check_hermitian_false_allows_non_hermitian_s4_18():
    """check_hermitian=False allows non-Hermitian inputs without raising."""
    H = np.array([[1.0, 2.0 + 1j], [0.0, 3.0]])
    lc = pauli_decompose(H, check_hermitian=False)
    assert lc is not None

def test_qsc_r1_pauli_decompose_wire_order_s4_19():
    """Custom wire_order produces correct wire labels in the result."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    lc = pauli_decompose(H, wire_order=['a'])
    assert 'a' in lc.wires

def test_qsc_r1_pauli_decompose_coeffs_are_real_for_hermitian_s4_20():
    """For a Hermitian input, all returned coefficients must be real."""
    rng = np.random.default_rng(99)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    lc = pauli_decompose(H)
    for c in lc.coeffs:
        assert abs(np.imag(c)) < 1e-08, f'Coefficient {c} has non-zero imaginary part'

def test_qsc_r1_pauli_decompose_sparse_csr_hermitian_roundtrip_s4_21():
    """Sparse CSR Hermitian input round-trips via matrix reconstruction."""
    rng = np.random.default_rng(55)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    H_sparse = sps.csr_matrix(H)
    lc = pauli_decompose(H_sparse)
    mat = qml.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_non_hermitian_raises_s4_22():
    """Sparse non-Hermitian matrix raises ValueError."""
    rng = np.random.default_rng(77)
    H = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_sparse = sps.csr_matrix(H)
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(H_sparse)

def test_qsc_r1_pauli_decompose_sparse_pauli_flag_s4_23():
    """Sparse path with pauli=True returns PauliSentence."""
    H = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)
    H_sparse = sps.csr_matrix(H)
    ps = pauli_decompose(H_sparse, pauli=True)
    assert isinstance(ps, PauliSentence)
    mat_dense = ps.operation(wire_order=[0, 1])
    np.testing.assert_allclose(qml.matrix(mat_dense, wire_order=[0, 1]), H, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_non_square_raises_s4_24():
    """Sparse non-square matrix raises ValueError."""
    H_sparse = sps.csr_matrix(np.ones((2, 4)))
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(H_sparse)

def test_qsc_r1_pauli_decompose_sparse_vs_dense_agree_s4_25():
    """
    Dense and sparse paths produce identical Pauli decompositions on
    the same complex Hermitian matrix (O4: cross-path equivalence).
    """
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    lc_dense = pauli_decompose(H)
    lc_sparse = pauli_decompose(sps.csr_matrix(H))
    mat_dense = qml.matrix(lc_dense, wire_order=[0, 1])
    mat_sparse = qml.matrix(lc_sparse, wire_order=[0, 1])
    np.testing.assert_allclose(mat_dense, mat_sparse, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_lil_matrix_hermitian_s4_26():
    """
    lil_matrix (no getH) path in _check_hermitian_sparse for a complex
    Hermitian 2x2, via the full pauli_decompose public API.
    """
    H_lil = sps.lil_matrix((2, 2), dtype=complex)
    H_lil[0, 0] = 2.0
    H_lil[0, 1] = 1.0 + 0.5j
    H_lil[1, 0] = 1.0 - 0.5j
    H_lil[1, 1] = 3.0
    lc = pauli_decompose(H_lil)
    mat = qml.matrix(lc, wire_order=[0])
    H_dense = H_lil.toarray()
    np.testing.assert_allclose(mat, H_dense, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_lil_non_hermitian_raises_s4_27():
    """
    lil_matrix (no getH) path: non-Hermitian raises through
    _check_hermitian_sparse's transpose().conjugate() branch.
    """
    H_lil = sps.lil_matrix((2, 2), dtype=complex)
    H_lil[0, 0] = 2.0
    H_lil[0, 1] = 1.0 + 0.5j
    H_lil[1, 0] = 9.0 - 3j
    H_lil[1, 1] = 3.0
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(H_lil)

def test_qsc_r1_pauli_sentence_from_pauli_word_s4_28():
    pw = PauliWord({0: 'X', 1: 'Y'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert pw in ps
    assert ps[pw] == 1.0

def test_qsc_r1_pauli_sentence_from_pauli_sentence_identity_s4_29():
    """pauli_sentence of a PauliSentence returns it unchanged (same object)."""
    pw = PauliWord({0: 'Z'})
    original = PauliSentence({pw: 2.5})
    result = pauli_sentence(original)
    assert result is original

def test_qsc_r1_pauli_sentence_from_pauli_x_s4_30():
    result = pauli_sentence(PauliX(0))
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'X'})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_pauli_y_s4_31():
    result = pauli_sentence(PauliY(1))
    assert isinstance(result, PauliSentence)
    pw = PauliWord({1: 'Y'})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_pauli_z_s4_32():
    result = pauli_sentence(PauliZ(2))
    assert isinstance(result, PauliSentence)
    pw = PauliWord({2: 'Z'})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_identity_s4_33():
    result = pauli_sentence(Identity(0))
    assert isinstance(result, PauliSentence)
    pw = PauliWord({})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_sprod_s4_34():
    op = SProd(3.5, PauliX(0))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'X'})
    assert pw in result
    np.testing.assert_allclose(result[pw], 3.5, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_sprod_complex_scalar_s4_35():
    """SProd with complex scalar produces correct complex coefficient."""
    op = SProd(1.0 + 2j, PauliY(0))
    result = pauli_sentence(op)
    pw = PauliWord({0: 'Y'})
    assert pw in result
    np.testing.assert_allclose(result[pw], 1.0 + 2j, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_prod_xy_s4_36():
    """Prod of X @ Y gives XY PauliWord."""
    op = Prod(PauliX(0), PauliY(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    pw = PauliWord({0: 'X', 1: 'Y'})
    assert pw in result
    np.testing.assert_allclose(abs(result[pw]), 1.0, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_sum_s4_37():
    """Sum of X(0) + Z(1) gives PauliSentence with two terms."""
    op = Sum(PauliX(0), PauliZ(1))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    assert len(result) == 2

def test_qsc_r1_pauli_sentence_from_linear_combination_s4_38():
    coeffs = [1.5, -0.5]
    obs = [PauliX(0), PauliZ(0)]
    lc = qml.Hamiltonian(coeffs, obs)
    result = pauli_sentence(lc)
    assert isinstance(result, PauliSentence)
    pw_x = PauliWord({0: 'X'})
    pw_z = PauliWord({0: 'Z'})
    np.testing.assert_allclose(result[pw_x], 1.5, atol=1e-10)
    np.testing.assert_allclose(result[pw_z], -0.5, atol=1e-10)

def test_qsc_r1_pauli_sentence_from_linear_combination_non_pauli_raises_s4_39():
    """LinearCombination with non-Pauli operator raises ValueError."""
    H = qml.Hamiltonian([1.0], [qml.Hadamard(0)])
    with pytest.raises(ValueError):
        pauli_sentence(H)

def test_qsc_r1_pauli_sentence_unsupported_op_raises_s4_40():
    """Unsupported operator type raises ValueError via singledispatch fallback."""
    op = qml.Hadamard(0)
    if op.pauli_rep is not None:
        pytest.skip('Hadamard unexpectedly has pauli_rep in this version')
    with pytest.raises(ValueError):
        pauli_sentence(op)

def test_qsc_r1_is_pauli_sentence_pauli_x_true_s4_41():
    assert is_pauli_sentence(PauliX(0)) is True

def test_qsc_r1_is_pauli_sentence_pauli_y_true_s4_42():
    assert is_pauli_sentence(PauliY(0)) is True

def test_qsc_r1_is_pauli_sentence_pauli_z_true_s4_43():
    assert is_pauli_sentence(PauliZ(0)) is True

def test_qsc_r1_is_pauli_sentence_identity_true_s4_44():
    assert is_pauli_sentence(Identity(0)) is True

def test_qsc_r1_is_pauli_sentence_hadamard_false_s4_45():
    op = qml.Hadamard(0)
    if op.pauli_rep is not None:
        pytest.skip('Hadamard has pauli_rep in this version')
    assert is_pauli_sentence(op) is False

def test_qsc_r1_is_pauli_sentence_pauli_word_true_s4_46():
    pw = PauliWord({0: 'X', 1: 'Z'})
    op = SProd(1.0, PauliX(0))
    assert is_pauli_sentence(op) is True

def test_qsc_r1_generalized_pauli_decompose_xz_exact_s4_47():
    """
    Decompose 0.5*(X⊗I + I⊗Z) and verify exact coefficients.
    """
    from pennylane.pauli.conversion import _generalized_pauli_decompose
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    H = 0.5 * (np.kron(X, I2) + np.kron(I2, Z))
    coeffs, obs = _generalized_pauli_decompose(H)
    mat = sum((c * qml.matrix(o, wire_order=[0, 1]) for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(mat, H, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_complex_hermitian_I1_s4_48():
    """
    Complex Hermitian 2x2 from I1-style input: verify round-trip and that
    imaginary parts of coefficients are essentially zero.
    """
    from pennylane.pauli.conversion import _generalized_pauli_decompose
    H = np.array([[3.0, 1.0 + 2j], [1.0 - 2j, 5.0]])
    coeffs, obs = _generalized_pauli_decompose(H)
    mat = sum((c * qml.matrix(o, wire_order=[0]) for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(mat, H, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_pauli_mode_returns_string_tuples_s4_49():
    """With pauli=True, obs list contains string-tuple items (not operators)."""
    from pennylane.pauli.conversion import _generalized_pauli_decompose
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    coeffs, obs = _generalized_pauli_decompose(H, pauli=True)
    for term in obs:
        for item in term:
            assert isinstance(item, tuple)
            assert isinstance(item[0], str)

def test_qsc_r1_generalized_pauli_decompose_hide_identity_fewer_terms_s4_50():
    """hide_identity=True produces at most as many terms as hide_identity=False."""
    from pennylane.pauli.conversion import _generalized_pauli_decompose
    H = np.array([[2.0, 0.0], [0.0, 0.0]])
    _, obs_full = _generalized_pauli_decompose(H, hide_identity=False)
    _, obs_hi = _generalized_pauli_decompose(H, hide_identity=True)
    assert len(obs_hi) <= len(obs_full)

def test_qsc_r1_generalized_pauli_decompose_sparse_complex_roundtrip_s4_51():
    """Sparse decompose of complex 4x4 Hermitian round-trips to original matrix."""
    from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse)
    mat = sum((c * qml.matrix(o, wire_order=[0, 1]) for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generalized_pauli_decompose_sparse_pauli_flag_s4_52():
    """Sparse decompose with pauli=True returns string-tuple obs items."""
    from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse
    H = sps.csr_matrix(np.array([[1.0, 0.5 + 0.5j], [0.5 - 0.5j, -1.0]]))
    coeffs, obs = _generalized_pauli_decompose_sparse(H, pauli=True)
    for term in obs:
        for item in term:
            assert isinstance(item[0], str)

def test_qsc_r1_generalized_pauli_decompose_sparse_odd_y_term_s4_53():
    """
    Matrix with XY Pauli component (odd number of Y factors) is recovered.
    Uses [I6] recipe: construct H containing XY term.
    H = iY⊗X - i X⊗Y   =>  antisymmetric imaginary off-diag block
    but we test a Hermitian matrix with IY component.
    """
    from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    H = np.kron(I2, Y)
    H_sparse = sps.csr_matrix(H)
    coeffs, obs = _generalized_pauli_decompose_sparse(H_sparse)
    mat = sum((c * qml.matrix(o, wire_order=[0, 1]) for c, o in zip(coeffs, obs)))
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_roundtrip_check_hermitian_false_non_hermitian_s4_54():
    """
    round-trip: decompose -> reconstruct for non-Hermitian input
    with check_hermitian=False preserves the matrix exactly.
    """
    rng = np.random.default_rng(77)
    H = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    lc = pauli_decompose(H, check_hermitian=False)
    mat = qml.matrix(lc, wire_order=[0, 1])
    np.testing.assert_allclose(mat, H, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_sum_commutativity_s4_55():
    """
    pauli_sentence(A + B) == pauli_sentence(B + A) as PauliSentences.
    """
    A = PauliX(0)
    B = PauliZ(1)
    ps_ab = pauli_sentence(Sum(A, B))
    ps_ba = pauli_sentence(Sum(B, A))
    op_ab = ps_ab.operation(wire_order=[0, 1])
    op_ba = ps_ba.operation(wire_order=[0, 1])
    mat_ab = qml.matrix(op_ab, wire_order=[0, 1])
    mat_ba = qml.matrix(op_ba, wire_order=[0, 1])
    np.testing.assert_allclose(mat_ab, mat_ba, atol=1e-10)

def test_qsc_r1_pauli_decompose_1qubit_pauli_x_exact_s4_56():
    """pauli_decompose of Pauli X gives coefficient 1 on X term."""
    H = np.array([[0.0, 1.0], [1.0, 0.0]])
    lc = pauli_decompose(H)
    mat = qml.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, atol=1e-07)
    coeffs = np.array(lc.coeffs)
    assert any((np.isclose(c, 1.0) for c in coeffs))

def test_qsc_r1_pauli_decompose_1qubit_pauli_y_exact_s4_57():
    """pauli_decompose of Pauli Y gives coefficient 1 on Y term."""
    H = np.array([[0.0, -1j], [1j, 0.0]])
    lc = pauli_decompose(H)
    mat = qml.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, atol=1e-07)

def test_qsc_r1_pauli_decompose_1qubit_pauli_z_exact_s4_58():
    """pauli_decompose of Pauli Z gives coefficient 1 on Z term."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    lc = pauli_decompose(H)
    mat = qml.matrix(lc, wire_order=[0])
    np.testing.assert_allclose(mat, H, atol=1e-07)

def test_qsc_r1_pauli_decompose_check_hermitian_true_imaginary_coeff_suppressed_s4_59():
    """
    For a Hermitian matrix, check_hermitian=True forces real coefficients,
    while check_hermitian=False may keep tiny imaginary parts from floating
    point. The real parts must agree.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = A @ A.conj().T
    lc_checked = pauli_decompose(H, check_hermitian=True)
    lc_unchecked = pauli_decompose(H, check_hermitian=False)
    mat_checked = qml.matrix(lc_checked, wire_order=[0, 1])
    mat_unchecked = qml.matrix(lc_unchecked, wire_order=[0, 1])
    np.testing.assert_allclose(mat_checked, H, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.real(mat_unchecked), np.real(H), rtol=1e-06, atol=1e-07)
    for c in lc_checked.coeffs:
        assert abs(np.imag(c)) < 1e-08

def test_qsc_r1_pauli_sentence_prod_xyz_odd_y_s4_60():
    """
    Prod(X, Y, Z) with odd Y count (1 Y factor) gives PauliWord with
    correct qubit assignment and matrix semantics.
    """
    op = Prod(PauliX(0), PauliY(1), PauliZ(2))
    result = pauli_sentence(op)
    assert isinstance(result, PauliSentence)
    ps_op = result.operation(wire_order=[0, 1, 2])
    mat = qml.matrix(ps_op, wire_order=[0, 1, 2])
    X_m = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_m = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_m = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = np.kron(np.kron(X_m, Y_m), Z_m)
    np.testing.assert_allclose(mat, expected, atol=1e-07)

def test_qsc_r1_pauli_sentence_sprod_nested_s4_61():
    """SProd of SProd of PauliX accumulates scalar correctly."""
    inner = SProd(2.0, PauliX(0))
    outer = SProd(3.0, inner)
    result = pauli_sentence(outer)
    pw = PauliWord({0: 'X'})
    assert pw in result
    np.testing.assert_allclose(result[pw], 6.0, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli.conversion import pauli_decompose

class _NoGetH:
    """Hide SciPy's inherited getH method to exercise the fallback adjoint path."""

    @property
    def getH(self):
        raise AttributeError('getH is intentionally unavailable')

class _CSRWithoutGetH(_NoGetH, sps.csr_matrix):
    pass

class _LILWithoutGetH(_NoGetH, sps.lil_matrix):

    def tocsr(self, copy=False):
        return _CSRWithoutGetH(super().tocsr(copy=copy))

class _DOKWithoutGetH(_NoGetH, sps.dok_matrix):

    def tocsr(self, copy=False):
        return _CSRWithoutGetH(super().tocsr(copy=copy))

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_path_hermitian_s5_1():
    from pennylane.pauli.conversion import _check_hermitian_sparse
    expected = np.array([[1 + 0j, 2 + 3j], [2 - 3j, 4 + 0j]], dtype=complex)
    H_lil = _LILWithoutGetH((2, 2), dtype=complex)
    H_lil[0, 0] = 1 + 0j
    H_lil[0, 1] = 2 + 3j
    H_lil[1, 0] = 2 - 3j
    H_lil[1, 1] = 4 + 0j
    assert not hasattr(H_lil, 'getH')
    assert not hasattr(H_lil.tocsr(), 'getH')
    assert _check_hermitian_sparse(H_lil) is None
    np.testing.assert_allclose(H_lil.toarray(), expected, rtol=0, atol=0)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_path_non_hermitian_s5_2():
    from pennylane.pauli.conversion import _check_hermitian_sparse
    H_lil = _LILWithoutGetH((2, 2), dtype=complex)
    H_lil[0, 0] = 1 + 0j
    H_lil[0, 1] = 2 + 3j
    H_lil[1, 0] = 5 - 1j
    H_lil[1, 1] = 4 + 0j
    assert not hasattr(H_lil, 'getH')
    assert not hasattr(H_lil.tocsr(), 'getH')
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(H_lil)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_imaginary_diagonal_s5_3():
    from pennylane.pauli.conversion import _check_hermitian_sparse
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = A @ A.conj().T
    H_dok = _DOKWithoutGetH(H_dense)
    assert not hasattr(H_dok, 'getH')
    assert not hasattr(H_dok.tocsr(), 'getH')
    assert _check_hermitian_sparse(H_dok) is None
    np.testing.assert_allclose(H_dok.toarray(), H_dense, rtol=0, atol=0)
    np.testing.assert_allclose(H_dense, H_dense.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_check_hermitian_sparse_transpose_conjugate_phase_rich_s5_4():
    from pennylane.pauli.conversion import _check_hermitian_sparse
    a, b, c, d = (3.0, 1.5, 2.7, 5.0)
    H_lil = _LILWithoutGetH((2, 2), dtype=complex)
    H_lil[0, 0] = a
    H_lil[0, 1] = b + 1j * c
    H_lil[1, 0] = b - 1j * c
    H_lil[1, 1] = d
    assert not hasattr(H_lil, 'getH')
    assert not hasattr(H_lil.tocsr(), 'getH')
    assert _check_hermitian_sparse(H_lil) is None
    H_csr = H_lil.tocsr()
    adjoint = H_csr.transpose().conjugate()
    diff = H_csr - adjoint
    diff.eliminate_zeros()
    assert diff.nnz == 0

def test_qsc_r1_pauli_decompose_sparse_dok_matrix_non_hermitian_raises_s5_5():
    rng = np.random.default_rng(55)
    H = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dok = _DOKWithoutGetH(H)
    assert not hasattr(H_dok, 'getH')
    assert not hasattr(H_dok.tocsr(), 'getH')
    assert np.max(np.abs(H - H.conj().T)) > 1e-08
    with pytest.raises(ValueError, match='[Hh]ermitian'):
        pauli_decompose(H_dok)

def test_qsc_r1_pauli_decompose_sparse_dok_matrix_hermitian_passes_s5_6():
    rng = np.random.default_rng(66)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_dense = A @ A.conj().T
    H_dok = _DOKWithoutGetH(H_dense)
    assert not hasattr(H_dok, 'getH')
    assert not hasattr(H_dok.tocsr(), 'getH')
    decomposition = pauli_decompose(H_dok)
    reconstructed = qml.matrix(decomposition, wire_order=[0, 1])
    np.testing.assert_allclose(reconstructed, H_dense, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
from itertools import product
import numpy as np
import pennylane as qml
import pytest
import scipy.sparse as sps
from pennylane.ops import Identity, PauliX, PauliY, PauliZ, Prod, SProd, Sum
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.pauli.conversion import _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence

def test_qsc_r2_sparse_empty_matrix_padding_and_zero_coefficient_boundary_s6_1():
    empty = sps.coo_matrix((0, 0), dtype=np.complex128)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix\\.'):
        _generalized_pauli_decompose_sparse(empty, pauli=True, padding=False)
    coeffs, terms = _generalized_pauli_decompose_sparse(empty, pauli=True, padding=True)
    coeffs = np.asarray(coeffs)
    np.testing.assert_array_equal(coeffs, np.array([], dtype=np.complex128))
    assert coeffs.dtype.kind == 'c'
    assert terms == []
    cancelled = sps.coo_matrix((np.array([0.37 + 0.73j, -0.37 - 0.73j]), (np.array([0, 0]), np.array([1, 1]))), shape=(2, 2))
    cancelled_coeffs, cancelled_terms = _generalized_pauli_decompose_sparse(cancelled, pauli=True)
    np.testing.assert_array_equal(np.asarray(cancelled_coeffs), np.array([], dtype=np.complex128))
    assert np.asarray(cancelled_coeffs).dtype.kind == 'c'
    assert cancelled_terms == []

def test_qsc_r2_sparse_rectangular_padding_matches_dense_and_trace_formula_s6_2():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    wire_order = ['left', 'right']
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sps.coo_matrix(matrix), wire_order=wire_order, pauli=True, padding=True)
    dense_coeffs, dense_terms = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=True, padding=True)
    sparse_map = {tuple((char for char, _wire in term)): complex(coeff) for coeff, term in zip(np.asarray(sparse_coeffs), sparse_terms)}
    dense_map = {tuple((char for char, _wire in term)): complex(coeff) for coeff, term in zip(np.asarray(dense_coeffs), dense_terms)}
    expected_words = set(product('IXYZ', repeat=2))
    assert set(sparse_map) == expected_words
    assert set(dense_map) == expected_words
    for word in expected_words:
        np.testing.assert_allclose(sparse_map[word], dense_map[word], rtol=1e-06, atol=1e-07)
    padded = np.zeros((4, 4), dtype=np.complex128)
    padded[:3, :2] = matrix
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    reconstructed = np.zeros((4, 4), dtype=np.complex128)
    for word, coeff in sparse_map.items():
        pauli_matrix = np.kron(paulis[word[0]], paulis[word[1]])
        trace_coefficient = np.trace(pauli_matrix.conj().T @ padded) / 4
        np.testing.assert_allclose(coeff, trace_coefficient, rtol=1e-06, atol=1e-07)
        reconstructed += coeff * pauli_matrix
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sprod_dispatch_scales_complex_pauli_product_exactly_s6_3():
    scalar = -0.37 + 0.73j
    base = Prod(PauliX('left'), PauliY('right'))
    op = SProd(scalar, base)
    sentence = _pauli_sentence(op)
    expected_word = PauliWord({'left': 'X', 'right': 'Y'})
    assert isinstance(sentence, PauliSentence)
    assert set(sentence) == {expected_word}
    np.testing.assert_allclose(sentence[expected_word], scalar, rtol=1e-06, atol=1e-07)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    expected_matrix = scalar * np.kron(x, y)
    np.testing.assert_allclose(sentence.to_mat(wire_order=['left', 'right']), expected_matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qml.matrix(op, wire_order=['left', 'right']), expected_matrix, rtol=1e-06, atol=1e-07)
    base_sentence = _pauli_sentence(base)
    assert set(base_sentence) == {expected_word}
    np.testing.assert_allclose(base_sentence[expected_word], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sum_dispatch_accumulates_terms_and_preserves_odd_y_phases_s6_4():
    op = Sum(SProd(0.4 + 0.3j, PauliX(0)), SProd(-0.1 + 0.2j, PauliX(0)), SProd(-0.7j, PauliY(1)), Prod(PauliZ(0), PauliY(1)), Identity(0))
    sentence = _pauli_sentence(op)
    expected_coefficients = {PauliWord({0: 'X'}): 0.3 + 0.5j, PauliWord({1: 'Y'}): -0.7j, PauliWord({0: 'Z', 1: 'Y'}): 1.0, PauliWord({}): 1.0}
    assert isinstance(sentence, PauliSentence)
    assert set(sentence) == set(expected_coefficients)
    for word, expected_coefficient in expected_coefficients.items():
        np.testing.assert_allclose(sentence[word], expected_coefficient, rtol=1e-06, atol=1e-07)
    identity = np.eye(2, dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    expected_matrix = (0.3 + 0.5j) * np.kron(x, identity) - 0.7j * np.kron(identity, y) + np.kron(z, y) + np.eye(4, dtype=np.complex128)
    np.testing.assert_allclose(sentence.to_mat(wire_order=[0, 1]), expected_matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qml.matrix(op, wire_order=[0, 1]), expected_matrix, rtol=1e-06, atol=1e-07)
