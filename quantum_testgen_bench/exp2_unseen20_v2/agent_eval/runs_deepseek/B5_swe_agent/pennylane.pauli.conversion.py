"""Deterministic pytest suite for pennylane.pauli.conversion."""

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp
from pennylane.pauli import conversion as c
from pennylane.pauli import PauliSentence, PauliWord


# ---------------------------------------------------------------------------
# _validate_and_normalize_decomposition_inputs
# ---------------------------------------------------------------------------
class TestValidateAndNormalize:
    def test_default_wire_order(self):
        n, wires = c._validate_and_normalize_decomposition_inputs((4, 4))
        assert n == 2
        assert list(wires) == [0, 1]

    def test_custom_wire_order(self):
        n, wires = c._validate_and_normalize_decomposition_inputs((8, 8), wire_order=["a", "b", "c"])
        assert n == 3
        assert wires == ["a", "b", "c"]

    def test_single_qubit(self):
        n, wires = c._validate_and_normalize_decomposition_inputs((2, 2))
        assert n == 1
        assert list(wires) == [0]

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            c._validate_and_normalize_decomposition_inputs((2, 3))

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            c._validate_and_normalize_decomposition_inputs((3, 3))

    def test_empty_sparse_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            c._validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

    def test_empty_dense_not_checked(self):
        # is_sparse=False -> empty check skipped; log2(0) overflows
        with pytest.raises(OverflowError), np.errstate(divide="ignore"):
            c._validate_and_normalize_decomposition_inputs((0, 0), is_sparse=False)

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            c._validate_and_normalize_decomposition_inputs((4, 4), wire_order=["a"])


# ---------------------------------------------------------------------------
# _validate_sparse_matrix_shape
# ---------------------------------------------------------------------------
class TestValidateSparseShape:
    def test_valid(self):
        assert c._validate_sparse_matrix_shape((4, 4)) is None

    def test_empty(self):
        with pytest.raises(ValueError, match="empty matrix"):
            c._validate_sparse_matrix_shape((0, 0))

    def test_non_square(self):
        with pytest.raises(ValueError, match="should be square"):
            c._validate_sparse_matrix_shape((2, 4))

    def test_non_power_of_two(self):
        with pytest.raises(ValueError, match="power of 2"):
            c._validate_sparse_matrix_shape((3, 3))


# ---------------------------------------------------------------------------
# _check_hermitian_sparse
# ---------------------------------------------------------------------------
class TestCheckHermitianSparse:
    def test_hermitian_ok(self):
        c._check_hermitian_sparse(sps.csr_matrix([[1, 0], [0, 1]]))

    def test_non_hermitian_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            c._check_hermitian_sparse(sps.csr_matrix([[0, 1], [0, 0]]))

    def test_complex_hermitian_ok(self):
        m = sps.csr_matrix(np.array([[1, 1j], [-1j, 2]]))
        c._check_hermitian_sparse(m)


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose (dense)
# ---------------------------------------------------------------------------
A2 = np.array(
    [[-2, -2 + 1j, -2, -2], [-2 - 1j, 0, 0, -1], [-2, 0, -2, -1], [-2, -1, -1, 1j]]
)


class TestGeneralizedPauliDecompose:
    def test_docstring_example(self):
        coeffs, obs = c._generalized_pauli_decompose(A2)
        expected = np.array(
            [
                -1 + 0.25j,
                -1.5 + 0j,
                -0.5 + 0j,
                -1 - 0.25j,
                -1.5 + 0j,
                -1 + 0j,
                -0.5 + 0j,
                1 - 0j,
                0 - 0.25j,
                -0.5 + 0j,
                -0.5 + 0j,
                0 + 0.25j,
            ]
        )
        assert np.allclose(coeffs, expected)
        assert len(obs) == 12

    def test_reconstruction(self):
        coeffs, obs = c._generalized_pauli_decompose(A2)
        mat = sum(co * qp.matrix(o) for co, o in zip(coeffs, obs))
        assert np.allclose(mat, A2)

    def test_pauli_true_returns_pairs(self):
        coeffs, obs = c._generalized_pauli_decompose(A2, pauli=True)
        assert obs[0] == [("I", 0), ("I", 1)]
        assert obs[1] == [("I", 0), ("X", 1)]
        assert all(isinstance(term, list) for term in obs)

    def test_hide_identity(self):
        coeffs, obs = c._generalized_pauli_decompose(A2, hide_identity=True)
        # identity term stays as I(0) @ I(1)
        assert obs[0] == qp.I(0) @ qp.I(1)
        # I(0) @ X(1) becomes X(1)
        assert obs[1] == qp.X(1)

    def test_wire_order(self):
        coeffs, obs = c._generalized_pauli_decompose(A2, wire_order=["a", "b"])
        assert obs[0] == qp.I("a") @ qp.I("b")
        assert obs[1] == qp.I("a") @ qp.X("b")

    def test_padding_rectangular(self):
        A = np.array([[-2, -2 + 1j]])
        coeffs, obs = c._generalized_pauli_decompose(A, padding=True)
        assert np.allclose(coeffs, [-1 + 0j, -1 + 0.5j, -0.5 - 1j, -1 + 0j])
        assert obs == [qp.I(0), qp.X(0), qp.Y(0), qp.Z(0)]

    def test_single_qubit_z(self):
        coeffs, obs = c._generalized_pauli_decompose(np.array([[1, 0], [0, -1]]))
        assert np.allclose(coeffs, [1.0])
        assert obs == [qp.Z(0)]

    def test_identity_matrix(self):
        coeffs, obs = c._generalized_pauli_decompose(np.eye(2))
        assert np.allclose(coeffs, [1.0])
        assert obs == [qp.I(0)]

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            c._generalized_pauli_decompose(np.array([[1, 2, 3], [4, 5, 6]]))

    def test_non_power_of_two_without_padding_raises(self):
        with pytest.raises(ValueError, match="power of 2"):
            c._generalized_pauli_decompose(np.eye(3))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            c._generalized_pauli_decompose(A2, wire_order=["a"])


# ---------------------------------------------------------------------------
# _generalized_pauli_decompose_sparse
# ---------------------------------------------------------------------------
SPARSE_M = sps.csr_matrix(
    [[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]]
)


class TestGeneralizedPauliDecomposeSparse:
    def test_docstring_example(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(SPARSE_M, wire_order=[0, 1])
        assert np.allclose(coeffs, [1.0, 0.5])
        assert terms == [qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.I(1)]

    def test_reconstruction(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(SPARSE_M)
        mat = sum(co * qp.matrix(t) for co, t in zip(coeffs, terms))
        assert np.allclose(mat, SPARSE_M.toarray())

    def test_pauli_true(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(SPARSE_M, pauli=True)
        assert terms[0] == [("Z", 0), ("Z", 1)]
        assert terms[1] == [("X", 0), ("I", 1)]

    def test_hide_identity(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(SPARSE_M, hide_identity=True)
        assert terms[1] == qp.X(0)

    def test_zero_matrix(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(sps.csr_matrix((2, 2)))
        assert coeffs.shape == (0,)
        assert terms == []

    def test_duplicate_entries_summed(self):
        d = sps.coo_matrix(([1.0, 1.0], ([0, 0], [0, 0])), shape=(2, 2))
        coeffs, terms = c._generalized_pauli_decompose_sparse(d)
        assert np.allclose(coeffs, [1.0, 1.0])
        assert terms == [qp.I(0), qp.Z(0)]

    def test_padding(self):
        m = sps.csr_matrix([[1, 0, 0.5], [0, -1, 0]])
        coeffs, terms = c._generalized_pauli_decompose_sparse(m, padding=True)
        assert len(coeffs) == len(terms) == 6

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty matrix"):
            c._generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)))

    def test_empty_padding_ok(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0)), padding=True)
        assert coeffs.shape == (0,)
        assert terms == []

    def test_non_square_without_padding_raises(self):
        with pytest.raises(ValueError, match="should be square"):
            c._generalized_pauli_decompose_sparse(sps.csr_matrix((2, 3)))

    def test_wire_order_mismatch_raises(self):
        with pytest.raises(ValueError, match="not compatible"):
            c._generalized_pauli_decompose_sparse(SPARSE_M, wire_order=["a"])


# ---------------------------------------------------------------------------
# pauli_decompose
# ---------------------------------------------------------------------------
HERM = np.array(
    [[-2, -2 + 1j, -2, -2], [-2 - 1j, 0, 0, -1], [-2, 0, -2, -1], [-2, -1, -1, 0]]
)


class TestPauliDecompose:
    def test_returns_linear_combination(self):
        H = c.pauli_decompose(HERM)
        assert isinstance(H, qp.ops.LinearCombination)

    def test_pauli_true_returns_pauli_sentence(self):
        ps = c.pauli_decompose(HERM, pauli=True)
        assert isinstance(ps, PauliSentence)

    def test_reconstruction(self):
        H = c.pauli_decompose(HERM)
        assert np.allclose(qp.matrix(H), HERM)

    def test_coefficients_real(self):
        ps = c.pauli_decompose(HERM, pauli=True)
        assert all(np.isreal(coeff) for coeff in ps.values())

    def test_wire_order(self):
        ps = c.pauli_decompose(HERM, pauli=True, wire_order=["a", "b"])
        assert PauliWord({"a": "X", "b": "X"}) in ps

    def test_hide_identity(self):
        ps = c.pauli_decompose(HERM, pauli=True, hide_identity=True)
        assert PauliWord({}) in ps

    def test_sparse_input(self):
        sh = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        H = c.pauli_decompose(sh)
        assert np.allclose(qp.matrix(H), sh.toarray())

    def test_sparse_pauli_true(self):
        sh = sps.csr_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        ps = c.pauli_decompose(sh, pauli=True)
        assert isinstance(ps, PauliSentence)
        assert np.isclose(ps[PauliWord({0: "Z", 1: "Z"})], 1.0)

    def test_non_hermitian_dense_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            c.pauli_decompose(np.array([[0, 1], [0, 0]]))

    def test_non_hermitian_sparse_raises(self):
        with pytest.raises(ValueError, match="not Hermitian"):
            c.pauli_decompose(sps.csr_matrix([[0, 1], [0, 0]]))

    def test_check_hermitian_false(self):
        H = c.pauli_decompose(np.array([[0, 1], [0, 0]]), check_hermitian=False)
        assert np.allclose(qp.matrix(H), np.array([[0, 1], [0, 0]]))

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            c.pauli_decompose(np.eye(3))


# ---------------------------------------------------------------------------
# pauli_sentence
# ---------------------------------------------------------------------------
class TestPauliSentence:
    def test_pauli_word(self):
        pw = PauliWord({0: "X"})
        ps = c.pauli_sentence(pw)
        assert ps == PauliSentence({pw: 1.0})

    def test_pauli_sentence_passthrough(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0})
        assert c.pauli_sentence(ps) is ps

    def test_pauli_rep_shortcut(self):
        op = qp.X(0) @ qp.Y(1)
        assert c.pauli_sentence(op) is op.pauli_rep

    def test_pauli_x(self):
        assert c.pauli_sentence(qp.X(0)) == PauliSentence({PauliWord({0: "X"}): 1.0})

    def test_pauli_y(self):
        assert c.pauli_sentence(qp.Y(1)) == PauliSentence({PauliWord({1: "Y"}): 1.0})

    def test_pauli_z(self):
        assert c.pauli_sentence(qp.Z(2)) == PauliSentence({PauliWord({2: "Z"}): 1.0})

    def test_identity(self):
        assert c.pauli_sentence(qp.I(0)) == PauliSentence({PauliWord({}): 1.0})

    def test_prod(self):
        ps = c.pauli_sentence(qp.X(0) @ qp.Y(1))
        assert ps == PauliSentence({PauliWord({0: "X", 1: "Y"}): 1.0})

    def test_sprod(self):
        ps = c.pauli_sentence(2.0 * qp.X(0))
        assert ps == PauliSentence({PauliWord({0: "X"}): 2.0})

    def test_sum(self):
        ps = c.pauli_sentence(qp.X(0) + qp.Y(1))
        assert ps == PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({1: "Y"}): 1.0})

    def test_linear_combination(self):
        op = qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Z(1)])
        ps = c.pauli_sentence(op)
        assert ps == PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 2.0})

    def test_linear_combination_non_pauli_raises(self):
        op = qp.Hamiltonian([1.0], [qp.Hadamard(0)])
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            c.pauli_sentence(op)

    def test_unsupported_op_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            c.pauli_sentence(qp.Hadamard(0))


# ---------------------------------------------------------------------------
# is_pauli_sentence
# ---------------------------------------------------------------------------
class TestIsPauliSentence:
    def test_true_for_pauli(self):
        assert c.is_pauli_sentence(qp.X(0)) is True

    def test_true_for_hamiltonian(self):
        assert c.is_pauli_sentence(qp.Hamiltonian([1.0], [qp.X(0)])) is True

    def test_false_for_non_pauli(self):
        assert c.is_pauli_sentence(qp.Hadamard(0)) is False


# ---------------------------------------------------------------------------
# Refinement: cross-implementation consistency and larger systems
# ---------------------------------------------------------------------------
def _hermitian_3q():
    rng = np.random.default_rng(42)
    M = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    return (M + M.conj().T) / 2


class TestCrossImplementation:
    def test_dense_3q_roundtrip(self):
        H = _hermitian_3q()
        coeffs, obs = c._generalized_pauli_decompose(H)
        mat = sum(co * qp.matrix(o) for co, o in zip(coeffs, obs))
        assert np.allclose(mat, H)

    def test_sparse_3q_roundtrip(self):
        H = _hermitian_3q()
        S = sps.csr_matrix(H)
        coeffs, terms = c._generalized_pauli_decompose_sparse(S)
        mat = sum(co * qp.matrix(t) for co, t in zip(coeffs, terms))
        assert np.allclose(mat, H)

    def test_dense_sparse_agree_as_dicts(self):
        H = _hermitian_3q()
        S = sps.csr_matrix(H)
        cd, od = c._generalized_pauli_decompose(H, pauli=True)
        cs, os_ = c._generalized_pauli_decompose_sparse(S, pauli=True)
        dd = {tuple(t): co for co, t in zip(cd, od)}
        ds = {tuple(t): co for co, t in zip(cs, os_)}
        assert set(dd) == set(ds)
        for k in dd:
            assert np.isclose(dd[k], ds[k])

    def test_pauli_decompose_sparse_matches_dense(self):
        H = _hermitian_3q()
        S = sps.csr_matrix(H)
        assert np.allclose(qp.matrix(c.pauli_decompose(S)), qp.matrix(c.pauli_decompose(H)))

    def test_pauli_decompose_sparse_pauli_matches_dense(self):
        H = _hermitian_3q()
        S = sps.csr_matrix(H)
        a = c.pauli_decompose(S, pauli=True)
        b = c.pauli_decompose(H, pauli=True)
        assert set(a.keys()) == set(b.keys())
        for k in a:
            assert np.isclose(a[k], b[k])


class TestMoreEdgeCases:
    def test_decompose_pauli_word_roundtrip(self):
        op = qp.X(0) @ qp.Z(1)
        coeffs, obs = c._generalized_pauli_decompose(qp.matrix(op))
        mat = sum(co * qp.matrix(o) for co, o in zip(coeffs, obs))
        assert np.allclose(mat, qp.matrix(op))

    def test_sparse_single_qubit(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(sps.csr_matrix([[1, 0], [0, -1]]))
        assert np.allclose(coeffs, [1.0])
        assert terms == [qp.Z(0)]

    def test_sparse_identity(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(sps.csr_matrix(np.eye(2)))
        assert np.allclose(coeffs, [1.0])
        assert terms == [qp.I(0)]

    def test_sparse_padding_rectangular(self):
        m = sps.csr_matrix([[1, 0, 0.5], [0, -1, 0]])
        coeffs, terms = c._generalized_pauli_decompose_sparse(m, padding=True)
        mat = sum(co * qp.matrix(t) for co, t in zip(coeffs, terms))
        padded = np.zeros((4, 4), dtype=complex)
        padded[:2, :3] = m.toarray()
        assert np.allclose(mat, padded)

    def test_dense_padding_rectangular_roundtrip(self):
        A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        coeffs, obs = c._generalized_pauli_decompose(A, padding=True)
        mat = sum(co * qp.matrix(o) for co, o in zip(coeffs, obs))
        padded = np.zeros((4, 4), dtype=complex)
        padded[:2, :3] = A
        assert np.allclose(mat, padded)

    def test_pauli_decompose_identity(self):
        H = c.pauli_decompose(np.eye(2))
        assert np.allclose(qp.matrix(H), np.eye(2))

    def test_pauli_decompose_hide_identity_keeps_identity_term(self):
        ps = c.pauli_decompose(np.eye(2), pauli=True, hide_identity=True)
        assert ps == PauliSentence({PauliWord({}): 1.0})

    def test_pauli_sentence_hamiltonian_roundtrip(self):
        op = qp.Hamiltonian([1.5, -2.0], [qp.X(0) @ qp.Z(1), qp.Y(0)])
        ps = c.pauli_sentence(op)
        assert ps == PauliSentence(
            {PauliWord({0: "X", 1: "Z"}): 1.5, PauliWord({0: "Y"}): -2.0}
        )

    def test_pauli_sentence_nested_sum(self):
        op = qp.X(0) + qp.Y(1) + qp.Z(2)
        ps = c.pauli_sentence(op)
        assert ps == PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({1: "Y"}): 1.0, PauliWord({2: "Z"}): 1.0}
        )

    def test_pauli_sentence_sprod_of_prod(self):
        op = 3.0 * (qp.X(0) @ qp.Z(1))
        ps = c.pauli_sentence(op)
        assert ps == PauliSentence({PauliWord({0: "X", 1: "Z"}): 3.0})

    def test_is_pauli_sentence_pauli_sentence_object(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0})
        assert c.is_pauli_sentence(ps) is True

    def test_is_pauli_sentence_identity(self):
        assert c.is_pauli_sentence(qp.I(0)) is True

    def test_is_pauli_sentence_false_for_hermitian(self):
        assert c.is_pauli_sentence(qp.Hermitian(np.eye(2), wires=0)) is False


class TestDispatchBranches:
    def test_pauli_sentence_sum_with_non_pauli_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            c.pauli_sentence(qp.X(0) + qp.Hadamard(1))

    def test_pauli_sentence_prod_with_non_pauli_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            c.pauli_sentence(qp.X(0) @ qp.Hadamard(1))

    def test_pauli_sentence_sprod_non_pauli_raises(self):
        with pytest.raises(ValueError, match="linear combination of Pauli operators"):
            c.pauli_sentence(2.0 * qp.Hadamard(0))

    def test_sparse_complex_hermitian(self):
        m = sps.csr_matrix(np.array([[0, 1j], [-1j, 0]]))
        ps = c.pauli_decompose(m, pauli=True)
        assert ps == PauliSentence({PauliWord({0: "Y"}): -1.0})

    def test_generalized_decompose_pauli_true_hide_identity(self):
        coeffs, obs = c._generalized_pauli_decompose(A2, pauli=True, hide_identity=True)
        assert obs[0] == [("I", 0), ("I", 1)]
        assert obs[1] == [("X", 1)]

    def test_generalized_decompose_sparse_pauli_true_hide_identity(self):
        coeffs, terms = c._generalized_pauli_decompose_sparse(
            SPARSE_M, pauli=True, hide_identity=True
        )
        assert terms[1] == [("X", 0)]

    def test_pauli_decompose_returns_hamiltonian_type(self):
        H = c.pauli_decompose(HERM)
        assert isinstance(H, qp.Hamiltonian)

    def test_pauli_decompose_coeffs_are_real(self):
        H = c.pauli_decompose(HERM)
        assert all(np.isreal(co) for co in H.coeffs)
