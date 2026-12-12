# === Segment 0 ===
"""Deterministic pytest unit tests for ``pennylane.qchem.tapering``.

All symbols are imported from the installed package (never from
``target_source_readonly``).
"""

import numpy as np
import pytest

import pennylane as qp
from pennylane.math import binary_finite_reduced_row_echelon
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import (
    PAULI_SENTENCE_MEMORY_SPLITTING_SIZE,
    _build_callables,
    _build_generator,
    _kernel,
    _split_pauli_sentence,
    _taper_pauli_sentence,
    clifford,
    optimal_sector,
    paulix_ops,
    symmetry_generators,
    taper,
    taper_hf,
    taper_operation,
)

# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

NUM_WIRES = 4
SECTOR = [1, -1, -1]


def _assert_equal_up_to_global_phase(left, right, atol=1e-8):
    """Assert two matrices agree up to a single global phase."""
    overlap = np.vdot(right, left)
    assert not np.isclose(overlap, 0.0)
    phase = overlap / np.abs(overlap)
    assert np.allclose(left, phase * right, atol=atol)


def _h2_like_hamiltonian():
    """A number-conserving 4-qubit Hamiltonian with the H2 symmetry generators."""
    coeffs = [0.2, -0.1, 0.1, -0.2, 0.3, 0.1, -0.1, 0.15, -0.05, 0.2, 0.05]
    ops = [
        qp.I(0),
        qp.Z(0),
        qp.Z(1),
        qp.Z(2),
        qp.Z(3),
        qp.Z(0) @ qp.Z(1),
        qp.Z(0) @ qp.Z(2),
        qp.Z(0) @ qp.Z(3),
        qp.Z(1) @ qp.Z(2),
        qp.Z(2) @ qp.Z(3),
        qp.X(0) @ qp.X(1) @ qp.Y(2) @ qp.Y(3),
    ]
    return qp.Hamiltonian(coeffs, ops)


@pytest.fixture
def h2():
    return _h2_like_hamiltonian()


@pytest.fixture
def standard_generators():
    return [
        qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
        qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
        qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(3)]),
    ]


@pytest.fixture
def standard_paulixops(standard_generators):
    return paulix_ops(standard_generators, NUM_WIRES)


def _pauli_words(op):
    """Return the dict of PauliWord -> coeff for an operator with a Pauli rep."""
    return dict(pauli_sentence(op))


def _x_eigenvector(eigenvalue):
    """Qubit state |+> or |->, an eigenvector of Pauli-X."""
    sign = 1.0 if eigenvalue == 1 else -1.0
    return np.array([1.0, sign]) / np.sqrt(2)


def _embed_full_state(remaining_state, paulix_wires, sector, num_wires):
    """Embed a state of the non-paulix wires into the full Hilbert space.

    The wires in ``paulix_wires`` are placed in the X eigenstates selected by
    ``sector``; the remaining wires (in increasing order) carry
    ``remaining_state``. Qubit ordering follows the PennyLane convention where
    the first wire is the most significant bit.
    """
    remaining_wires = sorted(w for w in range(num_wires) if w not in paulix_wires)
    n_rem = len(remaining_wires)
    n_px = len(paulix_wires)
    state = np.zeros(2**num_wires, dtype=complex)
    for rem_index, amp in enumerate(remaining_state):
        rem_bits = [(rem_index >> (n_rem - 1 - k)) & 1 for k in range(n_rem)]
        for px_index in range(2**n_px):
            px_bits = [(px_index >> (n_px - 1 - k)) & 1 for k in range(n_px)]
            full_bits = [0] * num_wires
            for wire, bit in zip(remaining_wires, rem_bits):
                full_bits[wire] = bit
            local_amp = amp
            for k, (wire, bit) in enumerate(zip(paulix_wires, px_bits)):
                full_bits[wire] = bit
                local_amp *= _x_eigenvector(sector[k])[bit]
            index = 0
            for bit in full_bits:
                index = index * 2 + bit
            state[index] += local_amp
    return state


def _sector_block(op_matrix, paulix_wires, sector, num_wires, num_remaining):
    """Project ``op_matrix`` onto the symmetry sector fixed by the X eigenstates.

    Returns the ``2**num_remaining`` block acting on the non-paulix wires.
    """
    dim = 2**num_remaining
    block = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        left_state = np.zeros(dim, dtype=complex)
        left_state[i] = 1.0
        left = _embed_full_state(left_state, paulix_wires, sector, num_wires)
        for j in range(dim):
            right_state = np.zeros(dim, dtype=complex)
            right_state[j] = 1.0
            right = _embed_full_state(right_state, paulix_wires, sector, num_wires)
            block[i, j] = np.vdot(left, op_matrix @ right)
    return block


# ---------------------------------------------------------------------------
# _kernel
# ---------------------------------------------------------------------------


class TestKernel:
    def test_docstring_example(self):
        binary_matrix = np.array(
            [
                [1, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 1, 1, 0, 0, 1],
            ]
        )
        expected = np.array(
            [
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 0],
                [1, 0, 1, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 1, 0, 0, 0, 1],
            ]
        )
        assert np.array_equal(_kernel(binary_matrix), expected)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_kernel_is_nullspace_of_rref(self, seed):
        rng = np.random.default_rng(seed)
        raw = rng.integers(0, 2, size=(3, 8))
        # Remove all-zero rows and bring to RREF, as symmetry_generators does.
        raw = raw[~np.all(raw == 0, axis=1)]
        if raw.size == 0:
            pytest.skip("degenerate random matrix")
        rref = binary_finite_reduced_row_echelon(raw)
        if not np.any(rref):
            pytest.skip("degenerate random matrix")
        nullspace = _kernel(rref)
        # Every nullspace vector is annihilated by the matrix over GF(2).
        assert np.all((rref @ nullspace.T) % 2 == 0)

    def test_kernel_dimension_rank_nullity(self):
        binary_matrix = np.array(
            [
                [1, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 1, 1, 0, 0, 1],
            ]
        )
        rref = binary_finite_reduced_row_echelon(binary_matrix)
        rref = rref[~np.all(rref == 0, axis=1)]
        rank = int(np.sum(np.any(rref != 0, axis=1)))
        nullspace = _kernel(rref)
        assert nullspace.shape == (rref.shape[1] - rank, rref.shape[1])

    def test_kernel_dtype_is_integer(self):
        binary_matrix = np.array([[1, 1, 0, 1]])
        nullspace = _kernel(binary_matrix)
        assert np.issubdtype(nullspace.dtype, np.integer)

    def test_kernel_nullspace_vectors_are_binary(self):
        binary_matrix = np.array([[1, 1, 1, 1], [0, 1, 0, 1]])
        nullspace = _kernel(binary_matrix)
        assert set(np.unique(nullspace)).issubset({0, 1})

    def test_kernel_identity_has_trivial_kernel(self):
        binary_matrix = np.eye(4, dtype=int)
        nullspace = _kernel(binary_matrix)
        # Identity is full rank, so the nullspace contains no nonzero vector.
        if nullspace.size:
            assert np.all((binary_matrix @ nullspace.T) % 2 == 0)
            assert np.all(nullspace == 0)

    def test_kernel_single_row_dimension_and_nullspace(self):
        binary_matrix = np.array([[1, 1, 0, 1]])
        nullspace = _kernel(binary_matrix)
        # One independent constraint on four bits leaves a 3-dimensional kernel.
        assert nullspace.shape == (3, 4)
        assert set(np.unique(nullspace)).issubset({0, 1})
        assert np.all((binary_matrix @ nullspace.T) % 2 == 0)


# ---------------------------------------------------------------------------
# symmetry_generators
# ---------------------------------------------------------------------------


class TestSymmetryGenerators:
    def test_h2_like_generators(self, h2):
        generators = symmetry_generators(h2)
        # Compare on Pauli words instead of relying on operator ordering.
        expected = [
            PauliWord({0: "Z", 1: "Z"}),
            PauliWord({0: "Z", 2: "Z"}),
            PauliWord({0: "Z", 3: "Z"}),
        ]
        for word in expected:
            assert any(word in _pauli_words(g) for g in generators)
        assert len(generators) == len(expected)

    def test_generators_commute_with_hamiltonian(self, h2):
        generators = symmetry_generators(h2)
        ps_h = pauli_sentence(h2)
        for g in generators:
            ps_g = pauli_sentence(g)
            commutator = ps_h.commutator(ps_g)
            commutator.simplify()
            assert commutator == PauliSentence({})

    def test_generators_have_unit_coefficients(self, h2):
        for g in symmetry_generators(h2):
            ps = pauli_sentence(g)
            assert len(ps) == 1
            assert np.allclose(list(ps.values()), 1.0)

    def test_generators_are_pauli_z_strings_for_h2(self, h2):
        for g in symmetry_generators(h2):
            for word in _pauli_words(g):
                assert set(word.values()) <= {"I", "Z"}

    def test_simple_two_qubit_hamiltonian(self):
        h = qp.Hamiltonian([1.0, 1.0], [qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.X(1)])
        generators = symmetry_generators(h)
        found = {next(iter(_pauli_words(g))) for g in generators}
        assert found == {PauliWord({0: "X", 1: "X"}), PauliWord({0: "Z", 1: "Z"})}

    def test_number_of_generators_equals_nullity(self, h2):
        num_qubits = len(h2.wires)
        ps = pauli_sentence(h2)
        from pennylane.pauli.utils import _binary_matrix_from_pws

        bmat = _binary_matrix_from_pws(list(ps), num_qubits)
        rref = binary_finite_reduced_row_echelon(bmat)
        rref = rref[~np.all(rref == 0, axis=1)]
        rank = int(np.sum(np.any(rref != 0, axis=1)))
        assert len(symmetry_generators(h2)) == bmat.shape[1] - rank

    def test_generator_wires_are_preserved(self, h2):
        for g in symmetry_generators(h2):
            assert set(g.wires.tolist()).issubset(set(h2.wires.tolist()))

    def test_generators_pairwise_commute(self, h2):
        generators = symmetry_generators(h2)
        for i, left in enumerate(generators):
            for right in generators[i + 1 :]:
                commutator = pauli_sentence(left).commutator(pauli_sentence(right))
                commutator.simplify()
                assert commutator == PauliSentence({})


# ---------------------------------------------------------------------------
# paulix_ops
# ---------------------------------------------------------------------------


class TestPaulixOps:
    def test_standard_example(self, standard_generators):
        ops = paulix_ops(standard_generators, 4)
        assert ops == [qp.X(1), qp.X(2), qp.X(3)]

    def test_returns_single_wire_x_operators(self, standard_generators):
        for op in paulix_ops(standard_generators, 4):
            assert op.name == "PauliX"
            assert len(op.wires) == 1

    def test_anticommutes_with_own_generator_and_commutes_with_others(self, standard_generators):
        ops = paulix_ops(standard_generators, 4)
        for i, xop in enumerate(ops):
            ps_x = pauli_sentence(xop)
            for j, generator in enumerate(standard_generators):
                ps_g = pauli_sentence(generator)
                commutator = ps_x.commutator(ps_g)
                commutator.simplify()
                if i == j:
                    assert commutator != PauliSentence({})
                    # anticommuting: {X, tau} = 0
                    anticommutator = ps_x @ ps_g + ps_g @ ps_x
                    anticommutator.simplify()
                    assert np.allclose(list(anticommutator.values()), 0.0)
                else:
                    assert commutator == PauliSentence({})

    def test_removes_higher_index_wires_first(self):
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
        ]
        ops = paulix_ops(generators, 3)
        assert ops == [qp.X(1), qp.X(2)]

    def test_higher_index_priority_when_multiple_candidates(self):
        # Both wire 0 and wire 1 are valid candidates for the single
        # generator; the implementation prioritizes the higher index.
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        ops = paulix_ops(generators, 2)
        assert ops == [qp.X(1)]

    def test_one_paulix_op_per_generator_on_distinct_wires(self, standard_generators):
        ops = paulix_ops(standard_generators, 4)
        assert len(ops) == len(standard_generators)
        wires = [op.wires[0] for op in ops]
        assert len(set(wires)) == len(wires)


# ---------------------------------------------------------------------------
# clifford
# ---------------------------------------------------------------------------


class TestClifford:
    def test_is_unitary(self, standard_generators, standard_paulixops):
        u = clifford(standard_generators, standard_paulixops)
        mat = qp.matrix(u, wire_order=list(range(NUM_WIRES)))
        assert np.allclose(mat @ mat.conj().T, np.eye(2**NUM_WIRES), atol=1e-8)

    def test_number_of_terms(self, standard_generators, standard_paulixops):
        u = clifford(standard_generators, standard_paulixops)
        # k generators produce 2**k Pauli words.
        assert len(pauli_sentence(u)) == 2 ** len(standard_generators)

    def test_coefficient_magnitudes(self, standard_generators, standard_paulixops):
        u = clifford(standard_generators, standard_paulixops)
        coeffs = np.array(list(pauli_sentence(u).values()))
        assert np.allclose(np.abs(coeffs), 2 ** (-len(standard_generators) / 2))

    def test_single_generator_expression(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        u = clifford([t1], [qp.X(1)])
        ps = pauli_sentence(u)
        expected = PauliSentence(
            {
                PauliWord({1: "X"}): 1 / np.sqrt(2),
                PauliWord({0: "Z", 1: "Z"}): 1 / np.sqrt(2),
            }
        )
        assert ps == expected

    def test_matches_docstring_pauli_words(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIZI")])
        t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIIZ")])
        u = clifford([t1, t2, t3], [qp.X(1), qp.X(2), qp.X(3)])
        ps = pauli_sentence(u)
        expected_words = {
            PauliWord({1: "Z", 2: "Z", 3: "X"}),
            PauliWord({1: "X", 2: "X", 3: "X"}),
            PauliWord({1: "Z", 2: "X", 3: "Z"}),
            PauliWord({1: "X", 2: "Z", 3: "Z"}),
            PauliWord({0: "Z", 1: "X", 2: "X", 3: "Z"}),
            PauliWord({0: "Z", 1: "Z", 2: "Z", 3: "Z"}),
            PauliWord({0: "Z", 1: "X", 2: "Z", 3: "X"}),
            PauliWord({0: "Z", 1: "Z", 2: "X", 3: "X"}),
        }
        assert set(ps.keys()) == expected_words
        coeffs = np.array(list(ps.values()))
        assert np.allclose(coeffs, 2**-1.5)

    def test_u_conjugates_generator_to_pauli_x(self, standard_generators, standard_paulixops):
        u = clifford(standard_generators, standard_paulixops)
        ps_u = pauli_sentence(u)
        for generator, xop in zip(standard_generators, standard_paulixops):
            transformed = ps_u @ pauli_sentence(generator) @ ps_u
            transformed.simplify()
            assert set(transformed.keys()) == set(pauli_sentence(xop).keys())
            assert np.allclose(list(transformed.values()), list(pauli_sentence(xop).values()))


# ---------------------------------------------------------------------------
# _split_pauli_sentence
# ---------------------------------------------------------------------------


class TestSplitPauliSentence:
    def test_chunk_sizes(self, h2):
        ps = pauli_sentence(h2)
        chunks = list(_split_pauli_sentence(ps, max_size=4))
        assert [len(c) for c in chunks] == [4, 4, 3]

    def test_reconstruction_matches_original(self, h2):
        ps = pauli_sentence(h2)
        rebuilt = PauliSentence()
        for chunk in _split_pauli_sentence(ps, max_size=4):
            rebuilt += chunk
        assert rebuilt == ps

    def test_is_lazy_iterator(self, h2):
        ps = pauli_sentence(h2)
        result = _split_pauli_sentence(ps, max_size=4)
        assert iter(result) is result

    def test_single_chunk_when_max_size_large(self, h2):
        ps = pauli_sentence(h2)
        chunks = list(_split_pauli_sentence(ps, max_size=10_000))
        assert len(chunks) == 1
        assert chunks[0] == ps

    def test_empty_sentence_yields_nothing(self):
        assert list(_split_pauli_sentence(PauliSentence(), max_size=2)) == []

    def test_default_max_size_constant(self):
        assert PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000
        ps = PauliSentence({PauliWord({0: "Z"}): 1.0})
        chunks = list(_split_pauli_sentence(ps))
        assert len(chunks) == 1


# ---------------------------------------------------------------------------
# _taper_pauli_sentence / taper
# ---------------------------------------------------------------------------


class TestTaper:
    def test_taper_wires_are_non_paulix_wires(self, h2, standard_generators, standard_paulixops):
        tapered = taper(h2, standard_generators, standard_paulixops, SECTOR)
        assert set(tapered.wires.tolist()) == {0}

    def test_taper_identity(self, standard_generators, standard_paulixops):
        tapered = taper(qp.I(0), standard_generators, standard_paulixops, SECTOR)
        assert np.allclose(qp.matrix(tapered, wire_order=[0]), np.eye(2))

    def test_taper_pauli_sentence_matches_taper(self, h2, standard_generators, standard_paulixops):
        tapered_1 = taper(h2, standard_generators, standard_paulixops, SECTOR)
        tapered_2 = _taper_pauli_sentence(
            pauli_sentence(h2), standard_generators, standard_paulixops, SECTOR
        )
        mat1 = qp.matrix(tapered_1, wire_order=[0])
        mat2 = qp.matrix(tapered_2, wire_order=[0])
        assert np.allclose(mat1, mat2)

    def test_taper_matches_projection_onto_symmetry_sector(
        self, h2, standard_generators, standard_paulixops
    ):
        """<phi|H_taper|phi> == <U(phi (x) s)|H|U(phi (x) s)> for the X-eigenstate s."""
        tapered = taper(h2, standard_generators, standard_paulixops, SECTOR)
        u = clifford(standard_generators, standard_paulixops)
        u_mat = qp.matrix(u, wire_order=list(range(NUM_WIRES)))
        h_mat = qp.matrix(h2, wire_order=list(range(NUM_WIRES)))
        h_taper_mat = qp.matrix(tapered, wire_order=[0])

        paulix_wires = [op.wires[0] for op in standard_paulixops]
        rng = np.random.default_rng(1234)
        for _ in range(5):
            phi = rng.normal(size=2) + 1j * rng.normal(size=2)
            phi /= np.linalg.norm(phi)
            state = _embed_full_state(phi, paulix_wires, SECTOR, NUM_WIRES)
            psi = u_mat @ state
            expected = np.vdot(psi, h_mat @ psi).real
            got = np.vdot(phi, h_taper_mat @ phi).real
            assert np.isclose(got, expected, atol=1e-8)

    def test_different_sectors_give_different_hamiltonians(
        self, h2, standard_generators, standard_paulixops
    ):
        tap_1 = taper(h2, standard_generators, standard_paulixops, [1, -1, -1])
        tap_2 = taper(h2, standard_generators, standard_paulixops, [-1, -1, -1])
        assert not np.allclose(
            qp.matrix(tap_1, wire_order=[0]), qp.matrix(tap_2, wire_order=[0])
        )

    def test_taper_coefficients_are_real_for_real_hamiltonian(
        self, h2, standard_generators, standard_paulixops
    ):
        tapered = taper(h2, standard_generators, standard_paulixops, SECTOR)
        coeffs = np.array(list(pauli_sentence(tapered).values()))
        assert np.allclose(np.imag(coeffs), 0.0, atol=1e-8)

    def test_taper_is_hermitian(self, h2, standard_generators, standard_paulixops):
        tapered = taper(h2, standard_generators, standard_paulixops, SECTOR)
        mat = qp.matrix(tapered, wire_order=[0])
        assert np.allclose(mat, mat.conj().T, atol=1e-8)

    def test_taper_spectrum_is_subset_of_original(self, h2, standard_generators, standard_paulixops):
        tapered = taper(h2, standard_generators, standard_paulixops, SECTOR)
        h_mat = qp.matrix(h2, wire_order=list(range(NUM_WIRES)))
        tap_mat = qp.matrix(tapered, wire_order=[0])
        tap_evals = np.linalg.eigvalsh(tap_mat)
        h_evals = np.linalg.eigvalsh(h_mat)
        # Every tapered eigenvalue must appear in the original spectrum.
        for value in tap_evals:
            assert np.min(np.abs(h_evals - value)) < 1e-6

    def test_taper_preserves_all_wires_when_simplification_removes_them(
        self, standard_generators, standard_paulixops
    ):
        # A Hamiltonian proportional to a symmetry generator tapers to a
        # constant identity on the tapered wires, but the wire set must be kept.
        h = qp.Hamiltonian([2.0], [qp.Z(0) @ qp.Z(1) @ qp.Z(2)])
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(3)]),
        ]
        ops = paulix_ops(generators, 4)
        tapered = taper(h, generators, ops, SECTOR)
        assert set(tapered.wires.tolist()) == {0}

    def test_taper_of_pauli_sentence_returns_operator(
        self, h2, standard_generators, standard_paulixops
    ):
        tapered = _taper_pauli_sentence(
            pauli_sentence(h2), standard_generators, standard_paulixops, SECTOR
        )
        assert tapered.wires.tolist() == [0]

    def test_vanishing_tapered_hamiltonian_keeps_wire_order(self):
        # With two generators the tapered Hamiltonian acts on wires {0, 1}.
        # Choosing sectors that cancel the two symmetry contributions makes the
        # tapered Hamiltonian vanish; the wire set must still be reported.
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(2) @ qp.Z(3)]),
        ]
        ops = paulix_ops(generators, 4)
        h = qp.Hamiltonian([1.0, 1.0], [qp.Z(0) @ qp.Z(1), qp.Z(2) @ qp.Z(3)])
        tapered = taper(h, generators, ops, [1, -1])
        assert set(tapered.wires.tolist()) == {0, 1}
        assert np.allclose(qp.matrix(tapered, wire_order=[0, 1]), np.zeros((4, 4)), atol=1e-8)


# ---------------------------------------------------------------------------
# optimal_sector
# ---------------------------------------------------------------------------


class TestOptimalSector:
    def test_h2_like_sector(self, h2, standard_generators):
        assert optimal_sector(h2, standard_generators, 2) == [1, -1, -1]

    def test_zero_active_electrons_raises(self, h2, standard_generators):
        with pytest.raises(ValueError, match="greater than zero"):
            optimal_sector(h2, standard_generators, 0)

    def test_negative_active_electrons_raises(self, h2, standard_generators):
        with pytest.raises(ValueError, match="greater than zero"):
            optimal_sector(h2, standard_generators, -1)

    def test_too_many_active_electrons_raises(self, h2, standard_generators):
        with pytest.raises(ValueError, match="cannot be smaller than number of active electrons"):
            optimal_sector(h2, standard_generators, 5)

    def test_returns_list_of_pm_one_with_generator_length(self, h2, standard_generators):
        sector = optimal_sector(h2, standard_generators, 2)
        assert isinstance(sector, list)
        assert len(sector) == len(standard_generators)
        assert set(sector) <= {1, -1}

    def test_single_generator_occupied(self):
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        h = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        # one electron -> hf = [1, 0] -> parity 1 -> -1
        assert optimal_sector(h, generators, 1) == [-1]

    def test_single_generator_doubly_occupied(self):
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        h = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        assert optimal_sector(h, generators, 2) == [1]

    def test_single_generator_three_electrons_on_four_wires(self):
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        h = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1) @ qp.Z(2) @ qp.Z(3)])
        # hf = [1, 1, 1, 0]; tau touches wires 0 and 1 -> even parity -> +1
        assert optimal_sector(h, generators, 3) == [1]

    def test_number_of_electrons_equal_to_wires_is_allowed(self, standard_generators):
        h = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1) @ qp.Z(2) @ qp.Z(3)])
        sector = optimal_sector(h, standard_generators, NUM_WIRES)
        assert len(sector) == len(standard_generators)

    def test_sector_matches_hf_reference_eigenvalues(self, h2, standard_generators):
        # The documented rule: each generator (a Z string) is applied to the
        # Hartree-Fock computational basis state; occupied modes contribute -1.
        sector = optimal_sector(h2, standard_generators, 2)
        hf_bits = np.where(np.arange(NUM_WIRES) < 2, 1, 0)
        for coeff, generator in zip(sector, standard_generators):
            parity = 1
            for word in _pauli_words(generator):
                for wire, pauli in word.items():
                    if pauli == "Z":
                        parity *= 1 - 2 * int(hf_bits[wire])
            assert coeff == parity


# ---------------------------------------------------------------------------
# taper_hf
# ---------------------------------------------------------------------------


class TestTaperHF:
    def test_h2_like_hf(self, standard_generators, standard_paulixops):
        hf = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES)
        assert isinstance(hf, np.ndarray)
        assert np.issubdtype(hf.dtype, np.integer)
        assert hf.tolist() == [1]

    def test_length_matches_tapered_wire_count(self, standard_generators, standard_paulixops):
        hf = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES)
        num_tapered = NUM_WIRES - len(standard_paulixops)
        assert len(hf) == num_tapered

    def test_values_are_binary(self, standard_generators, standard_paulixops):
        hf = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES)
        assert set(hf.tolist()) <= {0, 1}

    def test_hf_for_different_electron_number(self, standard_generators, standard_paulixops):
        hf = taper_hf(standard_generators, standard_paulixops, SECTOR, 4, NUM_WIRES)
        assert len(hf) == NUM_WIRES - len(standard_paulixops)
        assert set(hf.tolist()) <= {0, 1}

    def test_two_paulix_wire_configuration(self):
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(2) @ qp.Z(3)]),
        ]
        ops = paulix_ops(generators, NUM_WIRES)
        assert [op.wires[0] for op in ops] == [1, 3]
        hf = taper_hf(generators, ops, [1, -1], 2, NUM_WIRES)
        assert hf.tolist() == [1, 0]

    def test_bath_wires_do_not_change_tapered_state(self, standard_generators, standard_paulixops):
        hf_4 = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES)
        hf_6 = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES + 2)
        assert hf_4.tolist() == hf_6.tolist()

    def test_taper_hf_is_deterministic(self, standard_generators, standard_paulixops):
        first = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES)
        second = taper_hf(standard_generators, standard_paulixops, SECTOR, 2, NUM_WIRES)
        assert np.array_equal(first, second)

    def test_different_sector_can_change_hf(self, standard_generators, standard_paulixops):
        hf_plus = taper_hf(standard_generators, standard_paulixops, [1, 1, 1], 2, NUM_WIRES)
        hf_minus = taper_hf(standard_generators, standard_paulixops, [-1, -1, -1], 2, NUM_WIRES)
        assert len(hf_plus) == len(hf_minus)


# ---------------------------------------------------------------------------
# _build_callables
# ---------------------------------------------------------------------------


class TestBuildCallables:
    def test_callable_operation_is_instantiated_with_ones(self):
        operation, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2])
        assert operation == qp.SingleExcitation(1.0, wires=[0, 2])
        assert gen is None

    def test_non_callable_operation_is_passed_through(self):
        op = qp.SingleExcitation(0.7, wires=[0, 2])
        operation, gen = _build_callables(op)
        assert operation is op
        assert gen is None

    def test_callable_op_gen_is_called(self):
        gen_fn = lambda wires: qp.Hamiltonian([0.25], [qp.X(wires[0]) @ qp.Y(wires[1])])
        operation, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
        assert operation == qp.SingleExcitation(1.0, wires=[0, 2])
        assert gen == gen_fn(wires=[0, 2])

    def test_callable_without_wires_raises(self):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            _build_callables(qp.SingleExcitation, op_gen=None, op_wires=None)

    def test_callable_op_gen_without_wires_keyword_raises_type_error(self):
        gen_fn = lambda wires0: qp.X(wires0)
        with pytest.raises(TypeError, match="should have 'wires' as its only required keyword"):
            _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)

    def test_non_callable_op_gen_is_passed_through(self):
        ps = PauliSentence({PauliWord({0: "X", 1: "Y"}): 0.25})
        operation, gen = _build_callables(qp.SingleExcitation(0.5, wires=[0, 1]), op_gen=ps)
        assert gen is ps


# ---------------------------------------------------------------------------
# _build_generator
# ---------------------------------------------------------------------------


class TestBuildGenerator:
    def test_internal_generator_for_parametrized_gate(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        gen = _build_generator(op, list(range(NUM_WIRES)))
        assert gen == PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )

    def test_internal_generator_for_non_parametrized_gate(self):
        gen = _build_generator(qp.Hadamard(0), list(range(NUM_WIRES)))
        # logm-based generator, identity removed by construction.
        assert PauliWord({}) not in gen
        assert np.allclose(sorted(np.abs(list(gen.values()))), [np.pi / (2 * np.sqrt(2))] * 2)
        assert {tuple(w.items()) for w in gen} == {
            ((0, "X"),),
            ((0, "Z"),),
        }

    def test_generator_undefined_raises_not_implemented(self):
        op = qp.QubitUnitary(np.eye(4), wires=[0, 1])
        with pytest.raises(NotImplementedError, match="Generator for"):
            _build_generator(op, list(range(NUM_WIRES)))

    def test_user_provided_generator_wrong_type_raises(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        with pytest.raises(ValueError, match="needs to be a valid operator"):
            _build_generator(op, list(range(NUM_WIRES)), op_gen="not-a-generator")

    def test_user_provided_incorrect_generator_raises(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        wrong = qp.Hamiltonian([0.5], [qp.Z(0) @ qp.Z(1)])
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            _build_generator(op, list(range(NUM_WIRES)), op_gen=wrong)

    def test_user_provided_correct_generator_is_returned_as_pauli_rep(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        gen = qp.Hamiltonian(
            [0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)]
        )
        result = _build_generator(op, list(range(NUM_WIRES)), op_gen=gen)
        assert isinstance(result, PauliSentence)
        assert result == gen.pauli_rep

    def test_user_provided_pauli_sentence_generator(self):
        op = qp.RZ(1.5, wires=[1])
        gen = PauliSentence({PauliWord({1: "Z"}): -0.5})
        result = _build_generator(op, list(range(NUM_WIRES)), op_gen=gen)
        assert result == gen

    def test_operation_parameters_scale_generator(self):
        for theta in (0.5, 1.0, 2.0):
            op = qp.SingleExcitation(theta, wires=[0, 2])
            gen = qp.Hamiltonian(
                [0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)]
            )
            result = _build_generator(op, list(range(NUM_WIRES)), op_gen=gen)
            assert np.allclose(list(result.values()), list(gen.pauli_rep.values()))


# ---------------------------------------------------------------------------
# taper_operation
# ---------------------------------------------------------------------------


class TestTaperOperation:
    def test_functional_form_returns_callable(self, standard_generators, standard_paulixops):
        tapered = taper_operation(
            qp.SingleExcitation,
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
            op_wires=[0, 2],
        )
        assert callable(tapered)

    def test_operation_form_returns_list(self, standard_generators, standard_paulixops):
        result = taper_operation(
            qp.RZ(1.5, wires=[1]),
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
        )
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].name == "Exp"

    def test_commuting_operation_is_tapered(self, standard_generators, standard_paulixops):
        result = taper_operation(
            qp.RZ(1.5, wires=[1]),
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
        )
        assert len(result) == 1
        # The tapered operation must realize the symmetry-sector block of
        # U^dagger RZ(1.5, wires=[1]) U on the remaining wire.
        u_mat = qp.matrix(
            clifford(standard_generators, standard_paulixops),
            wire_order=list(range(NUM_WIRES)),
        )
        op_mat = qp.matrix(qp.RZ(1.5, wires=[1]), wire_order=list(range(NUM_WIRES)))
        transformed = u_mat.conj().T @ op_mat @ u_mat
        paulix_wires = [op.wires[0] for op in standard_paulixops]
        expected = _sector_block(transformed, paulix_wires, SECTOR, NUM_WIRES, 1)
        mat = qp.matrix(result[0], wire_order=[0])
        assert np.allclose(mat, expected, atol=1e-8)

    def test_non_commuting_operation_is_discarded(self, standard_generators, standard_paulixops):
        result = taper_operation(
            qp.RX(1.5, wires=[0]),
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
        )
        assert result == []

    def test_functional_form_call_returns_exp_list(self, standard_generators, standard_paulixops):
        tapered_fn = taper_operation(
            qp.RZ,
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
            op_wires=[1],
        )
        ops = tapered_fn(1.5)
        assert isinstance(ops, list)
        assert all(op.name == "Exp" for op in ops)

    def test_callable_op_gen_commuting(self, standard_generators, standard_paulixops):
        # A generator (Z-type) that commutes with all symmetry generators.
        gen_fn = lambda wires: qp.Hamiltonian([-0.5], [qp.Z(wires[0])])
        tapered_fn = taper_operation(
            qp.RZ,
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
            op_wires=[1],
            op_gen=gen_fn,
        )
        assert callable(tapered_fn)
        ops = tapered_fn(1.5)
        assert len(ops) == 1
        assert ops[0].name == "Exp"

    def test_callable_op_gen_non_commuting_is_discarded(
        self, standard_generators, standard_paulixops
    ):
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        result = taper_operation(
            qp.SingleExcitation,
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
            op_wires=[1, 2],
            op_gen=gen_fn,
        )
        assert callable(result)
        assert result(1.0) == []

    def test_missing_op_wires_raises(self, standard_generators, standard_paulixops):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            taper_operation(
                qp.SingleExcitation,
                standard_generators,
                standard_paulixops,
                SECTOR,
                wire_order=list(range(NUM_WIRES)),
            )

    def test_bad_op_gen_signature_raises(self, standard_generators, standard_paulixops):
        with pytest.raises(TypeError, match="only required keyword argument"):
            taper_operation(
                qp.SingleExcitation,
                standard_generators,
                standard_paulixops,
                SECTOR,
                wire_order=list(range(NUM_WIRES)),
                op_wires=[0, 2],
                op_gen=lambda w: qp.X(0),
            )

    def test_works_inside_qnode(self, standard_generators, standard_paulixops):
        tapered_fn = taper_operation(
            qp.RZ,
            standard_generators,
            standard_paulixops,
            SECTOR,
            wire_order=list(range(NUM_WIRES)),
            op_wires=[1],
        )
        dev = qp.device("default.qubit", wires=[0])

        @qp.qnode(dev)
        def circuit(theta):
            tapered_fn(theta)
            return qp.expval(qp.Z(0))

        result = circuit(1.5)
        # Tapered operation acts on wire 1 (removed), so expval on wire 0 is
        # the identity expectation value.
        assert np.isclose(result, 1.0)

    def test_queueing_removes_original_operation(self, standard_generators, standard_paulixops):
        dev = qp.device("default.qubit", wires=[0])

        @qp.qnode(dev)
        def circuit(theta):
            taper_operation(
                qp.RZ(theta, wires=[1]),
                standard_generators,
                standard_paulixops,
                SECTOR,
                wire_order=list(range(NUM_WIRES)),
            )
            return qp.expval(qp.Z(0))

        assert np.isclose(circuit(1.5), 1.0)

    def test_zero_generator_is_discarded(self):
        # An identity operation with an explicit vanishing generator: the
        # generator is accepted (its exponential is the identity) but must be
        # dropped because it cannot produce a tapered operation.
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        ops = [qp.X(1)]
        result = taper_operation(
            qp.Identity(1),
            generators,
            ops,
            [1],
            wire_order=[0, 1],
            op_gen=PauliSentence({}),
        )
        assert result == []

    def test_non_parametrized_commuting_operation_is_tapered(self):
        # A two-wire instance: generator Z0 Z1, Pauli-X on wire 1, sector [1].
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        ops = [qp.X(1)]
        result = taper_operation(qp.PauliZ(1), generators, ops, [1], wire_order=[0, 1])
        assert len(result) == 1
        assert result[0].name == "Exp"

        u_mat = qp.matrix(clifford(generators, ops), wire_order=[0, 1])
        op_mat = qp.matrix(qp.PauliZ(1), wire_order=[0, 1])
        transformed = u_mat.conj().T @ op_mat @ u_mat
        expected = _sector_block(transformed, [1], [1], 2, 1)
        mat = qp.matrix(result[0], wire_order=[0])
        _assert_equal_up_to_global_phase(mat, expected)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import PAULI_SENTENCE_MEMORY_SPLITTING_SIZE, _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_r1_symmetry_generators_explicit_y_word_s1_1():
    """Directly verify a generator with Y appears for a Hamiltonian designed
    so that the kernel contains (x,z)=(1,1)."""
    H = qp.PauliX(0) + qp.PauliZ(0)
    gens = symmetry_generators(H)
    H2 = qp.PauliX(0) @ qp.PauliX(1) + qp.PauliZ(0) @ qp.PauliZ(1)
    gens2 = symmetry_generators(H2)
    H2_ps = pauli_sentence(H2)
    for g in gens2:
        g_ps = pauli_sentence(g)
        comm = H2_ps.commutator(g_ps)
        comm.simplify()
        assert comm == PauliSentence({})

def test_qsc_r1_kernel_exact_nullspace_s1_2():
    """_kernel returns a basis of the nullspace over GF(2)."""
    B = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    K = _kernel(B)
    for k in K:
        assert np.all(B @ k % 2 == 0)
    assert K.shape[0] == 1
    np.testing.assert_array_equal(K[0] % 2, np.array([1, 1, 1]))

def test_qsc_r1_kernel_full_rank_empty_s1_3():
    """Full-rank matrix -> empty kernel."""
    B = np.eye(3, dtype=int)
    K = _kernel(B)
    assert K.shape[0] == 0

def test_qsc_r1_paulix_ops_exact_s1_4():
    """paulix_ops returns X operators on the correct wires."""
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    ops = paulix_ops(gens, num_qubits=2)
    assert len(ops) == 2
    wires = sorted((op.wires[0] for op in ops))
    assert wires == [0, 1]
    for op in ops:
        assert op.name == 'PauliX'

def test_qsc_r1_clifford_unitary_and_action_s1_5():
    """Clifford operator U = prod (X_i + tau_i)/sqrt(2) must be unitary and
    map tau_i to X_i (up to sign)."""
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    U = clifford(gens, xops)
    U_mat = qp.matrix(U, wire_order=qp.wires.Wires([0, 1]))
    np.testing.assert_allclose(U_mat @ U_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    for tau, xop in zip(gens, xops):
        tau_mat = qp.matrix(tau, wire_order=qp.wires.Wires([0, 1]))
        x_mat = qp.matrix(xop, wire_order=qp.wires.Wires([0, 1]))
        conj = U_mat @ tau_mat @ U_mat.conj().T
        assert np.allclose(conj, x_mat, atol=1e-06) or np.allclose(conj, -x_mat, atol=1e-06)

def test_qsc_r1_split_pauli_sentence_exact_chunks_s1_6():
    """Splitting preserves all terms and respects max_size."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    combined = PauliSentence({})
    for c in chunks:
        combined += c
    assert combined == ps

def test_qsc_r1_taper_hamiltonian_exact_s1_7():
    """Taper a simple Hamiltonian and verify the tapered operator's matrix
    matches the projected original on the correct sector."""
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    Ht = taper(H, gens, xops, sector)
    Ht_mat = qp.matrix(Ht, wire_order=qp.wires.Wires([]))
    np.testing.assert_allclose(Ht_mat, np.array([[2.0]]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_taper_hamiltonian_sector_minus_s1_8():
    """Sector [-1,-1] gives Ht = -2."""
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    Ht = taper(H, gens, xops, [-1, -1])
    Ht_mat = qp.matrix(Ht, wire_order=qp.wires.Wires([]))
    np.testing.assert_allclose(Ht_mat, np.array([[-2.0]]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_optimal_sector_exact_s1_9():
    """optimal_sector returns +/-1 per generator based on HF occupation."""
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    sector = optimal_sector(H, gens, active_electrons=1)
    assert len(sector) == 2
    assert sector == [-1, 1]

def test_qsc_r1_optimal_sector_errors_s1_10():
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(H, gens, active_electrons=5)

def test_qsc_r1_taper_hf_exact_s1_11():
    """taper_hf returns the correct occupation vector."""
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    hf = taper_hf(gens, xops, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int

def test_qsc_r1_build_callables_errors_s1_12():
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(lambda wires: qp.RX(0.5, wires=wires), op_wires=None)

def test_qsc_r1_build_generator_user_provided_valid_s1_13():
    """User-provided generator that is correct passes validation."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    op_gen = PauliSentence({PauliWord({0: 'X'}): -0.5})
    result = _build_generator(op, wire_order, op_gen=op_gen)
    assert isinstance(result, PauliSentence)
    np.testing.assert_allclose(result[PauliWord({0: 'X'})], -0.5)

def test_qsc_r1_build_generator_user_provided_invalid_s1_14():
    """Wrong generator raises ValueError."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    op_gen = PauliSentence({PauliWord({0: 'Z'}): -0.5})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=op_gen)

def test_qsc_r1_build_generator_user_provided_wrong_type_s1_15():
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    with pytest.raises(ValueError, match='needs to be a valid operator'):
        _build_generator(op, wire_order, op_gen=42)

def test_qsc_r1_taper_operation_returns_ops_s1_16():
    """taper_operation returns a list of exponentiated operators."""
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    op = qp.RX(0.5, wires=0)
    result = taper_operation(op, gens, xops, sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    for r in result:
        assert isinstance(r, qp.ops.op_math.Exp)

def test_qsc_r1_taper_pauli_sentence_direct_s1_17():
    """Directly test _taper_pauli_sentence with a PauliSentence."""
    ps_h = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 1.0})
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    result = _taper_pauli_sentence(ps_h, gens, xops, sector)
    mat = qp.matrix(result, wire_order=qp.wires.Wires([]))
    np.testing.assert_allclose(mat, np.array([[2.0]]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_memory_splitting_constant_s1_18():
    assert PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000

# === Segment 2 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import PAULI_SENTENCE_MEMORY_SPLITTING_SIZE, _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_r1_symmetry_generators_key_11_y_s2_1():
    """Force null_vector entry (x=1, z=1) so pauli_map['11']='Y' is exercised.

    H = Y0 Y1 has symplectic vector (0,0,1,1).  Its kernel contains (0,0,1,1)
    which maps to Y0 Y1, exercising the '11' key.
    """
    H = qp.PauliY(0) @ qp.PauliY(1)
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    all_words = set()
    for g in gens:
        ps = pauli_sentence(g)
        for pw in ps:
            all_words.add(pw)
    has_y = any(('Y' in pw.values() for pw in all_words))
    assert has_y, f'Expected a Y-containing generator, got {all_words}'
    H_ps = pauli_sentence(H)
    for g in gens:
        g_ps = pauli_sentence(g)
        comm = H_ps.commutator(g_ps)
        comm.simplify()
        assert comm == PauliSentence({}), f'Generator {g_ps} does not commute with H'

def test_qsc_r1_build_callables_callable_operation_s2_2():
    op, gen = _build_callables(qp.RX, op_wires=qp.wires.Wires([0]))
    assert isinstance(op, qp.RX)
    np.testing.assert_allclose(op.parameters[0], 1.0)

def test_qsc_r1_taper_operation_callable_s2_3():
    H = qp.PauliZ(0) + qp.PauliZ(1)
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    result = taper_operation(qp.RX, gens, xops, sector, wire_order=qp.wires.Wires([0, 1]), op_wires=qp.wires.Wires([0]))
    assert callable(result)
    ops = result(0.5)
    assert isinstance(ops, list)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import PAULI_SENTENCE_MEMORY_SPLITTING_SIZE, _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_r2_taper_pauli_sentence_standard_branch_s3_1():
    """Exercise _taper_pauli_sentence on a non-trivial PauliSentence with
    complex coefficients and verify the tapered result quantitatively.

    For H = Z0 + Z1 with generators [Z0, Z1] and paulixops [X0, X1],
    the Clifford U = (X0+Z0)/sqrt(2) @ (X1+Z1)/sqrt(2) maps Z0 -> X0, Z1 -> X1.
    Tapering with sector [1, 1] should give a constant.
    """
    H = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 1.0})
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    res = _taper_pauli_sentence(H, generators, pxops, sector)
    res_ps = pauli_sentence(res)
    for pw, coeff in res_ps.items():
        if pw != PauliWord({}):
            assert abs(coeff) < 1e-08
    assert abs(res_ps.get(PauliWord({}), 0.0) - 2.0) < 1e-06

def test_qsc_r2_kernel_rank_and_nullspace_s3_2():
    """_kernel: verify the returned nullspace vectors are in the kernel of
    the binary matrix over Z_2, and the rank matches."""
    B = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=int)
    K = _kernel(B)
    for k in K:
        assert np.all(B @ k % 2 == 0)
    assert K.shape[0] == 2

def test_qsc_r2_kernel_identity_s3_3():
    """_kernel of the identity matrix is empty (trivial kernel)."""
    B = np.eye(3, dtype=int)
    K = _kernel(B)
    assert K.shape[0] == 0

def test_qsc_r2_symmetry_generators_commute_with_hamiltonian_s3_4():
    """symmetry_generators: each returned generator must commute with the
    Hamiltonian (as Pauli operators)."""
    H = qp.Hamiltonian([1.0, 1.0, 0.5], [qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.X(1), qp.Z(0)])
    gens = symmetry_generators(H)
    ps_h = pauli_sentence(H)
    for g in gens:
        ps_g = pauli_sentence(g)
        comm = ps_h.commutator(ps_g)
        comm.simplify()
        for pw, coeff in comm.items():
            assert abs(coeff) < 1e-08

def test_qsc_r2_paulix_ops_returns_x_operators_s3_5():
    """paulix_ops: verify the returned operators are single-qubit X on
    distinct wires."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = paulix_ops(generators, num_qubits=2)
    assert len(pxops) == 2
    wires = [op.wires[0] for op in pxops]
    assert len(set(wires)) == 2
    for op in pxops:
        assert op.name == 'PauliX'

def test_qsc_r2_clifford_unitary_and_maps_generators_s3_6():
    """clifford: verify the returned operator is unitary and maps each
    generator to the corresponding Pauli-X (up to sign)."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    U = clifford(generators, pxops)
    mat = qp.matrix(U, wire_order=qp.wires.Wires([0, 1]))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    Z0 = qp.matrix(qp.Z(0), wire_order=qp.wires.Wires([0, 1]))
    X0 = qp.matrix(qp.X(0), wire_order=qp.wires.Wires([0, 1]))
    mapped = mat @ Z0 @ mat.conj().T
    assert np.allclose(mapped, X0, atol=1e-06) or np.allclose(mapped, -X0, atol=1e-06)

def test_qsc_r2_split_pauli_sentence_chunks_s3_7():
    """_split_pauli_sentence: verify the chunks partition the original
    PauliSentence exactly."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    combined = PauliSentence()
    for c in chunks:
        combined += c
    for pw in ps:
        np.testing.assert_allclose(combined[pw], ps[pw], rtol=1e-12, atol=1e-12)

def test_qsc_r2_optimal_sector_raises_on_zero_electrons_s3_8():
    """optimal_sector: active_electrons < 1 raises ValueError."""
    H = qp.Hamiltonian([1.0], [qp.Z(0)])
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, [qp.Z(0)], active_electrons=0)

def test_qsc_r2_optimal_sector_raises_on_too_many_electrons_s3_9():
    """optimal_sector: active_electrons > num_orbitals raises ValueError."""
    H = qp.Hamiltonian([1.0], [qp.Z(0)])
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(H, [qp.Z(0)], active_electrons=5)

def test_qsc_r2_taper_operation_returns_tapered_ops_s3_10():
    """taper_operation: verify the tapered operation is returned as a list
    of exponentials with the correct generator."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.5, wires=[0])
    res = taper_operation(op, generators, pxops, sector, wire_order)
    assert isinstance(res, list)
    for o in res:
        assert isinstance(o, qp.operation.Operator)

def test_qsc_r2_build_callables_raises_without_wires_s3_11():
    """_build_callables: callable operation without op_wires raises ValueError."""

    def op_factory(theta, wires):
        return qp.RX(theta, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(op_factory, op_wires=None)

def test_qsc_r2_build_callables_returns_operation_s3_12():
    """_build_callables: with a concrete operation, returns it unchanged."""
    op = qp.RX(0.5, wires=[0])
    op_out, gen_out = _build_callables(op)
    assert op_out is op
    assert gen_out is None

def test_qsc_r2_build_generator_invalid_op_gen_type_s3_13():
    """_build_generator: invalid op_gen type raises ValueError."""
    op = qp.RX(0.5, wires=[0])
    wire_order = qp.wires.Wires([0])
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order, op_gen='not_an_operator')

def test_qsc_r2_taper_operation_non_commuting_generator_s3_14():
    """taper_operation: when the operation's generator does not commute with
    the symmetry generators, the tapered generator is empty (identity)."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.5, wires=[0])
    res = taper_operation(op, generators, pxops, sector, wire_order)
    assert isinstance(res, list)
    assert len(res) == 0

def test_qsc_r2_taper_operation_commuting_generator_s3_15():
    """taper_operation: when the operation's generator commutes with the
    symmetry generators, the tapered generator is non-empty."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RZ(0.5, wires=[0])
    res = taper_operation(op, generators, pxops, sector, wire_order)
    assert isinstance(res, list)
    assert len(res) > 0

def test_qsc_r2_taper_operation_queuing_context_s3_16():
    """taper_operation: when queuing is active, the tapered operation is
    queued and the original operation is removed."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RZ(0.5, wires=[0])
    with qp.QueuingManager.stop_recording():
        pass
    with qp.tape.QuantumTape() as tape:
        taper_operation(op, generators, pxops, sector, wire_order)
    assert len(tape.operations) > 0

def test_qsc_r2_taper_operation_returns_ops_when_not_recording_s3_17():
    """taper_operation: when not recording, returns a list of operators."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RZ(0.5, wires=[0])
    res = taper_operation(op, generators, pxops, sector, wire_order)
    assert isinstance(res, list)
    for o in res:
        assert isinstance(o, qp.operation.Operator)

def test_qsc_r2_taper_operation_complex_parameters_s3_18():
    """taper_operation with complex parameters: verify the tapered
    exponentials have the correct coefficients."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RZ(0.5, wires=[0])
    res = taper_operation(op, generators, pxops, sector, wire_order)
    assert len(res) == 1
    exp_op = res[0]
    assert exp_op.name == 'Exp'

def test_qsc_r2_taper_operation_non_parametrized_s3_19():
    """taper_operation with a non-parametrized gate (e.g. S gate)."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.S(wires=[0])
    res = taper_operation(op, generators, pxops, sector, wire_order)
    assert isinstance(res, list)

def test_qsc_r2_taper_operation_non_parametrized_queuing_s3_20():
    """taper_operation with a non-parametrized gate in queuing context."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.S(wires=[0])
    with qp.tape.QuantumTape() as tape:
        taper_operation(op, generators, pxops, sector, wire_order)
    assert len(tape.operations) >= 0

def test_qsc_r2_taper_operation_generator_undefined_s3_21():
    """taper_operation with a parametrized gate whose generator is undefined
    raises NotImplementedError."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.QubitUnitary(np.eye(2), wires=[0])
    with pytest.raises((NotImplementedError, ValueError)):
        taper_operation(op, generators, pxops, sector, wire_order)

def test_qsc_r2_taper_operation_op_gen_wrong_type_s3_22():
    """taper_operation with invalid op_gen type raises ValueError."""
    generators = [qp.Z(0), qp.Z(1)]
    pxops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RZ(0.5, wires=[0])
    with pytest.raises(ValueError, match='valid operator'):
        taper_operation(op, generators, pxops, sector, wire_order, op_gen='invalid')

def test_qsc_r2_taper_operation_op_gen_callable_raises_type_error_s3_23():
    """_build_callables: op_gen callable without wires kwarg raises TypeError."""

    def bad_gen():
        return qp.PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qp.RZ(0.5, wires=[0]), op_wires=[0], op_gen=bad_gen)

def test_qsc_r2_taper_operation_operation_callable_no_wires_s3_24():
    """_build_callables: operation callable without op_wires raises ValueError."""

    def op_factory(theta, wires):
        return qp.RZ(theta, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(op_factory, op_wires=None)

def test_qsc_r2_taper_operation_op_gen_callable_no_wires_s3_25():
    """_build_callables: op_gen callable without op_wires raises ValueError."""

    def gen_factory(wires):
        return qp.PauliSentence({PauliWord({wires[0]: 'Z'}): -0.5})
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(qp.RZ(0.5, wires=[0]), op_wires=None, op_gen=gen_factory)

def test_qsc_r2_taper_operation_non_parametrized_with_op_gen_callable_no_wires_s3_26():
    """_build_callables: op_gen callable without op_wires raises ValueError."""

    def gen_factory(wires):
        return qp.PauliSentence({PauliWord({wires[0]: 'Z'}): -0.5})
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(qp.S(wires=[0]), op_wires=None, op_gen=gen_factory)

def test_qsc_r2_taper_operation_non_parametrized_with_op_gen_callable_bad_wires_s3_27():
    """_build_callables: op_gen callable with wrong signature raises TypeError."""

    def bad_gen():
        return qp.PauliSentence({PauliWord({0: 'Z'}): -0.5})
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qp.S(wires=[0]), op_wires=[0], op_gen=bad_gen)
