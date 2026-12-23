# === Segment 0 ===
"""Unit tests for pennylane.qchem.tapering."""

import numpy as np
import pytest

import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering as tap


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def h2():
    """H2 molecular Hamiltonian with 4 qubits."""
    symbols = ["H", "H"]
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    return H, n_qubits


@pytest.fixture(scope="module")
def heh_plus():
    """HeH+ molecular Hamiltonian with 4 qubits."""
    symbols = ["He", "H"]
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4589]])
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    return H, n_qubits


@pytest.fixture(scope="module")
def h2_tapering_data(h2):
    H, n_qubits = h2
    gens = tap.symmetry_generators(H)
    px = tap.paulix_ops(gens, n_qubits)
    sector = tap.optimal_sector(H, gens, 2)
    return H, n_qubits, gens, px, sector


@pytest.fixture(scope="module")
def heh_tapering_data(heh_plus):
    H, n_qubits = heh_plus
    gens = tap.symmetry_generators(H)
    px = tap.paulix_ops(gens, n_qubits)
    sector = tap.optimal_sector(H, gens, 2)
    return H, n_qubits, gens, px, sector


# ---------------------------------------------------------------------------
# _kernel
# ---------------------------------------------------------------------------


class TestKernel:
    def test_docstring_example(self):
        bm = np.array(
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
        assert np.array_equal(tap._kernel(bm), expected)

    def test_identity_matrix_has_trivial_kernel(self):
        bm = np.eye(4, dtype=int)
        out = tap._kernel(bm)
        assert out.shape == (0, 4)

    def test_single_all_ones_row(self):
        out = tap._kernel(np.array([[1, 1, 1, 1]]))
        expected = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]])
        assert np.array_equal(out, expected)

    def test_shape_is_nullity_by_num_columns(self):
        bm = np.array([[1, 0, 1, 1], [0, 1, 1, 0]])
        out = tap._kernel(bm)
        assert out.shape == (2, 4)
        assert np.all((bm @ out.T) % 2 == 0)

    def test_kernel_vectors_are_linearly_independent(self):
        rng = np.random.default_rng(1234)
        for _ in range(10):
            bm = rng.integers(0, 2, size=(3, 6))
            out = tap._kernel(bm)
            if out.shape[0] == 0:
                continue
            # rank over Z_2 must equal number of rows (independent basis vectors)
            rank = np.linalg.matrix_rank(out.astype(float))
            assert rank == out.shape[0]

    def test_kernel_orthogonal_to_rref_rows(self):
        from pennylane.math import binary_finite_reduced_row_echelon

        rng = np.random.default_rng(7)
        for _ in range(10):
            bm = rng.integers(0, 2, size=(4, 8))
            rref = binary_finite_reduced_row_echelon(bm)
            if np.any(np.all(rref == 0, axis=0)):
                continue
            rref = rref[~np.all(rref == 0, axis=1)]
            out = tap._kernel(rref)
            assert np.all((rref @ out.T) % 2 == 0)

    def test_output_dtype_is_integer(self):
        out = tap._kernel(np.array([[1, 0, 1]]))
        assert np.issubdtype(out.dtype, np.integer)


# ---------------------------------------------------------------------------
# symmetry_generators
# ---------------------------------------------------------------------------


class TestSymmetryGenerators:
    def test_h2_generators(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        assert [str(g) for g in gens] == ["Z(0) @ Z(1)", "Z(0) @ Z(2)", "Z(0) @ Z(3)"]

    def test_generators_commute_with_hamiltonian(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        ps_h = pauli_sentence(H)
        for g in gens:
            comm = ps_h.commutator(pauli_sentence(g))
            comm.simplify()
            assert comm == PauliSentence({})

    def test_identity_term_is_ignored(self):
        H = qp.Hamiltonian(
            [1.0, 2.0, 0.5],
            [qp.Identity(0), qp.Z(0) @ qp.Z(1), qp.Z(0) @ qp.Z(2)],
        )
        gens = tap.symmetry_generators(H)
        assert len(gens) == 4

    def test_generators_are_operators(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        assert isinstance(gens, list)
        assert all(isinstance(g, qp.operation.Operator) for g in gens)

    def test_single_pauli_hamiltonian(self):
        H = qp.Hamiltonian([1.0], [qp.Z(0)])
        gens = tap.symmetry_generators(H)
        assert [str(g) for g in gens] == ["Z(0)"]

    def test_non_contiguous_wires_are_reindexed(self):
        H = qp.Hamiltonian([1.0, 0.5], [qp.Z(2) @ qp.Z(3), qp.Z(2) @ qp.Z(4)])
        gens = tap.symmetry_generators(H)
        assert [str(g) for g in gens] == [
            "X(0) @ X(1) @ X(2)",
            "Z(0)",
            "Z(1)",
            "Z(2)",
        ]

    def test_generators_form_pauli_group(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        # every generator is a product of Pauli-Z (and possibly X) operators with coeff 1
        for g in gens:
            ps = pauli_sentence(g)
            assert len(ps) == 1
            assert np.allclose(list(ps.values()), 1.0)

    def test_pauli_sentence_input(self):
        ps = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0, PauliWord({0: "X"}): 0.5})
        gens = tap.symmetry_generators(ps)
        assert len(gens) == 2


# ---------------------------------------------------------------------------
# paulix_ops
# ---------------------------------------------------------------------------


class TestPaulixOps:
    def test_docstring_example(self):
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(3)]),
        ]
        ops = tap.paulix_ops(generators, 4)
        assert [str(o) for o in ops] == ["X(1)", "X(2)", "X(3)"]

    def test_returns_pauli_x_operations(self, h2):
        H, n_qubits = h2
        gens = tap.symmetry_generators(H)
        ops = tap.paulix_ops(gens, n_qubits)
        assert all(isinstance(o, qp.X) for o in ops)

    def test_anticommutes_with_own_generator_and_commutes_with_others(self, h2):
        H, n_qubits = h2
        gens = tap.symmetry_generators(H)
        ops = tap.paulix_ops(gens, n_qubits)
        assert len(ops) == len(gens)
        for i, x in enumerate(ops):
            for j, g in enumerate(gens):
                comm = pauli_sentence(x).commutator(pauli_sentence(g))
                comm.simplify()
                if i == j:
                    assert comm != PauliSentence({})
                else:
                    assert comm == PauliSentence({})

    def test_no_paulix_op_for_pure_x_generator(self):
        gens = [qp.Hamiltonian([1.0], [qp.X(0) @ qp.X(1)])]
        assert tap.paulix_ops(gens, 2) == []

    def test_mixed_generator(self):
        gens = [qp.Hamiltonian([1.0], [qp.X(0) @ qp.Z(1)])]
        ops = tap.paulix_ops(gens, 2)
        assert [str(o) for o in ops] == ["X(1)"]

    def test_single_qubit_generator(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0)])]
        ops = tap.paulix_ops(gens, 1)
        assert [str(o) for o in ops] == ["X(0)"]

    def test_empty_generators_raises(self):
        with pytest.raises(TypeError):
            tap.paulix_ops([], 2)

    def test_paulix_ops_accept_pauli_sentence_generators(self):
        gens = [pauli_sentence(qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]))]
        ops = tap.paulix_ops(gens, 2)
        assert [str(o) for o in ops] == ["X(1)"]

    def test_prefers_highest_index_wire(self):
        # Both wires 0 and 1 could anti-commute with Z(0)Z(1); the highest is chosen.
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        ops = tap.paulix_ops(gens, 2)
        assert ops[0].wires.tolist() == [1]


# ---------------------------------------------------------------------------
# clifford
# ---------------------------------------------------------------------------


class TestClifford:
    @staticmethod
    def _generators():
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIZI")])
        t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIIZ")])
        return [t1, t2, t3]

    def test_docstring_example(self):
        gens = self._generators()
        px = [qp.X(1), qp.X(2), qp.X(3)]
        u = tap.clifford(gens, px)
        ps = pauli_sentence(u)
        assert len(ps) == 8
        assert np.allclose(list(ps.values()), 1 / np.sqrt(8))

    def test_is_unitary(self):
        gens = self._generators()
        px = [qp.X(1), qp.X(2), qp.X(3)]
        u = tap.clifford(gens, px)
        mat = qp.matrix(u, wire_order=[0, 1, 2, 3])
        assert np.allclose(mat.conj().T @ mat, np.eye(16))

    def test_maps_generators_to_paulixops(self):
        gens = self._generators()
        px = [qp.X(1), qp.X(2), qp.X(3)]
        u = tap.clifford(gens, px)
        U = qp.matrix(u, wire_order=[0, 1, 2, 3])
        for t, x in zip(gens, px):
            T = qp.matrix(t, wire_order=[0, 1, 2, 3])
            X = qp.matrix(x, wire_order=[0, 1, 2, 3])
            assert np.allclose(U @ T @ U.conj().T, X)

    def test_empty_generators_raises(self):
        with pytest.raises(TypeError):
            tap.clifford([], [])

    def test_single_generator(self):
        g = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        u = tap.clifford(g, [qp.X(1)])
        ps = pauli_sentence(u)
        expected = PauliSentence(
            {PauliWord({1: "X"}): 1 / np.sqrt(2), PauliWord({0: "Z", 1: "Z"}): 1 / np.sqrt(2)}
        )
        assert set(ps.keys()) == set(expected.keys())
        assert np.allclose(list(ps.values()), list(expected.values()))


# ---------------------------------------------------------------------------
# _split_pauli_sentence
# ---------------------------------------------------------------------------


class TestSplitPauliSentence:
    def test_splits_into_chunks(self):
        ps = PauliSentence(
            {
                PauliWord({0: "X"}): 1.0,
                PauliWord({1: "Y"}): 2.0,
                PauliWord({0: "Z", 1: "Z"}): 3.0,
            }
        )
        chunks = list(tap._split_pauli_sentence(ps, max_size=2))
        assert len(chunks) == 2
        assert [len(c) for c in chunks] == [2, 1]
        assert all(isinstance(c, PauliSentence) for c in chunks)

    def test_reconstructs_original(self):
        ps = PauliSentence(
            {
                PauliWord({0: "X"}): 1.0,
                PauliWord({1: "Y"}): 2.0,
                PauliWord({0: "Z", 1: "Z"}): 3.0,
                PauliWord({2: "I"}): 4.0,
            }
        )
        chunks = list(tap._split_pauli_sentence(ps, max_size=3))
        merged = PauliSentence()
        for c in chunks:
            merged += c
        assert merged == ps

    def test_empty_sentence_yields_nothing(self):
        assert list(tap._split_pauli_sentence(PauliSentence(), max_size=2)) == []

    def test_max_size_one(self):
        ps = PauliSentence({PauliWord({i: "Z"}): float(i + 1) for i in range(4)})
        chunks = list(tap._split_pauli_sentence(ps, max_size=1))
        assert len(chunks) == 4
        assert all(len(c) == 1 for c in chunks)

    def test_default_max_size(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0})
        chunks = list(tap._split_pauli_sentence(ps))
        assert len(chunks) == 1
        assert chunks[0] == ps

    def test_max_size_larger_than_sentence(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 2.0})
        chunks = list(tap._split_pauli_sentence(ps, max_size=100))
        assert len(chunks) == 1
        assert chunks[0] == ps


# ---------------------------------------------------------------------------
# _taper_pauli_sentence / taper
# ---------------------------------------------------------------------------


class TestTaper:
    def test_h2_tapered_hamiltonian(self, h2_tapering_data):
        H, n_qubits, gens, px, sector = h2_tapering_data
        Ht = tap.taper(H, gens, px, sector)
        assert Ht.wires.toset() == {0}
        assert np.allclose(
            qp.matrix(Ht, wire_order=Ht.wires),
            qp.matrix(Ht, wire_order=Ht.wires),
        )
        assert len(Ht) == 3

    def test_taper_preserves_ground_state_energy(self, h2_tapering_data):
        H, _, gens, px, sector = h2_tapering_data
        Ht = tap.taper(H, gens, px, sector)
        full_e0 = np.linalg.eigvalsh(qp.matrix(H, wire_order=H.wires))[0]
        taper_e0 = np.linalg.eigvalsh(qp.matrix(Ht, wire_order=Ht.wires))[0]
        assert np.allclose(full_e0, taper_e0, atol=1e-6)

    def test_taper_returns_operator(self, h2_tapering_data):
        H, _, gens, px, sector = h2_tapering_data
        Ht = tap.taper(H, gens, px, sector)
        assert isinstance(Ht, qp.operation.Operator)
        assert isinstance(pauli_sentence(Ht), PauliSentence)

    def test_taper_sector_changes_constant_term(self, h2_tapering_data):
        H, _, gens, px, _ = h2_tapering_data
        H_pos = tap.taper(H, gens, px, [1, 1, 1])
        H_neg = tap.taper(H, gens, px, [-1, -1, -1])
        assert not np.allclose(
            qp.matrix(H_pos, wire_order=H_pos.wires),
            qp.matrix(H_neg, wire_order=H_neg.wires),
        )

    def test_taper_pauli_sentence_returns_real_coeffs_for_real_input(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        ps = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0, PauliWord({0: "X"}): 0.5})
        out = tap._taper_pauli_sentence(ps, gens, px, [1])
        assert out.wires.toset() == {0}
        coeffs = pauli_sentence(out).values()
        assert all(np.isreal(c) for c in coeffs)

    def test_taper_pauli_sentence_keeps_large_imaginary_part(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        ps = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0 + 2.0j})
        out = tap._taper_pauli_sentence(ps, gens, px, [1])
        mat = qp.matrix(out, wire_order=[0])
        assert np.allclose(mat, (1.0 + 2.0j) * np.eye(2))

    def test_taper_pauli_sentence_drops_tiny_imaginary_part(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        ps = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0 + 1e-10j})
        out = tap._taper_pauli_sentence(ps, gens, px, [1])
        coeffs = out.terms()[0]
        assert all(np.isreal(c) for c in coeffs)

    def test_taper_pauli_sentence_keeps_small_nonzero_imaginary_part(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        ps = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0 + 1e-6j})
        out = tap._taper_pauli_sentence(ps, gens, px, [1])
        coeffs = out.terms()[0]
        assert any(np.iscomplex(c) and abs(np.imag(c)) > 0 for c in coeffs)

    def test_taper_pauli_sentence_adds_missing_wires(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]), qp.Hamiltonian([1.0], [qp.Z(1) @ qp.Z(3)])]
        px = [qp.X(2), qp.X(3)]
        ps = PauliSentence({PauliWord({0: "X", 2: "X"}): 1.0})
        out = tap._taper_pauli_sentence(ps, gens, px, [1, 1])
        assert out.wires.toset() == {0, 1}

    def test_taper_invariant_to_memory_splitting(self, h2_tapering_data, monkeypatch):
        H, _, gens, px, sector = h2_tapering_data
        Ht_default = tap.taper(H, gens, px, sector)
        monkeypatch.setattr(tap, "PAULI_SENTENCE_MEMORY_SPLITTING_SIZE", 1)
        Ht_split = tap.taper(H, gens, px, sector)
        assert np.allclose(
            qp.matrix(Ht_default, wire_order=Ht_default.wires),
            qp.matrix(Ht_split, wire_order=Ht_split.wires),
        )

    def test_taper_accepts_pauli_sentence_input(self, h2_tapering_data):
        H, _, gens, px, sector = h2_tapering_data
        Ht_op = tap.taper(H, gens, px, sector)
        Ht_ps = tap.taper(pauli_sentence(H), gens, px, sector)
        assert np.allclose(
            qp.matrix(Ht_op, wire_order=Ht_op.wires),
            qp.matrix(Ht_ps, wire_order=Ht_ps.wires),
        )

    def test_taper_matches_projected_full_hamiltonian(self, h2_tapering_data):
        """The tapered Hamiltonian equals the symmetry-sector block of U H U^dag."""
        H, _, gens, px, sector = h2_tapering_data
        Ht = tap.taper(H, gens, px, sector)
        u = tap.clifford(gens, px)
        U = qp.matrix(u, wire_order=H.wires)
        M = qp.matrix(H, wire_order=H.wires)
        Hp = U @ M @ U.conj().T

        def x_eig(s):
            return np.array([1.0, s]) / np.sqrt(2)

        sec_state = np.kron(np.kron(x_eig(sector[0]), x_eig(sector[1])), x_eig(sector[2]))
        basis = [np.kron(np.array([1.0, 0.0]), sec_state), np.kron(np.array([0.0, 1.0]), sec_state)]
        proj = np.array(
            [[b1.conj() @ Hp @ b2 for b2 in basis] for b1 in basis]
        )
        assert np.allclose(proj, qp.matrix(Ht, wire_order=Ht.wires), atol=1e-6)

    def test_taper_single_generator_constant_hamiltonian(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        H = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        Ht = tap.taper(H, gens, px, [1])
        assert Ht.wires.toset() == {0}
        assert np.allclose(qp.matrix(Ht, wire_order=[0]), np.eye(2))

    def test_taper_sector_sign_effect_on_identity(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        H = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        Ht_pos = tap.taper(H, gens, px, [1])
        Ht_neg = tap.taper(H, gens, px, [-1])
        assert np.allclose(qp.matrix(Ht_pos, wire_order=[0]), np.eye(2))
        assert np.allclose(qp.matrix(Ht_neg, wire_order=[0]), -np.eye(2))


# ---------------------------------------------------------------------------
# optimal_sector
# ---------------------------------------------------------------------------


class TestOptimalSector:
    def test_h2_optimal_sector(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        assert tap.optimal_sector(H, gens, 2) == [1, -1, -1]

    def test_sector_values_are_pm_one(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        sector = tap.optimal_sector(H, gens, 2)
        assert all(s in (-1, 1) for s in sector)

    def test_hf_state_is_eigenstate_of_generators(self, h2):
        H, n_qubits = h2
        gens = tap.symmetry_generators(H)
        sector = tap.optimal_sector(H, gens, 2)
        hf = np.zeros(2**n_qubits)
        hf[0b0011] = 1.0  # first two orbitals occupied
        for tau, eig in zip(gens, sector):
            mat = qp.matrix(tau, wire_order=H.wires)
            assert np.allclose(mat @ hf, eig * hf)

    @pytest.mark.parametrize("n_elec", [0, -1, -5])
    def test_zero_or_negative_electrons_raises(self, h2, n_elec):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        with pytest.raises(ValueError, match="must be greater than zero"):
            tap.optimal_sector(H, gens, n_elec)

    def test_too_many_electrons_raises(self, h2):
        H, _ = h2
        gens = tap.symmetry_generators(H)
        with pytest.raises(ValueError, match="Number of active orbitals cannot be smaller"):
            tap.optimal_sector(H, gens, 5)

    def test_no_generators_returns_empty(self, h2):
        H, _ = h2
        assert tap.optimal_sector(H, [], 2) == []

    def test_non_contiguous_wires(self):
        H = qp.Hamiltonian([1.0, 0.5], [qp.Z(2) @ qp.Z(3), qp.Z(2) @ qp.Z(4)])
        gens = tap.symmetry_generators(H)
        sector = tap.optimal_sector(H, gens, 2)
        assert len(sector) == len(gens)
        assert all(s in (-1, 1) for s in sector)

    def test_electrons_equal_orbitals_is_allowed(self, h2):
        H, n_qubits = h2
        gens = tap.symmetry_generators(H)
        sector = tap.optimal_sector(H, gens, n_qubits)
        assert len(sector) == len(gens)

    def test_accepts_pauli_sentence_generators(self):
        H = qp.Hamiltonian([1.0, 0.5], [qp.Z(0) @ qp.Z(1), qp.Z(0) @ qp.Z(2)])
        gens = [pauli_sentence(qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]))]
        assert tap.optimal_sector(H, gens, 1) == [-1]


# ---------------------------------------------------------------------------
# taper_hf
# ---------------------------------------------------------------------------


class TestTaperHF:
    def test_h2_tapered_hf(self, h2_tapering_data):
        _, n_qubits, gens, px, sector = h2_tapering_data
        hf = tap.taper_hf(gens, px, sector, 2, n_qubits)
        assert np.array_equal(hf, np.array([1]))

    def test_heh_plus_tapered_hf(self, heh_tapering_data):
        _, n_qubits, gens, px, sector = heh_tapering_data
        hf = tap.taper_hf(gens, px, sector, 2, n_qubits)
        assert np.array_equal(hf, np.array([1, 1]))

    def test_output_is_integer_array(self, h2_tapering_data):
        _, n_qubits, gens, px, sector = h2_tapering_data
        hf = tap.taper_hf(gens, px, sector, 2, n_qubits)
        assert isinstance(hf, np.ndarray)
        assert np.issubdtype(hf.dtype, np.integer)

    def test_tapered_hf_energy_matches_full_hf_energy(self, h2_tapering_data):
        H, n_qubits, gens, px, sector = h2_tapering_data
        Ht = tap.taper(H, gens, px, sector)
        hf = tap.taper_hf(gens, px, sector, 2, n_qubits)
        # full-space HF state: first two orbitals occupied (wire 0 is MSB)
        hf_full = np.zeros(2**n_qubits)
        hf_full[int("11" + "00", 2)] = 1.0
        full_energy = hf_full @ qp.matrix(H, wire_order=H.wires) @ hf_full
        # tapered HF bitstring interpreted with wire 0 as MSB
        vec = np.zeros(2 ** len(Ht.wires))
        vec[int("".join(str(b) for b in hf), 2)] = 1.0
        tapered_energy = vec @ qp.matrix(Ht, wire_order=Ht.wires) @ vec
        assert np.allclose(tapered_energy, full_energy, atol=1e-6)

    def test_zero_electrons(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        hf = tap.taper_hf(gens, px, [1], 0, 2)
        assert np.array_equal(hf, np.array([0]))

    def test_sector_sign_flips_bit(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = [qp.X(1)]
        assert np.array_equal(tap.taper_hf(gens, px, [1], 2, 2), np.array([1]))
        assert np.array_equal(tap.taper_hf(gens, px, [-1], 2, 2), np.array([0]))

    def test_h3_plus_tapered_hf(self):
        symbols = ["H", "H", "H"]
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
        H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
        gens = tap.symmetry_generators(H)
        px = tap.paulix_ops(gens, n_qubits)
        sector = tap.optimal_sector(H, gens, 2)
        hf = tap.taper_hf(gens, px, sector, 2, n_qubits)
        assert len(hf) == 3
        assert np.array_equal(hf, np.array([1, 1, 0]))

    def test_tapered_hf_energy_matches_full_hf_energy_heh_plus(self, heh_tapering_data):
        H, n_qubits, gens, px, sector = heh_tapering_data
        Ht = tap.taper(H, gens, px, sector)
        hf = tap.taper_hf(gens, px, sector, 2, n_qubits)
        hf_full = np.zeros(2**n_qubits)
        hf_full[int("1100", 2)] = 1.0
        full_energy = hf_full @ qp.matrix(H, wire_order=H.wires) @ hf_full
        vec = np.zeros(2 ** len(Ht.wires))
        vec[int("".join(str(b) for b in hf), 2)] = 1.0
        tapered_energy = vec @ qp.matrix(Ht, wire_order=Ht.wires) @ vec
        assert np.allclose(tapered_energy, full_energy, atol=1e-6)


# ---------------------------------------------------------------------------
# _build_callables
# ---------------------------------------------------------------------------


class TestBuildCallables:
    def test_callable_operation_requires_op_wires(self):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            tap._build_callables(qp.SingleExcitation)

    def test_callable_op_gen_requires_op_wires(self):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            tap._build_callables(qp.SingleExcitation(1.0, wires=[0, 2]), op_gen=lambda wires: None)

    def test_callable_operation_is_instantiated(self):
        op, gen = tap._build_callables(qp.SingleExcitation, op_wires=[0, 2])
        assert isinstance(op, qp.SingleExcitation)
        assert op.wires.toset() == {0, 2}
        assert gen is None
        assert np.allclose(op.parameters, [1.0])

    def test_non_callable_passthrough(self):
        op_in = qp.SingleExcitation(1.0, wires=[0, 2])
        op, gen = tap._build_callables(op_in)
        assert op is op_in
        assert gen is None

    def test_callable_op_gen_bad_signature_raises(self):
        with pytest.raises(TypeError, match="should have 'wires' as its only required keyword"):
            tap._build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=lambda x: None)

    def test_callable_op_gen_is_called(self):
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        op, gen = tap._build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
        assert isinstance(op, qp.SingleExcitation)
        assert isinstance(gen, qp.ops.LinearCombination)
        assert gen.wires.toset() == {0, 2}


# ---------------------------------------------------------------------------
# _build_generator
# ---------------------------------------------------------------------------


class TestBuildGenerator:
    WIRES = qp.wires.Wires([0, 1, 2, 3])

    def test_single_parameter_gate_generator(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        gen = tap._build_generator(op, self.WIRES)
        expected = PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )
        assert gen == expected

    def test_non_parametrized_gate_generator(self):
        op = qp.PauliX(0)
        gen = tap._build_generator(op, self.WIRES)
        expected = PauliSentence({PauliWord({0: "X"}): np.pi / 2})
        assert set(gen.keys()) == set(expected.keys())
        assert np.allclose(list(gen.values()), list(expected.values()))

    def test_hadamard_generator(self):
        op = qp.Hadamard(0)
        gen = tap._build_generator(op, self.WIRES)
        expected = PauliSentence(
            {PauliWord({0: "X"}): np.pi / (2 * np.sqrt(2)), PauliWord({0: "Z"}): np.pi / (2 * np.sqrt(2))}
        )
        assert set(gen.keys()) == set(expected.keys())
        assert np.allclose(list(gen.values()), list(expected.values()))

    def test_missing_generator_raises_not_implemented(self):
        op = qp.QubitUnitary(np.eye(2), wires=0)
        with pytest.raises(NotImplementedError, match="Generator for"):
            tap._build_generator(op, self.WIRES)

    def test_multi_param_gate_raises_not_implemented(self):
        op = qp.Rot(0.1, 0.2, 0.3, wires=0)
        with pytest.raises(NotImplementedError):
            tap._build_generator(op, self.WIRES)

    def test_invalid_op_gen_type_raises(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        with pytest.raises(ValueError, match="needs to be a valid operator"):
            tap._build_generator(op, self.WIRES, op_gen=0.5)

    def test_wrong_op_gen_raises(self):
        op = qp.SingleExcitation(1.0, wires=[0, 2])
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            tap._build_generator(op, self.WIRES, op_gen=qp.X(0))

    def test_op_gen_as_pauli_sentence(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen_ps = PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )
        out = tap._build_generator(op, self.WIRES, op_gen=gen_ps)
        assert out == gen_ps

    def test_op_gen_as_linear_combination(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        lc = qp.ops.LinearCombination(
            [0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)]
        )
        out = tap._build_generator(op, self.WIRES, op_gen=lc)
        assert out == PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )

    def test_op_gen_as_arithmetic_operator(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        arith = 0.25 * (qp.X(0) @ qp.Y(2)) - 0.25 * (qp.Y(0) @ qp.X(2))
        out = tap._build_generator(op, self.WIRES, op_gen=arith)
        assert out == PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )

    def test_op_gen_with_global_phase_is_accepted(self):
        op = qp.PauliX(0)
        gen = PauliSentence({PauliWord({0: "X"}): np.pi / 2, PauliWord({}): 0.3})
        out = tap._build_generator(op, self.WIRES, op_gen=gen)
        assert np.isclose(out[PauliWord({0: "X"})], np.pi / 2)
        assert np.isclose(out[PauliWord({})], 0.3)

    def test_op_gen_with_extra_term_raises(self):
        op = qp.PauliX(0)
        gen = PauliSentence({PauliWord({0: "X"}): np.pi / 2, PauliWord({1: "Z"}): 0.3})
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            tap._build_generator(op, self.WIRES, op_gen=gen)

    def test_op_gen_is_returned_as_pauli_sentence(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen_ps = PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )
        out = tap._build_generator(op, self.WIRES, op_gen=gen_ps)
        assert isinstance(out, PauliSentence)

    def test_ising_xx_generator(self):
        op = qp.IsingXX(0.5, wires=[0, 1])
        gen = tap._build_generator(op, self.WIRES)
        expected = PauliSentence({PauliWord({0: "X", 1: "X"}): -0.5})
        assert gen == expected

    def test_hadamard_with_explicit_op_gen(self):
        op = qp.Hadamard(0)
        c = np.pi / (2 * np.sqrt(2))
        gen = qp.Hamiltonian([c, c], [qp.X(0), qp.Z(0)])
        out = tap._build_generator(op, self.WIRES, op_gen=gen)
        assert np.allclose(out[PauliWord({0: "X"})], c)
        assert np.allclose(out[PauliWord({0: "Z"})], c)

    def test_non_numeric_parameter_skips_coeff_scaling(self):
        # parameters that are not plain float/complex are not folded into the
        # generator check (coeffs stays 1.0)
        op = qp.SingleExcitation(np.array(2.0), wires=[0, 2])
        gen_ps = PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            tap._build_generator(op, self.WIRES, op_gen=gen_ps)


# ---------------------------------------------------------------------------
# taper_operation
# ---------------------------------------------------------------------------


class TestTaperOperation:
    def test_callable_operation_returns_callable(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        tapered = tap.taper_operation(
            qp.SingleExcitation, gens, px, sector, wire_order=H.wires, op_wires=[0, 2]
        )
        assert callable(tapered)
        ops = tapered(3.14159)
        assert len(ops) == 1
        assert isinstance(ops[0], qp.ops.Exp)
        assert np.allclose(ops[0].data[0], 1j * 3.14159 * 0.5)

    def test_operation_instance_returns_ops(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(
            qp.SingleExcitation(3.14159, wires=[0, 2]), gens, px, sector, wire_order=H.wires
        )
        assert len(ops) == 1
        assert isinstance(ops[0], qp.ops.Exp)
        assert np.allclose(ops[0].data[0], 1j * 3.14159 * 0.5)

    def test_double_excitation(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(
            qp.DoubleExcitation(3.14159, wires=[0, 1, 2, 3]),
            gens,
            px,
            sector,
            wire_order=H.wires,
        )
        assert len(ops) == 2
        assert all(isinstance(o, qp.ops.Exp) for o in ops)
        assert all(np.allclose(o.data[0].imag, -0.7853975) for o in ops)

    def test_non_commuting_generator_is_discarded(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(qp.PauliX(0), gens, px, sector, wire_order=H.wires)
        assert ops == []

    def test_zero_generator_yields_empty_list(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        zero_ps = PauliSentence({PauliWord({0: "Z"}): 0.0})
        ops = tap.taper_operation(
            qp.Identity(wires=0), gens, px, sector, wire_order=H.wires, op_gen=zero_ps
        )
        assert ops == []

    def test_op_gen_as_callable(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        tapered = tap.taper_operation(
            qp.SingleExcitation,
            gens,
            px,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
            op_gen=gen_fn,
        )
        ops = tapered(3.14159)
        assert len(ops) == 1
        assert np.allclose(ops[0].data[0], 1j * 3.14159 * 0.5)

    def test_op_gen_as_hamiltonian(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        op_fun = qp.QubitUnitary(
            np.array(
                [
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 - 1.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 - 1.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 - 1.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 - 1.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                ]
            ),
            wires=[0, 2],
        )
        op_gen = qp.Hamiltonian([-0.5 * np.pi], [qp.X(0) @ qp.X(2)])
        ops = tap.taper_operation(
            op_fun, gens, px, sector, wire_order=H.wires, op_gen=op_gen
        )
        assert len(ops) == 1
        assert np.allclose(ops[0].data[0], 1j * 1.0 * 0.5 * np.pi)

    def test_callable_operation_requires_op_wires(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            tap.taper_operation(qp.SingleExcitation, gens, px, sector, wire_order=H.wires)

    def test_callable_op_gen_bad_signature_raises(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        with pytest.raises(TypeError, match="should have 'wires' as its only required keyword"):
            tap.taper_operation(
                qp.SingleExcitation,
                gens,
                px,
                sector,
                wire_order=H.wires,
                op_wires=[0, 2],
                op_gen=lambda x: None,
            )

    def test_missing_generator_raises(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        with pytest.raises(NotImplementedError):
            tap.taper_operation(
                qp.QubitUnitary(np.eye(2), wires=0), gens, px, sector, wire_order=H.wires
            )

    def test_queuing_context_applies_tapered_ops(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        dev = qp.device("default.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circuit():
            tap.taper_operation(
                qp.DoubleExcitation(3.14159, wires=[0, 1, 2, 3]),
                gens,
                px,
                sector,
                H.wires,
            )
            return qp.expval(qp.Z(0) @ qp.Z(1))

        assert np.isclose(circuit(), 1.0)

    def test_queuing_context_with_callable(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        dev = qp.device("default.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circuit(p):
            tap.taper_operation(
                qp.SingleExcitation,
                gens,
                px,
                sector,
                wire_order=H.wires,
                op_wires=[0, 2],
            )(p)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        assert np.isclose(circuit(3.14159), -1.0, atol=1e-6)

    def test_taper_operation_preserves_unitarity(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(
            qp.SingleExcitation(0.7, wires=[0, 2]), gens, px, sector, wire_order=H.wires
        )
        mat = qp.matrix(ops[0], wire_order=[0])
        assert np.allclose(mat.conj().T @ mat, np.eye(2))

    def test_tapered_generator_matches_expected_pauli(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(
            qp.SingleExcitation(3.14159, wires=[0, 2]), gens, px, sector, wire_order=H.wires
        )
        assert len(ops) == 1
        assert ops[0].base == qp.Y(0)
        assert np.allclose(ops[0].data[0], 1j * 3.14159 * 0.5)

    def test_callable_operation_non_parametrized_gate(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        tapered = tap.taper_operation(
            qp.PauliZ, gens, px, sector, wire_order=H.wires, op_wires=[0]
        )
        assert callable(tapered)
        ops = tapered(1.0)
        assert len(ops) == 1
        assert np.allclose(ops[0].data[0], 1j * np.pi / 2)

    def test_complex_parameter(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(
            qp.SingleExcitation(0.5 + 0.1j, wires=[0, 2]),
            gens,
            px,
            sector,
            wire_order=H.wires,
        )
        assert len(ops) == 1
        assert np.allclose(ops[0].data[0], 1j * (0.5 + 0.1j) * 0.5)

    def test_empty_pauli_sentence_op_gen_yields_no_ops(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        ops = tap.taper_operation(
            qp.Identity(0), gens, px, sector, wire_order=H.wires, op_gen=PauliSentence({})
        )
        assert ops == []

    def test_symmetry_generator_op_gen_tapers_to_identity(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        gen = qp.Hamiltonian([0.5], [qp.Z(0) @ qp.Z(2)])
        U = qp.matrix(qp.exp(gen, 1j * 1.0), wire_order=H.wires)
        op = qp.QubitUnitary(U, wires=H.wires)
        ops = tap.taper_operation(op, gens, px, sector, wire_order=H.wires, op_gen=gen)
        assert len(ops) == 1
        assert ops[0].base == qp.Identity(())
        assert np.allclose(ops[0].data[0], -0.5j)

    def test_invalid_op_gen_type_raises(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        with pytest.raises(ValueError, match="needs to be a valid operator"):
            tap.taper_operation(
                qp.SingleExcitation(1.0, wires=[0, 2]),
                gens,
                px,
                sector,
                wire_order=H.wires,
                op_gen=0.5,
            )

    def test_wrong_op_gen_raises(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            tap.taper_operation(
                qp.SingleExcitation(1.0, wires=[0, 2]),
                gens,
                px,
                sector,
                wire_order=H.wires,
                op_gen=qp.X(0),
            )

    def test_op_gen_as_pauli_sentence(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        op_fun = qp.QubitUnitary(
            np.array(
                [
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 - 1.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 - 1.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 - 1.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 - 1.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                ]
            ),
            wires=[0, 2],
        )
        op_gen = PauliSentence({PauliWord({0: "X", 2: "X"}): -0.5 * np.pi})
        ops = tap.taper_operation(
            op_fun, gens, px, sector, wire_order=H.wires, op_gen=op_gen
        )
        assert len(ops) == 1
        assert np.allclose(ops[0].data[0], 1j * 0.5 * np.pi)

    def test_op_gen_as_arithmetic_operator(self, heh_tapering_data):
        H, _, gens, px, sector = heh_tapering_data
        op_fun = qp.QubitUnitary(
            np.array(
                [
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 - 1.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 - 1.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 - 1.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 - 1.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                ]
            ),
            wires=[0, 2],
        )
        op_gen = -0.5 * np.pi * (qp.X(0) @ qp.X(2))
        ops = tap.taper_operation(
            op_fun, gens, px, sector, wire_order=H.wires, op_gen=op_gen
        )
        assert len(ops) == 1
        assert np.allclose(ops[0].data[0], 1j * 0.5 * np.pi)

    def test_tapered_operation_reproduces_unitary_in_sector(self, heh_tapering_data):
        """Check the tapered Exp operator matches the projected full unitary."""
        H, _, gens, px, sector = heh_tapering_data
        theta = 0.7
        ops = tap.taper_operation(
            qp.SingleExcitation(theta, wires=[0, 2]),
            gens,
            px,
            sector,
            wire_order=H.wires,
        )
        assert len(ops) == 1
        tapered_mat = qp.matrix(ops[0], wire_order=[0, 1])
        # full-space unitary
        u = tap.clifford(gens, px)
        U = qp.matrix(u, wire_order=H.wires)
        V = qp.matrix(qp.SingleExcitation(theta, wires=[0, 2]), wire_order=H.wires)
        Vp = U @ V @ U.conj().T

        def x_eig(s):
            return np.array([1.0, s]) / np.sqrt(2)

        sec_state = np.kron(x_eig(sector[0]), x_eig(sector[1]))
        basis = [
            np.kron(np.kron(np.array(a), np.array(b)), sec_state)
            for a in ([1.0, 0.0], [0.0, 1.0])
            for b in ([1.0, 0.0], [0.0, 1.0])
        ]
        proj = np.array([[b1.conj() @ Vp @ b2 for b2 in basis] for b1 in basis])
        assert np.allclose(proj, tapered_mat, atol=1e-6)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering as tap

def _pauli_matrix(pw, wire_order):
    """Explicit dense matrix of a PauliWord in the given wire order."""
    return qp.matrix(pw.operation(wire_order=wire_order), wire_order=wire_order)

def _sym_generators_3q():
    """A 3-qubit Hamiltonian with a single symmetry generator containing a Y.

    H = Z0 Z1 + Z1 Z2  ->  symmetry generator tau = Z0 Z2 (commutes with H).
    """
    h = qp.Hamiltonian([qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliZ(1) @ qp.PauliZ(2)], [1.0, 1.0], wires=[0, 1, 2])
    return h

def test_qsc_r1_build_callables_errors_s1_1():
    """Verify _build_callables raises for missing op_wires and bad op_gen."""

    def op_factory(theta, wires):
        return qp.RZ(theta, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        tap._build_callables(op_factory, op_wires=None)

    def bad_gen(wires, extra):
        return qp.PauliZ(wires[0])
    with pytest.raises(TypeError, match='wires'):
        tap._build_callables(qp.RZ(0.5, wires=0), op_wires=[0], op_gen=bad_gen)

def test_qsc_r1_build_generator_invalid_op_gen_s1_2():
    """Verify _build_generator raises for an invalid op_gen type."""
    op = qp.RZ(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        tap._build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_r1_build_generator_wrong_op_gen_s1_3():
    """Verify _build_generator raises when op_gen doesn't match the operation."""
    op = qp.RZ(0.5, wires=0)
    wrong_gen = qp.PauliX(0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tap._build_generator(op, wire_order=[0], op_gen=wrong_gen)

def test_qsc_r1_split_pauli_sentence_s1_4():
    """Verify _split_pauli_sentence splits correctly."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0})
    chunks = list(tap._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1
    combined = chunks[0] + chunks[1]
    assert combined == ps

# === Segment 2 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering as tap

def _pauli_matrix_s2(pw, wire_order):
    """Explicit dense matrix of a PauliWord in the given wire order."""
    return qp.matrix(pw.operation(wire_order=wire_order), wire_order=wire_order)

def _ps_matrix(ps, wire_order):
    """Explicit dense matrix of a PauliSentence in the given wire order."""
    dim = 2 ** len(wire_order)
    mat = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_matrix_s2(pw, wire_order)
    return mat

def _sym_generators_for_h(h):
    """Convenience: symmetry generators + paulix ops for a Hamiltonian."""
    gens = tap.symmetry_generators(h)
    px = tap.paulix_ops(gens, len(h.wires))
    return (gens, px)

def test_qsc_r2_build_generator_logm_phase_gate_quantitative_s2_1():
    """Use the S gate (diag(1, i)) whose logm has a nonzero imaginary part and
    verify the exact generator coefficients."""
    op = qp.S(0)
    gen = tap._build_generator(op, wire_order=[0])
    gen_mat = _ps_matrix(gen, [0])
    ref_full = 1j * scipy.linalg.logm(qp.matrix(op, wire_order=[0]))
    ref = ref_full - np.trace(ref_full) / 2 * np.eye(2)
    np.testing.assert_allclose(gen_mat, ref, rtol=1e-06, atol=1e-07)
    expected = np.pi / 4 * qp.matrix(qp.PauliZ(0), wire_order=[0])
    np.testing.assert_allclose(gen_mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_taper_preserves_spectrum_on_sector_s2_2():
    """Tapering a Hamiltonian and restricting to the symmetry sector should
    preserve the spectrum of the original Hamiltonian in that sector."""
    h = qp.PauliZ(0) + qp.PauliZ(1) + 0.5 * qp.PauliX(0) @ qp.PauliX(1)
    gens = tap.symmetry_generators(h)
    px = tap.paulix_ops(gens, 2)
    sector = [1]
    tapered = tap.taper(h, gens, px, sector)
    tapered_mat = qp.matrix(tapered, wire_order=tapered.wires)
    tapered_eigs = np.sort(np.linalg.eigvalsh(tapered_mat))
    gen_mat = qp.matrix(gens[0], wire_order=[0, 1])
    evals, evecs = np.linalg.eigh(gen_mat)
    plus_vecs = evecs[:, np.isclose(evals, 1.0)]
    h_mat = qp.matrix(h, wire_order=[0, 1])
    proj = plus_vecs.conj().T @ h_mat @ plus_vecs
    ref_eigs = np.sort(np.linalg.eigvalsh(proj))
    np.testing.assert_allclose(tapered_eigs, ref_eigs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_clifford_unitary_and_commutation_s2_3():
    """The Clifford operator built from generators and paulixops must be
    unitary and map the generators to the paulixops."""
    h = qp.PauliZ(0) + qp.PauliZ(1)
    gens = tap.symmetry_generators(h)
    px = tap.paulix_ops(gens, 2)
    u = tap.clifford(gens, px)
    u_mat = qp.matrix(u, wire_order=[0, 1])
    np.testing.assert_allclose(u_mat @ u_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    for g, x in zip(gens, px):
        g_mat = qp.matrix(g, wire_order=[0, 1])
        x_mat = qp.matrix(x, wire_order=[0, 1])
        conj = u_mat @ g_mat @ u_mat.conj().T
        assert np.allclose(conj, x_mat, rtol=1e-06, atol=1e-07) or np.allclose(conj, -x_mat, rtol=1e-06, atol=1e-07)

def test_qsc_r2_optimal_sector_errors_and_values_s2_4():
    """Verify optimal_sector error contracts and exact sector values."""
    h = qp.PauliZ(0) + qp.PauliZ(1)
    gens = tap.symmetry_generators(h)
    with pytest.raises(ValueError, match='greater than zero'):
        tap.optimal_sector(h, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        tap.optimal_sector(h, gens, active_electrons=3)
    sector = tap.optimal_sector(h, gens, active_electrons=1)
    assert len(sector) == len(gens)
    assert all((s in (-1, 1) for s in sector))

def test_qsc_r2_build_generator_invalid_op_gen_raises_s2_5():
    """Verify the ValueError contract when op_gen is not a valid operator."""
    op = qp.RX(0.5, wires=[0])
    with pytest.raises(ValueError, match='valid operator'):
        tap._build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_r2_build_callables_missing_wires_raises_s2_6():
    """Verify the ValueError contract when a callable is given without op_wires."""

    def op_factory(theta, wires):
        return qp.RX(theta, wires=wires)
    with pytest.raises(ValueError, match='op_wires'):
        tap._build_callables(op_factory)

def test_qsc_r2_split_pauli_sentence_chunking_s2_7():
    """Verify _split_pauli_sentence splits into chunks of the requested size."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(tap._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    combined = chunks[0] + chunks[1]
    assert combined == ps

def test_qsc_r2_kernel_binary_nullspace_s2_8():
    """Verify _kernel returns a valid nullspace over GF(2)."""
    bmat = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    null = tap._kernel(bmat)
    for v in null:
        assert np.all(bmat @ v % 2 == 0)
    assert null.shape[0] == 1

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering as tap

def _pauli_matrix_s3(pw, wire_order):
    """Explicit dense matrix of a PauliWord in the given wire order."""
    return qp.matrix(pw.operation(wire_order=wire_order), wire_order=wire_order)

def _ps_matrix_s3(ps, wire_order):
    """Explicit dense matrix of a PauliSentence in the given wire order."""
    dim = 2 ** len(wire_order)
    mat = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_matrix_s3(pw, wire_order)
    return mat

def test_qsc_r2_symmetry_generators_exercises_all_pauli_map_keys_s3_1():
    """Force the nullspace to contain the '11' (Y) bit pattern and verify the
    exact Pauli matrices of the returned generators."""
    h = qp.PauliX(0) @ qp.PauliZ(0) + qp.PauliX(1) @ qp.PauliZ(1) + qp.PauliX(2) @ qp.PauliZ(2)
    gens = tap.symmetry_generators(h)
    assert len(gens) == 3
    h_mat = qp.matrix(h, wire_order=[0, 1, 2])
    for g in gens:
        g_mat = qp.matrix(g, wire_order=[0, 1, 2])
        np.testing.assert_allclose(g_mat @ h_mat, h_mat @ g_mat, rtol=1e-08, atol=1e-09)
    has_y = False
    for g in gens:
        g_mat = qp.matrix(g, wire_order=[0, 1, 2])
        if np.max(np.abs(np.imag(g_mat))) > 1e-08:
            has_y = True
    assert has_y, "Expected a generator with a Y ('11') component"
    h1 = qp.PauliX(0) @ qp.PauliZ(0)
    gens1 = tap.symmetry_generators(h1)
    assert len(gens1) == 1
    np.testing.assert_allclose(qp.matrix(gens1[0], wire_order=[0]), qp.matrix(qp.PauliY(0), wire_order=[0]), rtol=1e-08, atol=1e-09)
