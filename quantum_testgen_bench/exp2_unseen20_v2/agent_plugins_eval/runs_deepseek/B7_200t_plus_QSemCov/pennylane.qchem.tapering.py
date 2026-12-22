# === Segment 0 ===
"""Deterministic unit tests for pennylane.qchem.tapering."""

import numpy as np
import pytest
import scipy.linalg

import pennylane as qp
from pennylane.qchem import tapering
from pennylane.math import binary_finite_reduced_row_echelon
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.pauli.utils import _binary_matrix_from_pws


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def h2():
    """Small H2 molecule at fixed geometry."""
    symbols = ["H", "H"]
    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, coordinates)
    return H, n_qubits


@pytest.fixture(scope="module")
def h2_pipeline(h2):
    """Symmetry generators, paulixops, and optimal sector for H2."""
    H, n_qubits = h2
    generators = tapering.symmetry_generators(H)
    paulixops = tapering.paulix_ops(generators, n_qubits)
    sector = tapering.optimal_sector(H, generators, 2)
    return H, n_qubits, generators, paulixops, sector


@pytest.fixture(scope="module")
def heh():
    """HeH+ ion with 2 generators and 4 qubits (used for taper_operation tests)."""
    symbols = ["He", "H"]
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4589]])
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    n_elec = mol.n_electrons
    generators = tapering.symmetry_generators(H)
    paulixops = tapering.paulix_ops(generators, n_qubits)
    sector = tapering.optimal_sector(H, generators, n_elec)
    return H, n_qubits, generators, paulixops, sector, n_elec


def _pauli_commutes_with_ps(pword, ps):
    """Check whether a PauliWord commutes with every term of a PauliSentence."""
    for other in ps:
        if not pword.commutes_with(other):
            return False
    return True


def _project_sector(H, generators, sector):
    """Project full Hamiltonian onto the symmetry sector and return its restricted spectrum."""
    n = len(H.wires)
    mats = [qp.matrix(g, wire_order=list(range(n))) for g in generators]
    P = np.eye(2**n, dtype=complex)
    for M, s in zip(mats, sector):
        P = P @ (np.eye(2**n) + s * M) / 2
    Hmat = qp.matrix(H, wire_order=list(range(n)))
    projected = P @ Hmat @ P
    # Eigenvalues on range(P): use decomposition via P
    # Since P is an orthogonal projector, restrict Hmat to range using eig of P
    w, v = np.linalg.eigh(P)
    basis = v[:, w > 0.5]
    restricted = basis.conj().T @ Hmat @ basis
    return np.linalg.eigvalsh(restricted)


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
        assert np.array_equal(tapering._kernel(binary_matrix), expected)

    def test_kernel_vectors_in_nullspace_of_rref(self):
        rng = np.random.default_rng(123)
        raw = rng.integers(0, 2, size=(4, 10))
        rref = binary_finite_reduced_row_echelon(raw)
        rref = rref[~np.all(rref == 0, axis=1)]
        nullspace = tapering._kernel(rref)
        assert nullspace.shape[1] == raw.shape[1]
        for vec in nullspace:
            assert np.all((rref @ vec) % 2 == 0)

    def test_kernel_orthogonality_dimension(self):
        rng = np.random.default_rng(7)
        raw = rng.integers(0, 2, size=(3, 8))
        rref = binary_finite_reduced_row_echelon(raw)
        rref = rref[~np.all(rref == 0, axis=1)]
        nullspace = tapering._kernel(rref)
        rank = np.linalg.matrix_rank(rref % 2) if len(rref) else 0
        # nullity = #cols - rank
        assert nullspace.shape[0] == raw.shape[1] - len(rref)
        # binary matrix applied to kernel yields zero mod 2
        for vec in nullspace:
            assert np.all((rref @ vec) % 2 == 0)

    def test_kernel_empty_for_full_rank(self):
        result = tapering._kernel(np.eye(4, dtype=int))
        assert result.shape == (0, 4)

    def test_kernel_returns_int_array(self):
        bm = np.array([[1, 1, 0], [0, 1, 1]])
        result = tapering._kernel(bm)
        assert result.ndim == 2
        assert result.dtype.kind == "i"


# ---------------------------------------------------------------------------
# symmetry_generators
# ---------------------------------------------------------------------------

class TestSymmetryGenerators:
    def test_h2_generators(self, h2_pipeline):
        _, n_qubits, generators, _, _ = h2_pipeline
        assert len(generators) == 3
        for g in generators:
            ps = pauli_sentence(g)
            assert len(ps) == 1
            pw = next(iter(ps))
            assert set(pw.keys()) <= set(range(n_qubits))
            assert all(op == "Z" for op in pw.values())

    def test_generators_commute_with_hamiltonian(self, h2_pipeline):
        H, _, generators, _, _ = h2_pipeline
        h_ps = pauli_sentence(H)
        for g in generators:
            comm = h_ps.commutator(pauli_sentence(g))
            comm.simplify()
            assert comm == PauliSentence({})

    def test_generators_commute_with_each_other(self, h2_pipeline):
        _, _, generators, _, _ = h2_pipeline
        for i, g1 in enumerate(generators):
            for j, g2 in enumerate(generators):
                if i < j:
                    comm = pauli_sentence(g1).commutator(pauli_sentence(g2))
                    comm.simplify()
                    assert comm == PauliSentence({})

    def test_generators_are_operators(self, h2_pipeline):
        _, n_qubits, generators, _, _ = h2_pipeline
        for g in generators:
            assert isinstance(g, qp.operation.Operator)
            assert set(g.wires.toset()) <= set(range(n_qubits))

    def test_no_symmetries_returns_empty_list(self):
        H = PauliSentence(
            {PauliWord({0: "X"}): 1.0, PauliWord({0: "Z"}): 1.0}
        ).operation()
        assert tapering.symmetry_generators(H) == []

    def test_generator_count_matches_kernel_dimension(self, h2_pipeline):
        H, _, generators, _, _ = h2_pipeline
        num_qubits = len(H.wires)
        ps = pauli_sentence(H)
        bmat = _binary_matrix_from_pws(list(ps), num_qubits)
        rref = binary_finite_reduced_row_echelon(bmat)
        rref = rref[~np.all(rref == 0, axis=1)]
        nullspace = tapering._kernel(rref)
        assert len(generators) == nullspace.shape[0]

    def test_noncontiguous_wires(self):
        H = PauliSentence(
            {
                PauliWord({5: "Z", 7: "Z"}): 1.0,
                PauliWord({5: "Z", 9: "Z"}): 1.0,
            }
        ).operation()
        gens = tapering.symmetry_generators(H)
        # 3 qubits -> 6 binary columns; the two Pauli words are linearly independent,
        # so the kernel (nullspace) has dimension 4.
        assert len(gens) == 4
        for g in gens:
            comm = pauli_sentence(g).commutator(pauli_sentence(H))
            comm.simplify()
            assert comm == PauliSentence({})

    def test_handcrafted_z_symmetry(self):
        ps = PauliSentence(
            {PauliWord({0: "Z", 1: "Z", 2: "Z"}): 1.0, PauliWord({0: "X"}): 1.0}
        )
        H = ps.operation()
        gens = tapering.symmetry_generators(H)
        assert len(gens) >= 1
        for g in gens:
            comm = pauli_sentence(g).commutator(ps)
            comm.simplify()
            assert comm == PauliSentence({})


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
        ops = tapering.paulix_ops(generators, 4)
        assert [op.name for op in ops] == ["PauliX"] * 3
        assert [op.wires.tolist() for op in ops] == [[1], [2], [3]]

    def test_h2_paulixops(self, h2_pipeline):
        _, n_qubits, generators, paulixops, _ = h2_pipeline
        assert len(paulixops) == 3
        for op in paulixops:
            assert isinstance(op, qp.X)
            assert len(op.wires) == 1

    def test_anticommutation_and_commutation_properties(self, h2_pipeline):
        _, _, generators, paulixops, _ = h2_pipeline
        gen_words = [next(iter(pauli_sentence(g))) for g in generators]
        for i, x in enumerate(paulixops):
            x_word = PauliWord({int(x.wires[0]): "X"})
            for j, gw in enumerate(gen_words):
                commutes = x_word.commutes_with(gw)
                if i == j:
                    assert not commutes, f"X op {i} should anticommute with generator {j}"
                else:
                    assert commutes, f"X op {i} should commute with generator {j}"

    def test_generator_with_x_terms_returns_empty(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("XXII")])
        assert tapering.paulix_ops([t1], 4) == []

    def test_empty_generators_raises_type_error(self):
        with pytest.raises(TypeError):
            tapering.paulix_ops([], 4)

    def test_generator_with_y_term(self):
        gY = qp.Hamiltonian([1.0], [qp.Y(0) @ qp.Z(1)])
        ops = tapering.paulix_ops([gY], 2)
        assert len(ops) == 1
        assert ops[0].wires.tolist() == [1]

    def test_prefers_higher_index_wires(self):
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        ops = tapering.paulix_ops(gens, 2)
        assert len(ops) == 1
        assert ops[0].wires.tolist() == [1]


# ---------------------------------------------------------------------------
# clifford
# ---------------------------------------------------------------------------

class TestClifford:
    def test_returns_unitary_operator(self, h2_pipeline):
        _, n_qubits, generators, paulixops, _ = h2_pipeline
        u = tapering.clifford(generators, paulixops)
        assert isinstance(u, qp.operation.Operator)
        mat = qp.matrix(u, wire_order=list(range(n_qubits)))
        assert np.allclose(mat @ mat.conj().T, np.eye(2**n_qubits), atol=1e-8)

    def test_single_generator(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        u = tapering.clifford([t1], [qp.X(1)])
        ps = pauli_sentence(u)
        assert len(ps) == 2
        assert ps[PauliWord({0: "Z", 1: "Z"})] == pytest.approx(1 / 2**0.5)
        assert ps[PauliWord({1: "X"})] == pytest.approx(1 / 2**0.5)

    def test_three_generators_docstring_structure(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIZI")])
        t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIIZ")])
        u = tapering.clifford([t1, t2, t3], [qp.X(1), qp.X(2), qp.X(3)])
        ps = pauli_sentence(u)
        assert len(ps) == 8
        expected = 1 / 2**1.5
        for coeff in ps.values():
            assert np.isclose(coeff, expected, atol=1e-8)

    def test_clifford_from_h2_generators_has_expected_terms(self, h2_pipeline):
        _, _, generators, paulixops, _ = h2_pipeline
        u = tapering.clifford(generators, paulixops)
        # 3 generators -> 2^3 = 8 Pauli terms
        assert len(pauli_sentence(u)) == 8


# ---------------------------------------------------------------------------
# _split_pauli_sentence
# ---------------------------------------------------------------------------

class TestSplitPauliSentence:
    def test_splits_into_chunks(self):
        ps = PauliSentence(
            {
                PauliWord({0: "X", 1: "Y"}): 1.0,
                PauliWord({0: "Z"}): 2.0,
                PauliWord({1: "X"}): 3.0,
            }
        )
        chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
        assert [len(c) for c in chunks] == [2, 1]
        merged = PauliSentence()
        for c in chunks:
            merged += c
        assert merged == ps

    def test_empty_sentence(self):
        assert list(tapering._split_pauli_sentence(PauliSentence(), max_size=2)) == []

    def test_max_size_larger_than_total(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({0: "Z"}): 1.0})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=10))
        assert len(chunks) == 1
        assert chunks[0] == ps

    def test_default_max_size(self):
        ps = PauliSentence({PauliWord({i: "X"}): 1.0 for i in range(5)})
        chunks = list(tapering._split_pauli_sentence(ps))
        assert len(chunks) == 1
        assert chunks[0] == ps


# ---------------------------------------------------------------------------
# taper / _taper_pauli_sentence
# ---------------------------------------------------------------------------

class TestTaper:
    def test_tapered_wire_count(self, h2_pipeline):
        H, n_qubits, generators, paulixops, sector = h2_pipeline
        tapered = tapering.taper(H, generators, paulixops, sector)
        assert len(tapered.wires) == n_qubits - len(paulixops)
        assert set(tapered.wires.toset()) == set(range(n_qubits - len(paulixops)))

    def test_restricted_spectrum_preserved(self, h2_pipeline):
        H, n_qubits, generators, paulixops, sector = h2_pipeline
        tapered = tapering.taper(H, generators, paulixops, sector)
        e_tapered = np.linalg.eigvalsh(
            qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))
        )
        e_restricted = _project_sector(H, generators, sector)
        assert len(e_tapered) == len(e_restricted)
        assert np.allclose(e_tapered, e_restricted, atol=1e-6)

    def test_ground_state_energy_matches_full(self, h2_pipeline):
        H, n_qubits, generators, paulixops, sector = h2_pipeline
        tapered = tapering.taper(H, generators, paulixops, sector)
        e_full = np.linalg.eigvalsh(qp.matrix(H, wire_order=list(range(n_qubits))))
        e_tap = np.linalg.eigvalsh(
            qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))
        )
        assert np.isclose(e_tap.min(), e_full.min(), atol=1e-6)

    def test_taper_noncontiguous_wires(self):
        h = PauliSentence(
            {PauliWord({5: "Z", 7: "Z"}): 1.0, PauliWord({5: "X", 7: "X"}): 0.5}
        ).operation()
        gen = PauliSentence({PauliWord({5: "Z", 7: "Z"}): 1.0}).operation()
        out = tapering.taper(h, [gen], [qp.X(7)], [1])
        assert set(out.wires.toset()) == {0}
        ps = pauli_sentence(out)
        assert np.isclose(ps[PauliWord({0: "I"})], 1.0, atol=1e-8)
        assert np.isclose(ps[PauliWord({0: "X"})], 0.5, atol=1e-8)

    def test_taper_pauli_sentence_matches_taper(self, h2_pipeline):
        H, _, generators, paulixops, sector = h2_pipeline
        tapered_op = tapering.taper(H, generators, paulixops, sector)
        tapered_ps = tapering._taper_pauli_sentence(
            pauli_sentence(H), generators, paulixops, sector
        )
        assert pauli_sentence(tapered_op) == pauli_sentence(tapered_ps)

    def test_sector_changes_result(self, h2_pipeline):
        H, _, generators, paulixops, sector = h2_pipeline
        t1 = tapering.taper(H, generators, paulixops, sector)
        t2 = tapering.taper(H, generators, paulixops, [-s for s in sector])
        assert pauli_sentence(t1) != pauli_sentence(t2)

    def test_splitting_size_does_not_change_result(self, h2_pipeline, monkeypatch):
        H, _, generators, paulixops, sector = h2_pipeline
        orig = tapering.taper(H, generators, paulixops, sector)
        monkeypatch.setattr(tapering, "PAULI_SENTENCE_MEMORY_SPLITTING_SIZE", 1)
        split = tapering.taper(H, generators, paulixops, sector)
        assert pauli_sentence(split) == pauli_sentence(orig)

    def test_taper_identity_term(self):
        h = PauliSentence({PauliWord({0: "I", 1: "I"}): 2.0}).operation()
        gens = [PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0}).operation()]
        out = tapering.taper(h, gens, [qp.X(1)], [1])
        ps = pauli_sentence(out)
        assert list(ps.keys()) == [PauliWord({0: "I"})]
        assert np.isclose(ps[PauliWord({0: "I"})], 2.0, atol=1e-8)

    @pytest.mark.parametrize("sector_val", [1, -1])
    def test_taper_simple_analytic_example(self, sector_val):
        """H = Z0Z1 + 0.5 X0X1, tau = Z0Z1, paulix = X1.

        Since U = (X1 + Z0Z1)/sqrt(2), U H U = 0.5*(Z0Z1 + X1) + 0.5*(X0X1)*(...)
        and after replacing X1 by sector_val the tapered H is
        sector_val * I(0) + 0.5 * sector_val * X(0).
        """
        h = PauliSentence(
            {PauliWord({0: "Z", 1: "Z"}): 1.0, PauliWord({0: "X", 1: "X"}): 0.5}
        ).operation()
        gen = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0}).operation()
        out = tapering.taper(h, [gen], [qp.X(1)], [sector_val])
        ps = pauli_sentence(out)
        assert np.isclose(ps[PauliWord({0: "I"})], sector_val, atol=1e-8)
        assert np.isclose(ps[PauliWord({0: "X"})], 0.5 * sector_val, atol=1e-8)
        assert len(ps) == 2

    def test_taper_missing_wire_branch_adds_identity(self):
        # h only touches wire 0; generator/paulix touch wire 1,2 -> wire set [0,1]
        h = PauliSentence({PauliWord({0: "Z"}): 1.0}).operation()
        gen = PauliSentence({PauliWord({1: "Z", 2: "Z"}): 1.0}).operation()
        out = tapering.taper(h, [gen], [qp.X(2)], [1])
        assert set(out.wires.toset()) == {0, 1}
        ps = pauli_sentence(out)
        assert np.isclose(ps[PauliWord({0: "Z"})], 1.0, atol=1e-8)

    def test_taper_complex_coeffs_preserved(self):
        h = PauliSentence(
            {PauliWord({0: "Z", 1: "Z"}): 1.0, PauliWord({0: "X", 1: "X"}): 0.5j}
        ).operation()
        gen = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0}).operation()
        out = tapering.taper(h, [gen], [qp.X(1)], [1])
        ps = pauli_sentence(out)
        vals = list(ps.values())
        assert any(abs(np.imag(v) - 0.5) < 1e-8 for v in vals)

    def test_taper_tiny_imaginary_part_removed(self):
        h = PauliSentence(
            {PauliWord({0: "Z", 1: "Z"}): 1.0, PauliWord({0: "X", 1: "X"}): 0.5 + 1e-12j}
        ).operation()
        gen = PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0}).operation()
        out = tapering.taper(h, [gen], [qp.X(1)], [1])
        for v in pauli_sentence(out).values():
            assert np.isclose(np.imag(v), 0.0, atol=1e-8)

    @pytest.mark.parametrize(
        "sector", [[1, 1, 1], [1, -1, 1], [-1, 1, -1], [-1, -1, -1]]
    )
    def test_all_sectors_same_wire_count(self, h2_pipeline, sector):
        H, n_qubits, generators, paulixops, _ = h2_pipeline
        tapered = tapering.taper(H, generators, paulixops, sector)
        assert len(tapered.wires) == n_qubits - len(paulixops)
        assert np.allclose(
            np.linalg.eigvalsh(qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))),
            _project_sector(H, generators, sector),
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# optimal_sector
# ---------------------------------------------------------------------------

class TestOptimalSector:
    def test_h2_optimal_sector(self, h2_pipeline):
        _, _, generators, _, sector = h2_pipeline
        assert sector == [1, -1, -1]

    def test_docstring_example_h2(self):
        symbols = ["H", "H"]
        geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
        H, _ = qp.qchem.molecular_hamiltonian(symbols, geometry)
        generators = tapering.symmetry_generators(H)
        assert tapering.optimal_sector(H, generators, 2) == [1, -1, -1]

    @pytest.mark.parametrize("electrons", [0, -1, -5])
    def test_nonpositive_electrons_raises(self, h2_pipeline, electrons):
        H, _, _, _, _ = h2_pipeline
        with pytest.raises(ValueError, match="greater than zero"):
            tapering.optimal_sector(H, [], electrons)

    def test_too_many_electrons_raises(self, h2_pipeline):
        H, n_qubits, generators, _, _ = h2_pipeline
        with pytest.raises(ValueError, match="smaller than number of active electrons"):
            tapering.optimal_sector(H, generators, n_qubits + 1)

    def test_values_are_pm_one(self, h2_pipeline):
        H, _, generators, _, _ = h2_pipeline
        for ne in range(1, len(H.wires) + 1):
            sec = tapering.optimal_sector(H, generators, ne)
            assert len(sec) == len(generators)
            assert all(s in (-1, 1) for s in sec)

    def test_electrons_equal_orbitals_allowed(self, h2_pipeline):
        H, n_qubits, generators, _, _ = h2_pipeline
        sec = tapering.optimal_sector(H, generators, n_qubits)
        assert len(sec) == len(generators)
        assert all(s in (-1, 1) for s in sec)

    def test_no_generators_gives_empty_sector(self, h2_pipeline):
        H, _, _, _, _ = h2_pipeline
        assert tapering.optimal_sector(H, [], 2) == []

    def test_sector_depends_on_electron_count(self, h2_pipeline):
        H, _, generators, _, _ = h2_pipeline
        assert tapering.optimal_sector(H, generators, 2) != tapering.optimal_sector(
            H, generators, 1
        )

    def test_sector_eigenvalue_matches_tau_on_hf_state(self, h2_pipeline):
        """Each returned sector eigenvalue should equal tau applied to the HF state."""
        H, n_qubits, generators, _, _ = h2_pipeline
        ne = 2
        hf = np.where(np.arange(n_qubits) < ne, 1, 0)
        sec = tapering.optimal_sector(H, generators, ne)
        for tau, s in zip(generators, sec):
            # Z eigenvalue on computational basis state: (-1)^(# of 1s on Z support)
            parity = 0
            for w in tau.wires.toset():
                parity ^= int(hf[w])
            expected = -1 if parity else 1
            assert s == expected


# ---------------------------------------------------------------------------
# taper_hf
# ---------------------------------------------------------------------------

class TestTaperHF:
    def test_h2_hf(self, h2_pipeline):
        _, n_qubits, generators, paulixops, sector = h2_pipeline
        hf = tapering.taper_hf(generators, paulixops, sector, 2, n_qubits)
        assert isinstance(hf, np.ndarray)
        assert hf.dtype.kind == "i"
        assert hf.tolist() == [1]

    def test_hf_length_matches_tapered_wires(self, h2_pipeline):
        _, n_qubits, generators, paulixops, sector = h2_pipeline
        for ne in range(0, n_qubits + 1):
            hf = tapering.taper_hf(generators, paulixops, sector, ne, n_qubits)
            assert len(hf) == n_qubits - len(paulixops)
            assert all(v in (0, 1) for v in hf)

    def test_docstring_example_heh(self, heh):
        H, n_qubits, generators, paulixops, sector, n_elec = heh
        hf = tapering.taper_hf(generators, paulixops, sector, n_elec, n_qubits)
        assert np.array_equal(hf, np.array([1, 1]))

    def test_hf_occupation_zero(self, h2_pipeline):
        _, n_qubits, generators, paulixops, sector = h2_pipeline
        hf = tapering.taper_hf(generators, paulixops, sector, 0, n_qubits)
        assert hf.tolist() == [0]

    def test_taper_hf_gives_energy_of_hf_state(self, h2_pipeline):
        H, n_qubits, generators, paulixops, sector = h2_pipeline
        tapered = tapering.taper(H, generators, paulixops, sector)
        hf = tapering.taper_hf(generators, paulixops, sector, 2, n_qubits)

        dev = qp.device("default.qubit", wires=list(range(len(hf))))

        @qp.qnode(dev)
        def circuit():
            qp.BasisState(hf, wires=list(range(len(hf))))
            return qp.expval(tapered)

        dev_full = qp.device("default.qubit", wires=list(range(n_qubits)))

        @qp.qnode(dev_full)
        def circuit_full():
            qp.BasisState(np.array([1, 1, 0, 0]), wires=list(range(n_qubits)))
            return qp.expval(H)

        assert np.isclose(circuit(), circuit_full(), atol=1e-6)

    def test_taper_hf_padding_branch(self):
        """When the tapered HF observable has fewer columns than the wireset, pad with zeros."""
        gens = [PauliSentence({PauliWord({0: "Z", 1: "Z"}): 1.0}).operation()]
        px = [qp.X(2)]
        res = tapering.taper_hf(gens, px, [1], 2, 4)
        # wireset = unique_wires([{0,1}, {2}]) = {0,1,2} -> length 3
        assert len(res) == 3
        assert res.tolist() == [1, 1, 0]

    def test_taper_hf_empty_generators_raises(self):
        with pytest.raises(TypeError):
            tapering.taper_hf([], [], [], 2, 4)


# ---------------------------------------------------------------------------
# _build_callables
# ---------------------------------------------------------------------------

class TestBuildCallables:
    def test_callable_operation_and_gen(self):
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        op, gen = tapering._build_callables(
            qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn
        )
        assert isinstance(op, qp.SingleExcitation)
        assert op.wires.tolist() == [0, 2]
        assert op.data[0] == 1.0
        assert isinstance(gen, qp.operation.Operator)

    def test_non_callable_passthrough(self):
        op_in = qp.SingleExcitation(1.0, wires=[0, 2])
        op, gen = tapering._build_callables(op_in, op_wires=None, op_gen=None)
        assert op is op_in
        assert gen is None

    def test_missing_op_wires_raises(self):
        gen_fn = lambda wires: qp.X(wires[0])
        with pytest.raises(ValueError, match="op_wires"):
            tapering._build_callables(qp.SingleExcitation, op_wires=None, op_gen=gen_fn)

    def test_bad_gen_signature_raises_type_error(self):
        with pytest.raises(TypeError, match="wires"):
            tapering._build_callables(
                qp.SingleExcitation(1.0, wires=[0, 2]),
                op_wires=[0, 2],
                op_gen=lambda foo: qp.X(foo),
            )

    def test_operation_callable_only_without_gen(self):
        op, gen = tapering._build_callables(
            qp.SingleExcitation, op_wires=[0, 2], op_gen=None
        )
        assert isinstance(op, qp.SingleExcitation)
        assert gen is None


# ---------------------------------------------------------------------------
# _build_generator
# ---------------------------------------------------------------------------

class TestBuildGenerator:
    def test_rx_generator(self):
        gen = tapering._build_generator(qp.RX(0.5, wires=0), wire_order=[0])
        assert isinstance(gen, PauliSentence)
        assert gen == PauliSentence({PauliWord({0: "X"}): -0.5})

    def test_isingxx_generator(self):
        gen = tapering._build_generator(qp.IsingXX(0.5, wires=[0, 1]), wire_order=[0, 1])
        assert gen == PauliSentence({PauliWord({0: "X", 1: "X"}): -0.5})

    def test_non_parametrized_gate_generator(self):
        op = qp.Hadamard(wires=0)
        gen = tapering._build_generator(op, wire_order=[0])
        assert isinstance(gen, PauliSentence)
        # exp(-i G) should equal the gate up to a global phase
        G = qp.matrix(gen.operation(), wire_order=[0])
        M = qp.matrix(op, wire_order=[0])
        E = scipy.linalg.expm(-1j * G)
        phase = np.vdot(M.flatten(), E.flatten()) / 2
        assert np.allclose(E, phase * M, atol=1e-8)

    def test_missing_generator_raises_not_implemented(self):
        op = qp.QubitUnitary(np.eye(2), wires=0)
        with pytest.raises(NotImplementedError, match="Generator for"):
            tapering._build_generator(op, wire_order=[0])

    def test_multi_param_gate_without_generator_raises(self):
        with pytest.raises(NotImplementedError, match="Generator for"):
            tapering._build_generator(qp.Rot(0.1, 0.2, 0.3, wires=0), wire_order=[0])

    def test_invalid_op_gen_type_raises(self):
        with pytest.raises(ValueError, match="valid operator"):
            tapering._build_generator(qp.RX(0.5, wires=0), wire_order=[0], op_gen=5)

    def test_wrong_generator_raises(self):
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            tapering._build_generator(qp.RX(0.5, wires=0), wire_order=[0], op_gen=qp.X(0))

    def test_valid_pauli_sentence_op_gen(self):
        op = qp.RX(1.0, wires=0)
        gen = tapering._build_generator(
            op, wire_order=[0], op_gen=PauliSentence({PauliWord({0: "X"}): -0.5})
        )
        assert isinstance(gen, PauliSentence)
        assert np.isclose(gen[PauliWord({0: "X"})], -0.5)

    def test_pauli_rot_generator(self):
        op = qp.PauliRot(0.5, "XY", wires=[0, 1])
        gen = tapering._build_generator(op, wire_order=[0, 1])
        assert gen == PauliSentence({PauliWord({0: "X", 1: "Y"}): -0.5})

    def test_complex_param_with_valid_op_gen(self):
        se = qp.SingleExcitation(1.0 + 0.5j, wires=[0, 2])
        gs = PauliSentence(
            {
                PauliWord({0: "X", 2: "Y"}): 0.25,
                PauliWord({0: "Y", 2: "X"}): -0.25,
            }
        )
        gen = tapering._build_generator(se, wire_order=[0, 1, 2, 3], op_gen=gs)
        assert isinstance(gen, PauliSentence)
        assert gen == gs

    def test_valid_hamiltonian_op_gen(self):
        op = qp.RX(1.0, wires=0)
        op_gen = qp.Hamiltonian([-0.5], [qp.X(0)])
        gen = tapering._build_generator(op, wire_order=[0], op_gen=op_gen)
        assert isinstance(gen, PauliSentence)
        assert np.isclose(gen[PauliWord({0: "X"})], -0.5)


# ---------------------------------------------------------------------------
# taper_operation
# ---------------------------------------------------------------------------

class TestTaperOperation:
    def test_callable_returns_function(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.SingleExcitation, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2],
        )
        assert callable(res)

    def test_callable_evaluates_to_list_of_exp(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        fn = tapering.taper_operation(
            qp.SingleExcitation, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2],
        )
        ops = fn(3.14159)
        assert isinstance(ops, list)
        assert len(ops) == 1
        assert ops[0].name == "Exp"
        assert np.isclose(ops[0].data[0], 1.570795j, atol=1e-5)

    def test_operation_instance_returns_list(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.SingleExcitation(3.14159, wires=[0, 2]),
            generators, paulixops, sector, wire_order=H.wires,
        )
        assert isinstance(res, list)
        assert len(res) == 1
        assert res[0].name == "Exp"
        assert np.isclose(abs(res[0].data[0]), 3.14159 / 2, atol=1e-6)

    def test_double_excitation(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.DoubleExcitation(3.14159, wires=[0, 1, 2, 3]),
            generators, paulixops, sector, wire_order=H.wires,
        )
        assert isinstance(res, list)
        assert len(res) == 2
        assert all(r.name == "Exp" for r in res)

    def test_non_commuting_operation_tapered_to_empty(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.X(0), generators, paulixops, sector, wire_order=H.wires
        )
        assert res == []

    def test_zero_parameter_operation_returns_zero_exp(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.SingleExcitation(0.0, wires=[0, 2]),
            generators, paulixops, sector, wire_order=H.wires,
        )
        assert len(res) == 1
        assert np.isclose(res[0].data[0], 0.0, atol=1e-12)

    def test_custom_op_gen_callable(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        fn = tapering.taper_operation(
            qp.SingleExcitation, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2], op_gen=gen_fn,
        )
        ops = fn(3.14159)
        assert len(ops) == 1
        assert np.isclose(ops[0].data[0], 1.570795j, atol=1e-5)

    def test_op_gen_as_pauli_sentence(self, heh):
        H, _, generators, paulixops, sector, _ = heh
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
        res = tapering.taper_operation(
            op_fun, generators, paulixops, sector,
            wire_order=H.wires, op_gen=op_gen,
        )
        assert len(res) == 1
        assert np.isclose(abs(res[0].data[0]), np.pi / 2, atol=1e-5)

    def test_op_gen_as_hamiltonian(self, heh):
        H, _, generators, paulixops, sector, _ = heh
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
        res = tapering.taper_operation(
            op_fun, generators, paulixops, sector,
            wire_order=H.wires, op_gen=op_gen,
        )
        assert len(res) == 1
        assert np.isclose(abs(res[0].data[0]), np.pi / 2, atol=1e-5)

    def test_missing_op_wires_with_callable_raises(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        with pytest.raises(ValueError, match="op_wires"):
            tapering.taper_operation(
                qp.SingleExcitation, generators, paulixops, sector, wire_order=H.wires
            )

    def test_bad_op_gen_signature_raises(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        with pytest.raises(TypeError, match="wires"):
            tapering.taper_operation(
                qp.SingleExcitation, generators, paulixops, sector,
                wire_order=H.wires, op_wires=[0, 2],
                op_gen=lambda foo: qp.X(foo),
            )

    def test_invalid_op_gen_type_raises(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        with pytest.raises(ValueError, match="valid operator"):
            tapering.taper_operation(
                qp.SingleExcitation(1.0, wires=[0, 2]),
                generators, paulixops, sector,
                wire_order=H.wires, op_gen=5,
            )

    def test_unimplemented_generator_raises(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        with pytest.raises(NotImplementedError, match="Generator for"):
            tapering.taper_operation(
                qp.QubitUnitary(np.eye(4), wires=[0, 1]),
                generators, paulixops, sector, wire_order=H.wires,
            )

    def test_zero_valued_op_gen_returns_empty(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        zero_ham = qp.Hamiltonian([0.0], [qp.X(0)])
        res = tapering.taper_operation(
            qp.RX(0.0, wires=0), generators, paulixops, sector,
            wire_order=H.wires, op_gen=zero_ham,
        )
        assert res == []

    def test_callable_op_with_hamiltonian_op_gen(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        gen = qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)],
        )
        fn = tapering.taper_operation(
            qp.SingleExcitation, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2], op_gen=gen,
        )
        assert callable(fn)
        ops = fn(0.5)
        assert len(ops) == 1
        assert np.isclose(ops[0].data[0], 0.25j, atol=1e-8)

    def test_instance_op_with_callable_op_gen_requires_wires(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        se = qp.SingleExcitation(0.5, wires=[0, 2])
        with pytest.raises(ValueError, match="op_wires"):
            tapering.taper_operation(
                se, generators, paulixops, sector,
                wire_order=H.wires, op_gen=gen_fn,
            )
        # with op_wires it works
        res = tapering.taper_operation(
            se, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2], op_gen=gen_fn,
        )
        assert len(res) == 1
        assert res[0].name == "Exp"

    def test_tapered_op_records_in_tape(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        fn = tapering.taper_operation(
            qp.SingleExcitation, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2],
        )
        with qp.tape.QuantumTape() as tape:
            fn(0.3)
        assert len(tape.operations) >= 1
        for op in tape.operations:
            assert op.name == "Exp"

    def test_tapered_op_recording_returns_none(self, heh):
        """In a recording context the wrapped function queues ops and returns None."""
        H, _, generators, paulixops, sector, _ = heh
        fn = tapering.taper_operation(
            qp.SingleExcitation, generators, paulixops, sector,
            wire_order=H.wires, op_wires=[0, 2],
        )
        with qp.tape.QuantumTape():
            ret = fn(0.3)
        assert ret is None

    def test_complex_parameter_operation(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.SingleExcitation(1.0 + 0.5j, wires=[0, 2]),
            generators, paulixops, sector, wire_order=H.wires,
        )
        assert len(res) == 1
        assert res[0].name == "Exp"
        # coefficient should carry both real and imaginary components
        val = res[0].data[0]
        assert np.isclose(np.real(val), -0.25, atol=1e-8)
        assert np.isclose(np.imag(val), 0.5, atol=1e-8)

    def test_cnot_generator_non_commuting_returns_empty(self, heh):
        H, _, generators, paulixops, sector, _ = heh
        res = tapering.taper_operation(
            qp.CNOT(wires=[0, 2]), generators, paulixops, sector, wire_order=H.wires
        )
        assert res == []

    def test_single_qubit_rotation_tapered(self, h2_pipeline):
        """RZ on wire 0 commutes with H2's ZZ generators."""
        H, _, generators, paulixops, sector = h2_pipeline
        res = tapering.taper_operation(
            qp.RZ(0.4, wires=0), generators, paulixops, sector, wire_order=H.wires
        )
        assert len(res) == 1
        assert res[0].name == "Exp"


# ---------------------------------------------------------------------------
# Module-level attributes and consistency relations
# ---------------------------------------------------------------------------

class TestModuleAttributes:
    def test_memory_splitting_constant(self):
        assert tapering.PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000

    def test_functions_exposed_on_pennylane(self):
        assert qp.taper is tapering.taper
        assert qp.taper_operation is tapering.taper_operation
        assert qp.symmetry_generators is tapering.symmetry_generators

    def test_taper_operation_matches_manual_taper_of_generator(self, heh):
        """The Exp coefficient equals the tapered generator coefficient."""
        H, _, generators, paulixops, sector, _ = heh
        se = qp.SingleExcitation(1.0, wires=[0, 2])
        gen_ps = tapering._build_generator(se, wire_order=H.wires)
        tapered_gen = tapering.taper(
            gen_ps.operation(), generators, paulixops, sector
        )
        expected = pauli_sentence(tapered_gen)
        expected.simplify()
        expected = PauliSentence({pw: c for pw, c in expected.items() if abs(c) > 1e-8})
        res = tapering.taper_operation(
            se, generators, paulixops, sector, wire_order=H.wires
        )
        assert len(res) == len(expected)
        for (pw, coeff), op in zip(expected.items(), res):
            # Exp stores i*theta*coeff as its parameter; compare magnitudes
            assert np.isclose(abs(op.data[0]), abs(coeff), atol=1e-8)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.math import binary_finite_reduced_row_echelon
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.pauli.utils import _binary_matrix_from_pws

def _pauli_matrix(word, wire_order):
    """Explicit dense matrix of a PauliWord on the given wire order."""
    return qp.matrix(PauliWord(word).operation(wire_order=wire_order))

def _sym_generators_for_ham(ham):
    """Return (generators, paulixops) for a Hamiltonian."""
    gens = tapering.symmetry_generators(ham)
    px = tapering.paulix_ops(gens, len(ham.wires))
    return (gens, px)

def test_qsc_r1_optimal_sector_validation_errors_s1_1():
    """optimal_sector raises ValueError for invalid electron counts."""
    ham = qp.PauliZ(0) @ qp.PauliZ(1)
    gens = tapering.symmetry_generators(ham)
    with pytest.raises(ValueError, match='greater than zero'):
        tapering.optimal_sector(ham, gens, 0)
    with pytest.raises(ValueError, match='smaller than number of active electrons'):
        tapering.optimal_sector(ham, gens, 5)

def test_qsc_r1_optimal_sector_returns_pm_one_s1_2():
    """optimal_sector returns a list of +/-1 values."""
    ham = qp.PauliZ(0) @ qp.PauliZ(1)
    gens = tapering.symmetry_generators(ham)
    sector = tapering.optimal_sector(ham, gens, 1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (1, -1)

def test_qsc_r1_build_callables_errors_s1_3():
    """_build_callables raises for missing op_wires and bad op_gen signature."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        tapering._build_callables(lambda theta, wires: qp.RZ(theta, wires=wires))

    def bad_gen(wires, extra):
        return qp.PauliZ(wires)
    with pytest.raises(TypeError, match='wires'):
        tapering._build_callables(qp.RZ(0.1, wires=0), op_wires=[0], op_gen=bad_gen)

def test_qsc_r1_build_generator_invalid_op_gen_s1_4():
    """_build_generator raises ValueError for a non-operator op_gen."""
    op = qp.RZ(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        tapering._build_generator(op, [0], op_gen='not_an_operator')

def test_qsc_r1_build_generator_wrong_op_gen_s1_5():
    """_build_generator raises ValueError when op_gen does not match the operation."""
    op = qp.RZ(0.5, wires=0)
    wrong_gen = qp.PauliX(0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tapering._build_generator(op, [0], op_gen=wrong_gen)

def test_qsc_r1_split_pauli_sentence_chunks_s1_6():
    """_split_pauli_sentence splits into chunks of max_size."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1
    combined = PauliSentence()
    for c in chunks:
        combined += c
    assert combined == ps

def test_qsc_r1_taper_operation_noncommuting_generator_s1_7():
    """taper_operation on an operation whose generator does not commute with symmetries
    returns an empty list (no tapered ops)."""
    ham = qp.PauliZ(0) @ qp.PauliZ(1)
    gens = tapering.symmetry_generators(ham)
    px = tapering.paulix_ops(gens, 2)
    sector = [1] * len(gens)
    op = qp.RX(0.5, wires=0)
    tapered_ops = tapering.taper_operation(op, gens, px, sector, wire_order=[0, 1])
    assert tapered_ops == []

# === Segment 2 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.math import binary_finite_reduced_row_echelon
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.pauli.utils import _binary_matrix_from_pws

def _sym_generators_2q():
    """Return a 2-qubit Hamiltonian with 3 symmetry generators (covers all 4 pauli_map keys)."""
    H = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1), qp.PauliY(0) @ qp.PauliY(1)])
    return H

def _sym_generators_3q():
    """3-qubit Hamiltonian whose symmetry generators include a Y-containing generator."""
    H = qp.Hamiltonian([1.0, 1.0, 1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliZ(1) @ qp.PauliZ(2), qp.PauliX(0) @ qp.PauliX(1) @ qp.PauliX(2), qp.PauliY(0) @ qp.PauliY(1) @ qp.PauliY(2)])
    return H

def test_qsc_r2_taper_operation_complex_parameter_phase_s2_1():
    """taper_operation with a complex parameter -> verify exact exp matrix."""
    H = _sym_generators_2q()
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, 2)
    sector = tapering.optimal_sector(H, gens, 2)
    theta = 0.73 + 0j
    op = qp.RZ(theta, wires=0)
    tapered = tapering.taper_operation(op, gens, xops, sector, wire_order=[0, 1])
    assert isinstance(tapered, list)
    for t_op in tapered:
        mat = qp.matrix(t_op, wire_order=t_op.wires)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-06, atol=1e-07)
        assert np.max(np.abs(np.imag(mat))) > 0.001

def test_qsc_r2_optimal_sector_validation_errors_s2_2():
    """optimal_sector raises ValueError for invalid electron counts."""
    H = _sym_generators_2q()
    gens = tapering.symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        tapering.optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        tapering.optimal_sector(H, gens, active_electrons=5)

def test_qsc_r2_build_callables_errors_s2_3():
    """_build_callables raises documented errors for missing wires / bad op_gen."""

    def op_factory(theta, wires):
        return qp.RX(theta, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        tapering._build_callables(op_factory, op_wires=None)

    def bad_gen(wires, extra):
        return qp.PauliZ(wires)
    with pytest.raises(TypeError, match='wires'):
        tapering._build_callables(qp.RX(0.5, wires=0), op_wires=[0], op_gen=bad_gen)

def test_qsc_r2_build_generator_invalid_op_gen_s2_4():
    """_build_generator raises ValueError for an incorrect user-provided generator."""
    op = qp.RX(0.5, wires=0)
    bad_gen = qp.PauliZ(0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tapering._build_generator(op, wire_order=[0], op_gen=bad_gen)

def test_qsc_r2_build_generator_non_operator_op_gen_s2_5():
    """_build_generator raises ValueError for a non-operator op_gen."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='needs to be a valid operator'):
        tapering._build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_r2_kernel_binary_field_s2_6():
    """_kernel returns a basis of the nullspace over GF(2)."""
    B = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    K = tapering._kernel(B)
    for row in K:
        prod = B @ row % 2
        np.testing.assert_array_equal(prod, np.zeros(B.shape[0], dtype=int))
    assert K.shape[0] == 2

def test_qsc_r2_split_pauli_sentence_chunks_s2_7():
    """_split_pauli_sentence splits into chunks of max_size."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    combined = PauliSentence()
    for c in chunks:
        combined += c
    assert combined == ps

def test_qsc_r2_taper_operation_noncommuting_empty_s2_8():
    """taper_operation with a generator that does not commute with symmetries -> empty list."""
    H = _sym_generators_2q()
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, 2)
    sector = tapering.optimal_sector(H, gens, 2)
    op = qp.RX(0.37, wires=0)
    tapered = tapering.taper_operation(op, gens, xops, sector, wire_order=[0, 1])
    assert isinstance(tapered, list)
    assert len(tapered) == 0

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.math import binary_finite_reduced_row_echelon
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.pauli.utils import _binary_matrix_from_pws

def _sym_generators_2q_s3():
    """2-qubit Hamiltonian whose symmetry generators include a Y-type generator."""
    H = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1), qp.PauliY(0) @ qp.PauliY(1)])
    return H

def _sym_generators_3q_s3():
    """3-qubit Hamiltonian whose symmetry generators include a Y-containing generator."""
    H = qp.Hamiltonian([1.0, 1.0, 1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliZ(1) @ qp.PauliZ(2), qp.PauliX(0) @ qp.PauliX(1) @ qp.PauliX(2), qp.PauliY(0) @ qp.PauliY(1) @ qp.PauliY(2)])
    return H

def _ps_matrix(ps, wire_order):
    """Reconstruct the dense matrix of a PauliSentence on the given wire order."""
    return qp.matrix(ps.operation(), wire_order=wire_order)

def test_qsc_r2_build_generator_nonparam_complex_phase_s3_1():
    """Non-parametrized gate with complex eigenvalues -> logm has nonzero imaginary part."""
    A = np.array([[0.3, 0.4 + 0.5j], [0.4 - 0.5j, -0.2]], dtype=complex)
    U = scipy.linalg.expm(1j * A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-08, atol=1e-09)

    class _CustomOp(qp.operation.Operation):
        num_wires = 1
        num_params = 0

        def compute_matrix(self):
            return U
    op = _CustomOp(wires=[0])
    gen = tapering._build_generator(op, wire_order=[0])
    gen_mat = _ps_matrix(gen, wire_order=[0])
    expected = 1j * scipy.linalg.logm(U)
    assert np.max(np.abs(np.imag(expected))) > 0.001, f'Expected nonzero imaginary part in 1j*logm(U), got max|Im|={np.max(np.abs(np.imag(expected)))}'
    expected_no_id = expected - np.trace(expected) / 2 * np.eye(2)
    np.testing.assert_allclose(gen_mat, expected_no_id, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(gen_mat))) > 0.001
    np.testing.assert_allclose(np.imag(gen_mat), np.imag(expected_no_id), rtol=1e-06, atol=1e-07)
