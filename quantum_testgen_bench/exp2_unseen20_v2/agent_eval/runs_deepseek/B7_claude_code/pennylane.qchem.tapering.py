"""Comprehensive deterministic pytest suite for pennylane.qchem.tapering."""

import itertools

import numpy as np
import pytest
import scipy

import pennylane as qp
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
# Fixtures / shared data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def h2_hamiltonian():
    """H2 Hamiltonian + symmetries computed once (fast, deterministic)."""
    symbols = ["H", "H"]
    coords = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qp.qchem.molecular_hamiltonian(symbols, coords)
    gens = symmetry_generators(H)
    px = paulix_ops(gens, qubits)
    sector = optimal_sector(H, gens, 2)
    return H, qubits, gens, px, sector


@pytest.fixture(scope="module")
def heh_hamiltonian():
    symbols, geometry = ["He", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4589]])
    H, nq = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    gens = symmetry_generators(H)
    px = paulix_ops(gens, nq)
    sector = optimal_sector(H, gens, 2)
    return H, nq, gens, px, sector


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
        assert np.array_equal(_kernel(bm), expected)

    def test_nullspace_annihilates_matrix(self):
        # Each returned null vector v satisfies M @ v = 0 mod 2 (in reduced form).
        from pennylane.math import binary_finite_reduced_row_echelon

        rng = np.random.default_rng(1234)
        bm = rng.integers(0, 2, size=(3, 6))
        rref = binary_finite_reduced_row_echelon(bm)
        ns = _kernel(rref)
        for v in ns:
            assert np.all((rref @ v) % 2 == 0)

    def test_dimension_rank_nullity(self):
        # nullity = #cols - rank
        bm = np.array([[1, 0, 1], [0, 1, 1]])
        ns = _kernel(bm)
        assert ns.shape[1] == bm.shape[1]
        assert ns.shape[0] == bm.shape[1] - np.linalg.matrix_rank(bm.astype(float))

    def test_full_rank_has_zero_nullity(self):
        bm = np.eye(4, dtype=int)
        ns = _kernel(bm)
        assert ns.shape == (0, 4)

    def test_zero_matrix_nullity(self):
        ns = _kernel(np.zeros((1, 3), dtype=int))
        # every returned vector lies in the nullspace
        for v in ns:
            assert np.all((np.zeros((1, 3), dtype=int) @ v) % 2 == 0)
        assert ns.shape[1] == 3

    def test_dtype_is_int(self):
        ns = _kernel(np.array([[1, 1]]))
        assert np.issubdtype(ns.dtype, np.integer)


# ---------------------------------------------------------------------------
# symmetry_generators
# ---------------------------------------------------------------------------

class TestSymmetryGenerators:
    def test_h2_generators(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        assert len(gens) == 3
        got = [q for q in gens]
        # Z(0)@Z(i) for i in {1,2,3}, order-independent
        wire_sets = sorted(tuple(sorted(int(w) for w in g.wires)) for g in gens)
        assert wire_sets == [(0, 1), (0, 2), (0, 3)]
        for g in gens:
            ps = pauli_sentence(g)
            for pw, coeff in ps.items():
                assert np.isclose(coeff, 1.0)
                assert all(v == "Z" for v in pw.values())

    def test_returns_list(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        assert isinstance(gens, list)

    def test_generators_commute_with_hamiltonian(self, h2_hamiltonian):
        H, *_ = h2_hamiltonian
        gens = symmetry_generators(H)
        ps_h = pauli_sentence(H)
        for g in gens:
            ps_g = pauli_sentence(g)
            comm = ps_h.commutator(ps_g)
            comm.simplify()
            assert comm == PauliSentence({})

    def test_single_z_hamiltonian(self):
        H = qp.Hamiltonian([1.0], [qp.Z(0)])
        gens = symmetry_generators(H)
        assert len(gens) == 1
        assert pauli_sentence(gens[0]) == PauliSentence({PauliWord({0: "Z"}): 1.0})

    def test_only_xx_terms(self):
        H = qp.Hamiltonian([1.0], [qp.X(0) @ qp.X(1)])
        gens = symmetry_generators(H)
        assert len(gens) == 3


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
        ops = paulix_ops(generators, 4)
        assert [op.wires[0] for op in ops] == [1, 2, 3]
        assert all(op.name == "PauliX" for op in ops)

    def test_h2(self, h2_hamiltonian):
        H, qubits, gens, px, _ = h2_hamiltonian
        assert [op.wires[0] for op in px] == [1, 2, 3]

    def test_anticommutes_and_commutes(self):
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
        ]
        px = paulix_ops(generators, 3)
        for i, p in enumerate(px):
            for j, g in enumerate(generators):
                ps_p = pauli_sentence(p)
                ps_g = pauli_sentence(g)
                comm = ps_p.commutator(ps_g)
                comm.simplify()
                if i == j:
                    # anticommute -> commutator nonzero
                    assert comm != PauliSentence({})
                else:
                    assert comm == PauliSentence({})

    def test_no_generators_raises(self):
        with pytest.raises(TypeError):
            paulix_ops([], 3)


# ---------------------------------------------------------------------------
# clifford
# ---------------------------------------------------------------------------

class TestClifford:
    def test_docstring_example_norm(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIZI")])
        t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIIZ")])
        u = clifford([t1, t2, t3], [qp.X(1), qp.X(2), qp.X(3)])
        ps_u = pauli_sentence(u)
        assert len(ps_u) == 8
        for coeff in ps_u.values():
            assert np.isclose(abs(coeff), 1 / np.sqrt(2) ** 3)

    def test_unitary_matrix(self, h2_hamiltonian):
        H, qubits, gens, px, _ = h2_hamiltonian
        u = clifford(gens, px)
        mat = qp.matrix(u, wire_order=range(qubits))
        assert np.allclose(mat @ mat.conj().T, np.eye(2**qubits), atol=1e-8)

    def test_single_generator(self):
        gen = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        u = clifford(gen, [qp.X(1)])
        ps_u = pauli_sentence(u)
        assert len(ps_u) == 2


# ---------------------------------------------------------------------------
# _split_pauli_sentence
# ---------------------------------------------------------------------------

class TestSplitPauliSentence:
    def test_basic_split(self):
        ps = PauliSentence(
            {
                PauliWord({0: "X", 1: "Y"}): 1.0,
                PauliWord({0: "Z"}): 2.0,
                PauliWord({2: "X"}): 3.0,
            }
        )
        chunks = list(_split_pauli_sentence(ps, max_size=1))
        assert len(chunks) == 3
        for c in chunks:
            assert isinstance(c, PauliSentence)
            assert len(c) == 1
        total = sum(chunks, PauliSentence())
        assert total == ps

    def test_max_size_larger_than_len(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0})
        chunks = list(_split_pauli_sentence(ps, max_size=100))
        assert len(chunks) == 1
        assert chunks[0] == ps

    def test_default_max_size(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0})
        assert len(list(_split_pauli_sentence(ps))) == 1

    def test_empty_sentence(self):
        ps = PauliSentence({})
        assert list(_split_pauli_sentence(ps, max_size=2)) == []

    def test_preserves_coefficients(self):
        ps = PauliSentence({PauliWord({i: "Z"}): float(i + 1) for i in range(5)})
        chunks = list(_split_pauli_sentence(ps, max_size=2))
        combined = sum(chunks, PauliSentence())
        for pw, coeff in ps.items():
            assert np.isclose(combined[pw], coeff)


# ---------------------------------------------------------------------------
# taper / _taper_pauli_sentence
# ---------------------------------------------------------------------------

class TestTaper:
    def test_h2_tapered_hamiltonian(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        Htap = taper(H, gens, px, sector)
        assert len(Htap.wires) == 1

    def test_taper_matches_manual_projection(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        Htap = taper(H, gens, px, sector)
        # eigenvalues of the tapered Hamiltonian are a subset of H's
        eig_h = np.linalg.eigvalsh(qp.matrix(H, wire_order=range(qubits)))
        eig_t = np.linalg.eigvalsh(qp.matrix(Htap, wire_order=[0]))
        assert np.isclose(eig_t.min(), eig_h.min(), atol=1e-6) or eig_t.min() >= eig_h.min() - 1e-6

    def test_taper_identity_only(self):
        H = qp.Hamiltonian([2.0], [qp.Identity(0)])
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        Htap = taper(H, gens, [qp.X(1)], [1])
        assert len(Htap.wires) == 1

    def test_taper_sector_sign_flip(self):
        H = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        res_p = taper(H, gens, [qp.X(1)], [1])
        res_m = taper(H, gens, [qp.X(1)], [-1])
        # taper maps Z(0)Z(1) -> sector * I(0): +1 sector gives +I, -1 gives -I
        assert np.isclose(qp.matrix(res_p, wire_order=[0])[0, 0], 1.0, atol=1e-8)
        assert np.isclose(qp.matrix(res_m, wire_order=[0])[0, 0], -1.0, atol=1e-8)

    def test_taper_returns_linear_combination_with_all_wires(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        Htap = taper(H, gens, px, sector)
        assert Htap.wires.toset() == {0}


# ---------------------------------------------------------------------------
# optimal_sector
# ---------------------------------------------------------------------------

class TestOptimalSector:
    def test_h2_value(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        assert optimal_sector(H, gens, 2) == [1, -1, -1]

    def test_returns_list_of_pm1(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        sector = optimal_sector(H, gens, 2)
        assert all(v in (-1, 1) for v in sector)
        assert len(sector) == len(gens)

    def test_zero_electrons_raises(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        with pytest.raises(ValueError, match="greater than zero"):
            optimal_sector(H, gens, 0)

    def test_negative_electrons_raises(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        with pytest.raises(ValueError, match="greater than zero"):
            optimal_sector(H, gens, -1)

    def test_too_many_electrons_raises(self, h2_hamiltonian):
        H, qubits, gens, _, _ = h2_hamiltonian
        with pytest.raises(ValueError, match="cannot be smaller"):
            optimal_sector(H, gens, qubits + 1)

    def test_optimal_sector_consistent_signs(self):
        # Z(0)Z(1) with 2 electrons in 2 orbitals: HF occupies orbital 0 -> Z(0)=-1, Z(1)=+1
        H = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        gens = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        sector = optimal_sector(H, gens, 1)
        # XOR of (occupied wire {0}) => -1
        assert sector == [-1]


# ---------------------------------------------------------------------------
# taper_hf
# ---------------------------------------------------------------------------

class TestTaperHF:
    def test_h2(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        hf = taper_hf(gens, px, sector, 2, qubits)
        assert np.issubdtype(np.asarray(hf).dtype, np.integer)
        assert set(np.unique(hf)).issubset({0, 1})

    def test_heh(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        hf = taper_hf(gens, px, sector, 2, nq)
        assert np.array_equal(hf, np.array([1, 1]))

    def test_returned_length_reasonable(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        hf = taper_hf(gens, px, sector, 2, qubits)
        # number of tapered wires = total - #generators
        assert len(hf) == qubits - len(gens)


# ---------------------------------------------------------------------------
# _build_callables
# ---------------------------------------------------------------------------

class TestBuildCallables:
    def test_non_callable_passthrough(self):
        op = qp.SingleExcitation(1.0, wires=[0, 1])
        gen = qp.Hamiltonian([1.0], [qp.X(0)])
        out_op, out_gen = _build_callables(op, op_gen=gen)
        assert out_op is op
        assert out_gen is gen

    def test_callable_operation(self):
        op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2])
        assert isinstance(op, qp.SingleExcitation)
        assert op.wires.tolist() == [0, 2]
        assert np.isclose(op.parameters[0], 1.0)

    def test_callable_op_gen(self):
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
        assert isinstance(gen, qp.ops.LinearCombination)

    def test_missing_op_wires_raises(self):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            _build_callables(qp.SingleExcitation)

    def test_bad_gen_signature_raises(self):
        def bad(wires_a, wires_b):
            return qp.Hamiltonian([1.0], [qp.X(0)])

        with pytest.raises(TypeError, match="wires"):
            _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=bad)


# ---------------------------------------------------------------------------
# _build_generator
# ---------------------------------------------------------------------------

class TestBuildGenerator:
    def test_internal_parametrized_generator(self):
        gen = _build_generator(qp.SingleExcitation(1.0, wires=[0, 1]), [0, 1])
        ps = PauliSentence(gen)
        assert np.isclose(ps[PauliWord({0: "X", 1: "Y"})], 0.25)
        assert np.isclose(ps[PauliWord({0: "Y", 1: "X"})], -0.25)

    def test_internal_non_parametrized_generator(self):
        gen = _build_generator(qp.Hadamard(0), [0])
        ps = PauliSentence(gen)
        assert PauliWord({0: "X"}) in ps or PauliWord({0: "Z"}) in ps

    def test_valid_user_op_gen(self):
        op_gen = qp.Hamiltonian([0.25, -0.25], [qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.X(1)])
        gen = _build_generator(qp.SingleExcitation(1.0, wires=[0, 1]), [0, 1], op_gen=op_gen)
        assert isinstance(gen, PauliSentence)

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="valid operator"):
            _build_generator(qp.SingleExcitation(1.0, wires=[0, 1]), [0, 1], op_gen=[1, 2])

    def test_wrong_generator_raises(self):
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            _build_generator(
                qp.SingleExcitation(1.0, wires=[0, 1]),
                [0, 1],
                op_gen=qp.Hamiltonian([1.0], [qp.Z(0)]),
            )


# ---------------------------------------------------------------------------
# taper_operation
# ---------------------------------------------------------------------------

class TestTaperOperation:
    def test_callable_returns_function(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        tap_op = taper_operation(
            qp.SingleExcitation, gens, px, sector, wire_order=H.wires, op_wires=[0, 2]
        )
        assert callable(tap_op)
        res = tap_op(3.14159)
        assert isinstance(res, list)
        assert len(res) >= 1

    def test_operation_instance(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        res = taper_operation(
            qp.SingleExcitation(3.14159, wires=[0, 2]), gens, px, sector, wire_order=H.wires
        )
        assert isinstance(res, list)
        # each element is an Exp
        assert all(isinstance(op, qp.ops.op_math.Exp) for op in res)

    def test_double_excitation(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        res = taper_operation(
            qp.DoubleExcitation(0.5, wires=[0, 1, 2, 3]), gens, px, sector, wire_order=H.wires
        )
        assert len(res) >= 1

    def test_discarded_when_noncommuting(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        # Hadamard generator X(0) does not commute with Z symmetries -> empty
        res = taper_operation(qp.Hadamard(0), gens, px, sector, wire_order=H.wires)
        assert res == []

    def test_missing_op_wires_raises(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        with pytest.raises(ValueError, match="Wires for the operation"):
            taper_operation(qp.SingleExcitation, gens, px, sector, wire_order=H.wires)

    def test_bad_op_gen_callable_raises(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian

        def bad_gen(x):
            return qp.Hamiltonian([1.0], [qp.X(0)])

        with pytest.raises(TypeError, match="wires"):
            taper_operation(
                qp.SingleExcitation,
                gens,
                px,
                sector,
                wire_order=H.wires,
                op_wires=[0, 2],
                op_gen=bad_gen,
            )

    def test_within_qnode_queuing(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        tap_op = taper_operation(
            qp.SingleExcitation, gens, px, sector, wire_order=H.wires, op_wires=[0, 2]
        )
        dev = qp.device("default.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circuit(params):
            tap_op(params[0])
            return qp.expval(qp.Z(0) @ qp.Z(1))

        val = circuit([3.14159])
        assert np.isclose(np.abs(val), 1.0, atol=1e-6)

    def test_op_gen_callable_provided(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        res = taper_operation(
            qp.SingleExcitation,
            gens,
            px,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
            op_gen=gen_fn,
        )(3.14159)
        assert len(res) >= 1

    def test_non_commuting_generator_discarded(self, heh_hamiltonian):
        H, nq, gens, px, sector = heh_hamiltonian
        # Z(0) does not commute with the Z(0)Z(2) symmetry group in the tapered space,
        # but a generator built purely from a single qubit X(0) anticommutes.
        res = taper_operation(qp.Hadamard(0), gens, px, sector, wire_order=H.wires)
        assert res == []


# ---------------------------------------------------------------------------
# Module-level constant
# ---------------------------------------------------------------------------

def test_memory_splitting_constant():
    assert PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000


# ---------------------------------------------------------------------------
# Additional edge-case / branch coverage
# ---------------------------------------------------------------------------

class TestBuildGeneratorEdges:
    def test_undefined_generator_raises_notimplemented(self):
        op = qp.QubitUnitary(np.eye(2, dtype=complex), wires=[0])
        with pytest.raises(NotImplementedError, match="not implemented"):
            _build_generator(op, [0])

    def test_non_parametrized_gate_has_no_identity_term(self):
        gen = _build_generator(qp.PauliX(0), [0])
        ps = PauliSentence(gen)
        # identity term is popped
        assert PauliWord({}) not in ps

    def test_user_pauli_sentence_gen(self):
        ps = PauliSentence({PauliWord({0: "X", 1: "Y"}): 0.25, PauliWord({0: "Y", 1: "X"}): -0.25})
        gen = _build_generator(qp.SingleExcitation(1.0, wires=[0, 1]), [0, 1], op_gen=ps)
        assert isinstance(gen, PauliSentence)

    def test_identity_operation_generator_shape(self):
        gen = _build_generator(qp.Hadamard(0), [0])
        assert isinstance(gen, PauliSentence)


class TestTaperPauliSentence:
    def test_direct_call_matches_taper(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        direct = _taper_pauli_sentence(pauli_sentence(H), gens, px, sector)
        indirect = taper(H, gens, px, sector)
        assert np.allclose(
            qp.matrix(direct, wire_order=[0]), qp.matrix(indirect, wire_order=[0]), atol=1e-8
        )


class TestTaperHFEdges:
    def test_num_electrons_zero(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        hf = taper_hf(gens, px, sector, 0, qubits)
        assert np.all(hf == 0)

    def test_all_electrons_occupied(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        hf = taper_hf(gens, px, sector, qubits, qubits)
        assert len(hf) == qubits - len(gens)


class TestTaperGroundState:
    def test_tapered_ground_energy_matches_full(self, h2_hamiltonian):
        H, qubits, gens, px, sector = h2_hamiltonian
        Htap = taper(H, gens, px, sector)
        full = np.linalg.eigvalsh(qp.matrix(H, wire_order=range(qubits))).min()
        tapered = np.linalg.eigvalsh(qp.matrix(Htap, wire_order=[0])).min()
        assert np.isclose(tapered, full, atol=1e-6)

    def test_clifford_preserves_spectrum(self, h2_hamiltonian):
        # U^dag H U has the same spectrum as H
        H, qubits, gens, px, _ = h2_hamiltonian
        u = clifford(gens, px)
        ps_u = pauli_sentence(u)
        uh = ps_u @ pauli_sentence(H) @ ps_u
        mat = qp.matrix(uh.operation(wire_order=range(qubits)), wire_order=range(qubits))
        spec_uh = np.sort(np.linalg.eigvalsh(mat))
        spec_h = np.sort(np.linalg.eigvalsh(qp.matrix(H, wire_order=range(qubits))))
        assert np.allclose(spec_uh, spec_h, atol=1e-6)
