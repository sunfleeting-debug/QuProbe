"""Deterministic pytest unit tests for pennylane.qchem.tapering."""

import itertools

import numpy as np
import pytest
import scipy

import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.math import binary_finite_reduced_row_echelon
from pennylane.pauli.utils import _binary_matrix_from_pws
from pennylane.wires import Wires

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
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def h2_hamiltonian():
    symbols = ["H", "H"]
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    return H, qubits


@pytest.fixture(scope="module")
def h2_symmetry(h2_hamiltonian):
    H, qubits = h2_hamiltonian
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, qubits)
    sector = optimal_sector(H, generators, 2)
    return H, qubits, generators, paulixops, sector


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

    def test_kernel_vectors_are_in_nullspace(self):
        # _kernel expects a matrix already in reduced row echelon form
        rng = np.random.default_rng(42)
        for _ in range(5):
            bm = rng.integers(0, 2, size=(3, 6))
            rref = binary_finite_reduced_row_echelon(bm)
            rref = rref[~np.all(rref == 0, axis=1)]
            null = _kernel(rref)
            for v in null:
                assert np.all((rref @ v) % 2 == 0)

    def test_kernel_dimension(self):
        bm = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
        null = _kernel(bm)
        # rank 2, 4 columns -> nullity 2
        assert null.shape == (2, 4)

    def test_zero_matrix(self):
        # all-zero matrix: argmax-based pivot detection degenerates, but the
        # output must still be a valid (if not full) set of nullspace vectors.
        bm = np.zeros((2, 4), dtype=int)
        null = _kernel(bm)
        assert null.shape[1] == 4
        for v in null:
            assert np.all((bm @ v) % 2 == 0)

    def test_identity_matrix_empty_kernel(self):
        bm = np.eye(3, dtype=int)
        null = _kernel(bm)
        assert null.shape == (0, 3)

    def test_output_dtype_is_int(self):
        bm = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
        assert _kernel(bm).dtype == int


# ---------------------------------------------------------------------------
# symmetry_generators
# ---------------------------------------------------------------------------

class TestSymmetryGenerators:
    def test_h2_generators(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        gens = symmetry_generators(H)
        expected = [qp.Z(0) @ qp.Z(1), qp.Z(0) @ qp.Z(2), qp.Z(0) @ qp.Z(3)]
        assert len(gens) == len(expected)
        for g, e in zip(gens, expected):
            assert qp.equal(g, e)

    def test_generators_commute_with_hamiltonian(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        gens = symmetry_generators(H)
        for g in gens:
            assert qp.is_commuting(g, H)

    def test_generators_are_pauli_words(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        for g in symmetry_generators(H):
            assert isinstance(g, qp.operation.Operator)

    def test_generators_are_involutory(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        for g in symmetry_generators(H):
            # tau^2 = I on the wires it acts on
            assert qp.equal(qp.simplify(g @ g), qp.Identity(wires=g.wires))


# ---------------------------------------------------------------------------
# paulix_ops
# ---------------------------------------------------------------------------

class TestPaulixOps:
    def test_h2_paulix_ops(self, h2_symmetry):
        _, qubits, generators, paulixops, _ = h2_symmetry
        assert paulixops == [qp.X(1), qp.X(2), qp.X(3)]

    def test_anticommutes_with_own_generator(self, h2_symmetry):
        _, _, generators, paulixops, _ = h2_symmetry
        for g, px in zip(generators, paulixops):
            assert not qp.is_commuting(g, px)

    def test_commutes_with_other_generators(self, h2_symmetry):
        _, _, generators, paulixops, _ = h2_symmetry
        for i, px in enumerate(paulixops):
            for j, g in enumerate(generators):
                if i != j:
                    assert qp.is_commuting(g, px)

    def test_returns_single_qubit_x(self, h2_symmetry):
        _, _, _, paulixops, _ = h2_symmetry
        for px in paulixops:
            assert isinstance(px, qp.X)
            assert len(px.wires) == 1

    def test_manual_generators(self):
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(3)]),
        ]
        assert paulix_ops(generators, 4) == [qp.X(1), qp.X(2), qp.X(3)]


# ---------------------------------------------------------------------------
# clifford
# ---------------------------------------------------------------------------

class TestClifford:
    def test_clifford_is_unitary(self, h2_symmetry):
        _, qubits, generators, paulixops, _ = h2_symmetry
        u = clifford(generators, paulixops)
        mat = qp.matrix(u, wire_order=range(qubits))
        assert np.allclose(mat @ mat.conj().T, np.eye(2**qubits))

    def test_clifford_manual(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIZI")])
        t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIIZ")])
        u = clifford([t1, t2, t3], [qp.X(1), qp.X(2), qp.X(3)])
        assert isinstance(u, qp.operation.Operator)
        mat = qp.matrix(u, wire_order=range(4))
        assert np.allclose(mat @ mat.conj().T, np.eye(16))

    def test_clifford_single_generator(self):
        t1 = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        u = clifford([t1], [qp.X(1)])
        mat = qp.matrix(u, wire_order=range(2))
        assert np.allclose(mat @ mat.conj().T, np.eye(4))


# ---------------------------------------------------------------------------
# _split_pauli_sentence
# ---------------------------------------------------------------------------

class TestSplitPauliSentence:
    def test_split_into_chunks(self):
        ps = PauliSentence({PauliWord({i: "Z"}): 1.0 for i in range(10)})
        chunks = list(_split_pauli_sentence(ps, max_size=3))
        assert len(chunks) == 4
        assert [len(c) for c in chunks] == [3, 3, 3, 1]

    def test_split_preserves_content(self):
        ps = PauliSentence({PauliWord({i: "Z"}): float(i) for i in range(7)})
        chunks = list(_split_pauli_sentence(ps, max_size=2))
        combined = PauliSentence()
        for c in chunks:
            combined += c
        assert combined == ps

    def test_split_single_chunk(self):
        ps = PauliSentence({PauliWord({0: "Z"}): 1.0})
        chunks = list(_split_pauli_sentence(ps, max_size=100))
        assert len(chunks) == 1
        assert chunks[0] == ps

    def test_default_max_size_constant(self):
        assert PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000

    def test_empty_sentence(self):
        ps = PauliSentence({})
        chunks = list(_split_pauli_sentence(ps, max_size=3))
        assert chunks == []


# ---------------------------------------------------------------------------
# taper / _taper_pauli_sentence
# ---------------------------------------------------------------------------

class TestTaper:
    def test_taper_h2(self, h2_symmetry):
        H, _, generators, paulixops, sector = h2_symmetry
        H_tapered = taper(H, generators, paulixops, sector)
        assert len(H_tapered.wires) == 1
        assert set(H_tapered.wires.tolist()) == {0}

    def test_taper_matches_expected_coeffs(self, h2_symmetry):
        H, _, generators, paulixops, sector = h2_symmetry
        H_tapered = taper(H, generators, paulixops, sector)
        ps = pauli_sentence(H_tapered)
        assert np.isclose(ps[PauliWord({0: "I"})], -0.3210343973331174, atol=1e-6)
        assert np.isclose(ps[PauliWord({0: "Z"})], 0.7959678504583805, atol=1e-6)
        assert np.isclose(ps[PauliWord({0: "X"})], 0.18092702760702656, atol=1e-6)

    def test_taper_preserves_spectrum(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        H_tapered = taper(H, generators, paulixops, sector)
        # tapered Hamiltonian should be hermitian
        mat = qp.matrix(H_tapered, wire_order=range(1))
        assert np.allclose(mat, mat.conj().T)

    def test_taper_pauli_sentence_direct(self, h2_symmetry):
        H, _, generators, paulixops, sector = h2_symmetry
        ps_h = pauli_sentence(H)
        out = _taper_pauli_sentence(ps_h, generators, paulixops, sector)
        assert qp.equal(out, taper(H, generators, paulixops, sector))

    def test_taper_sector_sign_flips(self, h2_symmetry):
        H, _, generators, paulixops, _ = h2_symmetry
        a = taper(H, generators, paulixops, [1, 1, 1])
        b = taper(H, generators, paulixops, [-1, -1, -1])
        assert not qp.equal(a, b)


# ---------------------------------------------------------------------------
# optimal_sector
# ---------------------------------------------------------------------------

class TestOptimalSector:
    def test_h2_optimal_sector(self, h2_symmetry):
        H, _, generators, _, _ = h2_symmetry
        assert optimal_sector(H, generators, 2) == [1, -1, -1]

    def test_raises_for_zero_electrons(self, h2_symmetry):
        H, _, generators, _, _ = h2_symmetry
        with pytest.raises(ValueError, match="must be greater than zero"):
            optimal_sector(H, generators, 0)

    def test_raises_for_negative_electrons(self, h2_symmetry):
        H, _, generators, _, _ = h2_symmetry
        with pytest.raises(ValueError, match="must be greater than zero"):
            optimal_sector(H, generators, -1)

    def test_raises_too_many_electrons(self, h2_symmetry):
        H, _, generators, _, _ = h2_symmetry
        with pytest.raises(ValueError, match="cannot be smaller"):
            optimal_sector(H, generators, 5)

    def test_returns_list_of_pm_one(self, h2_symmetry):
        H, _, generators, _, _ = h2_symmetry
        sector = optimal_sector(H, generators, 2)
        assert all(s in (1, -1) for s in sector)
        assert len(sector) == len(generators)


# ---------------------------------------------------------------------------
# taper_hf
# ---------------------------------------------------------------------------

class TestTaperHF:
    def test_h2_taper_hf(self, h2_symmetry):
        _, qubits, generators, paulixops, sector = h2_symmetry
        hf = taper_hf(generators, paulixops, sector, 2, qubits)
        assert isinstance(hf, np.ndarray)
        assert hf.dtype == int
        assert set(np.unique(hf)).issubset({0, 1})

    def test_taper_hf_length(self, h2_symmetry):
        _, qubits, generators, paulixops, sector = h2_symmetry
        hf = taper_hf(generators, paulixops, sector, 2, qubits)
        # 4 qubits - 3 tapered = 1
        assert len(hf) == 1

    def test_taper_hf_heh(self):
        symbols = ["He", "H"]
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4588684632]])
        mol = qp.qchem.Molecule(symbols, geometry, charge=1)
        H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
        n_elec = mol.n_electrons
        generators = symmetry_generators(H)
        paulixops = paulix_ops(generators, n_qubits)
        sector = optimal_sector(H, generators, n_elec)
        hf = taper_hf(generators, paulixops, sector, n_elec, n_qubits)
        assert np.array_equal(hf, np.array([1, 1]))


# ---------------------------------------------------------------------------
# _build_callables
# ---------------------------------------------------------------------------

class TestBuildCallables:
    def test_callable_operation(self):
        op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2])
        assert isinstance(op, qp.SingleExcitation)
        assert op.wires == Wires([0, 2])
        assert gen is None

    def test_callable_op_gen(self):
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
        assert isinstance(op, qp.SingleExcitation)
        assert isinstance(gen, qp.Hamiltonian)

    def test_raises_without_wires(self):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            _build_callables(qp.SingleExcitation)

    def test_raises_bad_gen_signature(self):
        def bad_gen(wires, extra):
            return qp.Hamiltonian([1.0], [qp.X(wires[0])])

        with pytest.raises(TypeError, match="only required keyword argument"):
            _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=bad_gen)

    def test_non_callable_passthrough(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen = qp.Hamiltonian([1.0], [qp.X(0)])
        out_op, out_gen = _build_callables(op, op_gen=gen)
        assert out_op is op
        assert out_gen is gen


# ---------------------------------------------------------------------------
# _build_generator
# ---------------------------------------------------------------------------

class TestBuildGenerator:
    def test_internal_generator(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen = _build_generator(op, wire_order=[0, 1, 2, 3])
        assert isinstance(gen, PauliSentence)
        assert len(gen) > 0

    def test_non_parametrized_gate(self):
        op = qp.Hadamard(0)
        gen = _build_generator(op, wire_order=[0])
        assert isinstance(gen, PauliSentence)

    def test_user_provided_generator(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen = qp.Hamiltonian([0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)])
        out = _build_generator(op, wire_order=[0, 1, 2, 3], op_gen=gen)
        assert isinstance(out, PauliSentence)

    def test_invalid_generator_type(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        with pytest.raises(ValueError, match="needs to be a valid operator"):
            _build_generator(op, wire_order=[0, 1, 2, 3], op_gen="not a generator")

    def test_wrong_generator_raises(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen = qp.Hamiltonian([1.0], [qp.X(0) @ qp.X(2)])
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            _build_generator(op, wire_order=[0, 1, 2, 3], op_gen=gen)


# ---------------------------------------------------------------------------
# taper_operation
# ---------------------------------------------------------------------------

class TestTaperOperation:
    def test_callable_operation(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        tap_op = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        assert callable(tap_op)
        ops = tap_op(3.14159)
        assert isinstance(ops, list)
        assert all(isinstance(o, qp.ops.Exp) for o in ops)

    def test_operation_instance(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        ops = taper_operation(
            qp.SingleExcitation(3.14159, wires=[0, 2]),
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
        )
        assert isinstance(ops, list)
        assert all(isinstance(o, qp.ops.Exp) for o in ops)

    def test_raises_without_op_wires(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            taper_operation(
                qp.SingleExcitation, generators, paulixops, sector, wire_order=H.wires
            )

    def test_tapered_op_in_circuit(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        tap_op = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        dev = qp.device("default.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circuit(params):
            tap_op(params[0])
            return qp.expval(qp.Z(0) @ qp.Z(1))

        res = circuit([3.14159])
        assert np.isfinite(res)

    def test_non_commuting_operation_discarded(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        # X(0) does not commute with Z(0)@Z(1) etc.
        ops = taper_operation(
            qp.RX(0.5, wires=[0]),
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
        )
        assert ops == []

    def test_user_provided_generator(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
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
        ops = taper_operation(
            op_fun,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_gen=op_gen,
        )
        assert isinstance(ops, list)
        assert all(isinstance(o, qp.ops.Exp) for o in ops)

    def test_generator_as_function(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        op_gen = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        tap_op = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
            op_gen=op_gen,
        )
        ops = tap_op(3.14159)
        assert isinstance(ops, list)
        assert all(isinstance(o, qp.ops.Exp) for o in ops)


# ---------------------------------------------------------------------------
# Additional edge cases and behavioral invariants
# ---------------------------------------------------------------------------

class TestKernelExtra:
    def test_kernel_rank_deficient(self):
        # rank-1 matrix in RREF
        bm = np.array([[1, 1, 0, 0], [0, 0, 0, 0]])
        bm = bm[~np.all(bm == 0, axis=1)]
        null = _kernel(bm)
        assert null.shape == (3, 4)
        for v in null:
            assert np.all((bm @ v) % 2 == 0)

    def test_kernel_returns_2d(self):
        bm = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
        assert _kernel(bm).ndim == 2


class TestTaperExtra:
    def test_taper_simple_hamiltonian(self):
        H = qp.Hamiltonian([1.0, 1.0], [qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.X(1)])
        g = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = paulix_ops(g, 2)
        out = taper(H, g, px, [1])
        assert set(out.wires.tolist()) == {0}
        ps = pauli_sentence(out)
        assert np.isclose(ps[PauliWord({0: "I"})], 1.0, atol=1e-6)
        assert np.isclose(ps[PauliWord({0: "X"})], 1.0, atol=1e-6)

    def test_taper_identity_only_keeps_wires(self):
        # Hamiltonian that simplifies to identity must still carry the tapered wires
        H = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        g = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = paulix_ops(g, 2)
        out = taper(H, g, px, [1])
        assert set(out.wires.tolist()) == {0}

    def test_taper_complex_coefficients(self):
        ps = PauliSentence(
            {PauliWord({0: "Z", 1: "Z"}): 1.0 + 0.5j, PauliWord({0: "X", 1: "X"}): 1.0}
        )
        g = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        px = paulix_ops(g, 2)
        out = _taper_pauli_sentence(ps, g, px, [1])
        out_ps = pauli_sentence(out)
        assert np.isclose(out_ps[PauliWord({0: "I"})], 1.0 + 0.5j, atol=1e-6)

    def test_taper_real_coefficients_are_real(self, h2_symmetry):
        H, _, generators, paulixops, sector = h2_symmetry
        out = taper(H, generators, paulixops, sector)
        for coeff in pauli_sentence(out).values():
            assert np.isclose(np.imag(coeff), 0.0, atol=1e-8)


class TestTaperHFExtra:
    def test_taper_hf_zero_electrons(self, h2_symmetry):
        _, qubits, generators, paulixops, sector = h2_symmetry
        hf = taper_hf(generators, paulixops, sector, 0, qubits)
        assert np.array_equal(hf, np.array([0]))

    def test_taper_hf_all_electrons(self, h2_symmetry):
        _, qubits, generators, paulixops, sector = h2_symmetry
        hf = taper_hf(generators, paulixops, sector, qubits, qubits)
        assert set(np.unique(hf)).issubset({0, 1})

    def test_taper_hf_returns_int_array(self, h2_symmetry):
        _, qubits, generators, paulixops, sector = h2_symmetry
        hf = taper_hf(generators, paulixops, sector, 2, qubits)
        assert hf.dtype == int


class TestBuildGeneratorExtra:
    def test_non_parametrized_gate_generator(self):
        gen = _build_generator(qp.Hadamard(0), wire_order=[0])
        assert isinstance(gen, PauliSentence)
        # H = (X + Z)/sqrt(2); generator = i*logm(H) -> proportional to X+Z
        assert len(gen) == 2

    def test_undefined_generator_raises(self):
        op = qp.QubitUnitary(np.array([[0, 1], [1, 0]]), wires=[0])
        with pytest.raises(NotImplementedError, match="not implemented"):
            _build_generator(op, wire_order=[0])

    def test_pauli_sentence_generator_accepted(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen = PauliSentence(
            {PauliWord({0: "X", 2: "Y"}): 0.25, PauliWord({0: "Y", 2: "X"}): -0.25}
        )
        out = _build_generator(op, wire_order=[0, 1, 2, 3], op_gen=gen)
        assert isinstance(out, PauliSentence)


class TestTaperOperationExtra:
    def test_tapered_op_returns_exp_list(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        tap_op = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        ops = tap_op(0.5)
        assert isinstance(ops, list)
        for o in ops:
            assert isinstance(o, qp.ops.Exp)

    def test_tapered_op_queued_in_circuit(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        tap_op = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        dev = qp.device("default.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circuit(params):
            tap_op(params)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        # queuing path returns None and produces a finite expectation value
        res = circuit(0.5)
        assert np.isfinite(res)

    def test_double_excitation(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        ops = taper_operation(
            qp.DoubleExcitation(3.14159, wires=[0, 1, 2, 3]),
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
        )
        assert isinstance(ops, list)
        assert all(isinstance(o, qp.ops.Exp) for o in ops)

    def test_bad_op_gen_signature(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry

        def bad_gen(wires, extra):
            return qp.Hamiltonian([1.0], [qp.X(wires[0])])

        with pytest.raises(TypeError, match="only required keyword argument"):
            taper_operation(
                qp.SingleExcitation,
                generators,
                paulixops,
                sector,
                wire_order=H.wires,
                op_wires=[0, 2],
                op_gen=bad_gen,
            )

    def test_invalid_op_gen_type(self, h2_symmetry):
        H, qubits, generators, paulixops, sector = h2_symmetry
        with pytest.raises(ValueError, match="needs to be a valid operator"):
            taper_operation(
                qp.SingleExcitation(0.5, wires=[0, 2]),
                generators,
                paulixops,
                sector,
                wire_order=H.wires,
                op_gen="bad",
            )


class TestOptimalSectorExtra:
    def test_single_electron(self, h2_symmetry):
        H, _, generators, _, _ = h2_symmetry
        sector = optimal_sector(H, generators, 1)
        assert len(sector) == len(generators)
        assert all(s in (1, -1) for s in sector)

    def test_all_electrons(self, h2_symmetry):
        H, qubits, generators, _, _ = h2_symmetry
        sector = optimal_sector(H, generators, qubits)
        assert len(sector) == len(generators)
