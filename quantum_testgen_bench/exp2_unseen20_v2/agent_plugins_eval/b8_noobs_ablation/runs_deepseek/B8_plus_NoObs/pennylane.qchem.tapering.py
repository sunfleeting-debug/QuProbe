# === Segment 0 ===
"""Deterministic pytest suite for ``pennylane.qchem.tapering``.

Tests import exclusively from the installed package
``pennylane.qchem.tapering`` and never from the read-only source copy.
"""

import functools

import numpy as np
import pytest

import pennylane as qp
from pennylane.qchem import tapering
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def h2_hamiltonian():
    """Small, deterministic H2 Hamiltonian and its number of qubits."""
    symbols = ["H", "H"]
    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    H, qubits = qp.qchem.molecular_hamiltonian(symbols, coordinates)
    return H, qubits


@pytest.fixture(scope="module")
def h2_symmetry(h2_hamiltonian):
    """Generators, Pauli-X ops and optimal sector for the H2 fixture."""
    H, qubits = h2_hamiltonian
    generators = tapering.symmetry_generators(H)
    paulixops = tapering.paulix_ops(generators, qubits)
    sector = tapering.optimal_sector(H, generators, 2)
    return generators, paulixops, sector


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
        result = tapering._kernel(binary_matrix)
        assert np.array_equal(result, expected)

    def test_kernel_vectors_annihilate_matrix(self):
        # ``_kernel`` expects a reduced-row-echelon matrix, so feed it one.
        rng = np.random.default_rng(1234)
        raw = rng.integers(0, 2, size=(3, 6))
        rref = tapering.binary_finite_reduced_row_echelon(raw)
        rref = rref[~np.all(rref == 0, axis=1)]
        kernel = tapering._kernel(rref)
        # Every kernel vector v must satisfy M v = 0 mod 2.
        product = (rref @ kernel.T) % 2
        assert np.all(product == 0)

    def test_kernel_shape_and_dtype(self):
        binary_matrix = np.array([[1, 0, 1, 0], [0, 1, 1, 1]])
        kernel = tapering._kernel(binary_matrix)
        assert kernel.dtype == int
        assert kernel.shape[1] == 4

    def test_identity_kernel_is_trivial(self):
        identity = np.eye(3, dtype=int)
        kernel = tapering._kernel(identity)
        # Identity has no non-pivot columns -> empty nullspace.
        assert kernel.shape == (0, 3)

    def test_zero_matrix_kernel_spans_free_columns(self):
        zero = np.zeros((2, 4), dtype=int)
        kernel = tapering._kernel(zero)
        # First free column collapses to a pivot; remaining three columns are free.
        assert kernel.shape == (3, 4)
        # Zero matrix annihilates every kernel vector trivially.
        assert np.all((zero @ kernel.T) % 2 == 0)


# ---------------------------------------------------------------------------
# symmetry_generators
# ---------------------------------------------------------------------------


class TestSymmetryGenerators:
    def test_h2_generators(self, h2_hamiltonian):
        H, qubits = h2_hamiltonian
        generators = tapering.symmetry_generators(H)
        expected = [
            qp.Z(0) @ qp.Z(1),
            qp.Z(0) @ qp.Z(2),
            qp.Z(0) @ qp.Z(3),
        ]
        assert len(generators) == len(expected)
        for gen, exp in zip(generators, expected):
            assert qp.equal(gen, exp)

    def test_generators_commute_with_hamiltonian(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        generators = tapering.symmetry_generators(H)
        ps_h = pauli_sentence(H)
        for gen in generators:
            ps_gen = pauli_sentence(gen)
            commutator = ps_h.commutator(ps_gen)
            commutator.simplify()
            assert commutator == PauliSentence({})

    def test_return_type_is_operator_list(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        generators = tapering.symmetry_generators(H)
        assert isinstance(generators, list)
        for gen in generators:
            assert isinstance(gen, qp.operation.Operator)

    def test_generators_are_pauli_z_strings(self, h2_hamiltonian):
        H, _ = h2_hamiltonian
        generators = tapering.symmetry_generators(H)
        for gen in generators:
            for op in gen.pauli_rep.keys():
                for pauli in op.values():
                    assert pauli in ("I", "Z")

    def test_ising_hamiltonian_single_qubit(self):
        # A single-qubit Z Hamiltonian has a one-wire symmetry generator set.
        H = qp.Hamiltonian([1.0], [qp.Z(0)])
        generators = tapering.symmetry_generators(H)
        assert isinstance(generators, list)


# ---------------------------------------------------------------------------
# paulix_ops
# ---------------------------------------------------------------------------


class TestPaulixOps:
    def test_h2_paulix_ops(self, h2_symmetry):
        generators, paulixops, _ = h2_symmetry
        expected = [qp.X(1), qp.X(2), qp.X(3)]
        assert len(paulixops) == len(expected)
        for op, exp in zip(paulixops, expected):
            assert qp.equal(op, exp)

    def test_paulix_anticommutes_with_own_generator(self, h2_symmetry):
        generators, paulixops, _ = h2_symmetry
        for gen, px in zip(generators, paulixops):
            ps_gen = pauli_sentence(gen)
            ps_px = pauli_sentence(px)
            commutator = ps_gen.commutator(ps_px)
            commutator.simplify()
            assert commutator != PauliSentence({})

    def test_paulix_commutes_with_other_generators(self, h2_symmetry):
        generators, paulixops, _ = h2_symmetry
        for i, px in enumerate(paulixops):
            ps_px = pauli_sentence(px)
            for j, gen in enumerate(generators):
                if i == j:
                    continue
                ps_gen = pauli_sentence(gen)
                commutator = ps_gen.commutator(ps_px)
                commutator.simplify()
                assert commutator == PauliSentence({})

    def test_return_type(self, h2_symmetry):
        _, paulixops, _ = h2_symmetry
        for op in paulixops:
            assert isinstance(op, qp.X)

    def test_docstring_generators(self):
        generators = [
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]),
            qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(3)]),
        ]
        paulixops = tapering.paulix_ops(generators, 4)
        assert paulixops == [qp.X(1), qp.X(2), qp.X(3)]


# ---------------------------------------------------------------------------
# clifford
# ---------------------------------------------------------------------------


class TestClifford:
    def test_docstring_example(self):
        t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZZII")])
        t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIZI")])
        t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word("ZIIZ")])
        generators = [t1, t2, t3]
        paulixops = [qp.X(1), qp.X(2), qp.X(3)]
        u = tapering.clifford(generators, paulixops)
        ps_u = pauli_sentence(u)
        # 8 terms each with coefficient 1/sqrt(8)
        assert len(ps_u) == 8
        expected_coeff = 1 / 2**0.5 * 1 / 2**0.5 * 1 / 2**0.5
        for coeff in ps_u.values():
            assert np.isclose(coeff, expected_coeff)

    def test_clifford_is_unitary(self, h2_symmetry):
        generators, paulixops, _ = h2_symmetry
        u = tapering.clifford(generators, paulixops)
        mat = qp.matrix(u, wire_order=list(range(4)))
        assert qp.math.allclose(mat @ mat.conj().T, np.eye(16), atol=1e-8)

    def test_clifford_return_type(self, h2_symmetry):
        generators, paulixops, _ = h2_symmetry
        u = tapering.clifford(generators, paulixops)
        assert isinstance(u, qp.operation.Operator)

    def test_single_generator(self):
        t1 = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
        u = tapering.clifford([t1], [qp.X(1)])
        ps_u = pauli_sentence(u)
        assert len(ps_u) == 2
        for coeff in ps_u.values():
            assert np.isclose(coeff, 1 / 2**0.5)


# ---------------------------------------------------------------------------
# _split_pauli_sentence
# ---------------------------------------------------------------------------


class TestSplitPauliSentence:
    def test_no_split_needed(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0, PauliWord({1: "Z"}): 2.0})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=10))
        assert len(chunks) == 1
        assert chunks[0] == ps

    def test_splits_into_equal_chunks(self):
        ps = PauliSentence({PauliWord({i: "X"}): float(i) for i in range(6)})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
        assert len(chunks) == 3
        for chunk in chunks:
            assert len(chunk) == 2
        # Concatenating the chunks reproduces the original sentence.
        merged = functools.reduce(lambda a, b: a + b, chunks)
        assert merged == ps

    def test_splits_with_remainder(self):
        ps = PauliSentence({PauliWord({i: "Y"}): float(i) for i in range(5)})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
        assert len(chunks) == 3
        assert [len(c) for c in chunks] == [2, 2, 1]

    def test_default_max_size(self):
        ps = PauliSentence({PauliWord({0: "X"}): 1.0})
        chunks = list(tapering._split_pauli_sentence(ps))
        assert len(chunks) == 1


# ---------------------------------------------------------------------------
# optimal_sector
# ---------------------------------------------------------------------------


class TestOptimalSector:
    def test_h2_optimal_sector(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, _, _ = h2_symmetry
        sector = tapering.optimal_sector(H, generators, 2)
        assert sector == [1, -1, -1]

    def test_sector_entries_are_pm_one(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, _, _ = h2_symmetry
        sector = tapering.optimal_sector(H, generators, 2)
        assert all(s in (1, -1) for s in sector)

    def test_raises_when_active_electrons_less_than_one(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, _, _ = h2_symmetry
        with pytest.raises(ValueError, match="number of active electrons must be greater than zero"):
            tapering.optimal_sector(H, generators, 0)

    def test_raises_when_orbitals_smaller_than_electrons(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, _, _ = h2_symmetry
        with pytest.raises(ValueError, match="cannot be smaller than number of active electrons"):
            tapering.optimal_sector(H, generators, 100)

    def test_optimal_sector_hf_energy_matches(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        H_tapered = tapering.taper(H, generators, paulixops, sector)
        tapered_hf = tapering.taper_hf(generators, paulixops, sector, 2, qubits)
        full_hf = np.where(np.arange(qubits) < 2, 1, 0)
        n = qubits - len(sector)

        dev_full = qp.device("default.qubit", wires=qubits)
        dev_tap = qp.device("default.qubit", wires=n)

        @qp.qnode(dev_full)
        def full_circuit():
            qp.BasisState(full_hf, wires=range(qubits))
            return qp.expval(H)

        @qp.qnode(dev_tap)
        def tap_circuit():
            qp.BasisState(tapered_hf, wires=range(n))
            return qp.expval(H_tapered)

        assert np.isclose(full_circuit(), tap_circuit(), atol=1e-6)


# ---------------------------------------------------------------------------
# taper / _taper_pauli_sentence
# ---------------------------------------------------------------------------


class TestTaper:
    def test_taper_matches_docstring_style(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        H_tapered = tapering.taper(H, generators, paulixops, sector)
        # tapered Hamiltonian acts on qubits - len(sector) wires
        assert len(H_tapered.wires) == qubits - len(sector)

    def test_taper_preserves_ground_state_energy(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        H_tapered = tapering.taper(H, generators, paulixops, sector)

        e_full = np.linalg.eigvalsh(qp.matrix(H, wire_order=list(range(qubits))))[0]
        n = qubits - len(sector)
        e_tap = np.linalg.eigvalsh(qp.matrix(H_tapered, wire_order=list(range(n))))[0]
        assert np.isclose(e_full, e_tap, atol=1e-6)

    def test_taper_return_type(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        H_tapered = tapering.taper(H, generators, paulixops, sector)
        assert isinstance(H_tapered, qp.operation.Operator)

    def test_taper_pauli_sentence_matches_taper(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        ps_h = pauli_sentence(H)
        direct = tapering.taper(H, generators, paulixops, sector)
        internal = tapering._taper_pauli_sentence(ps_h, generators, paulixops, sector)
        assert qp.equal(direct, internal)

    def test_taper_different_sectors_differ(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        H_a = tapering.taper(H, generators, paulixops, sector)
        H_b = tapering.taper(H, generators, paulixops, [1, 1, 1])
        assert not qp.equal(H_a, H_b)

    def test_taper_identity_hamiltonian(self, h2_symmetry):
        generators, paulixops, sector = h2_symmetry
        identity = qp.Identity(wires=range(4))
        H_tapered = tapering.taper(identity, generators, paulixops, sector)
        assert isinstance(H_tapered, qp.operation.Operator)


# ---------------------------------------------------------------------------
# taper_hf
# ---------------------------------------------------------------------------


class TestTaperHF:
    def test_taper_hf_h2(self, h2_symmetry, h2_hamiltonian):
        generators, paulixops, sector = h2_symmetry
        _, qubits = h2_hamiltonian
        hf = tapering.taper_hf(generators, paulixops, sector, 2, qubits)
        assert isinstance(hf, np.ndarray)
        assert hf.dtype == int
        assert np.array_equal(hf, np.array([1]))

    def test_taper_hf_length(self, h2_symmetry, h2_hamiltonian):
        generators, paulixops, sector = h2_symmetry
        _, qubits = h2_hamiltonian
        hf = tapering.taper_hf(generators, paulixops, sector, 2, qubits)
        assert len(hf) == qubits - len(sector)

    def test_taper_hf_entries_binary(self, h2_symmetry, h2_hamiltonian):
        generators, paulixops, sector = h2_symmetry
        _, qubits = h2_hamiltonian
        hf = tapering.taper_hf(generators, paulixops, sector, 2, qubits)
        assert set(np.unique(hf)).issubset({0, 1})


# ---------------------------------------------------------------------------
# _build_callables
# ---------------------------------------------------------------------------


class TestBuildCallables:
    def test_non_callable_passthrough(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        result_op, result_gen = tapering._build_callables(op)
        assert result_op is op
        assert result_gen is None

    def test_callable_operation_requires_op_wires(self):
        with pytest.raises(ValueError, match="op_wires"):
            tapering._build_callables(qp.SingleExcitation)

    def test_callable_op_gen_requires_op_wires(self):
        gen_fn = lambda wires: qp.Hamiltonian([1.0], [qp.X(wires[0]) @ qp.X(wires[1])])
        with pytest.raises(ValueError, match="op_wires"):
            tapering._build_callables(qp.SingleExcitation(0.5, wires=[0, 1]), op_gen=gen_fn)

    def test_callable_operation_instantiated(self):
        op, _ = tapering._build_callables(qp.SingleExcitation, op_wires=[0, 2])
        assert isinstance(op, qp.SingleExcitation)
        assert op.wires == qp.wires.Wires([0, 2])

    def test_callable_op_gen_instantiated(self):
        gen_fn = lambda wires: qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )
        op, gen = tapering._build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
        assert isinstance(gen, qp.operation.Operator)

    def test_callable_op_gen_bad_signature_raises_typeerror(self):
        def bad_gen(wires, extra):
            return qp.Hamiltonian([1.0], [qp.X(wires[0])])

        with pytest.raises(TypeError, match="only required keyword argument"):
            tapering._build_callables(
                qp.SingleExcitation(0.5, wires=[0, 1]), op_wires=[0, 1], op_gen=bad_gen
            )


# ---------------------------------------------------------------------------
# _build_generator
# ---------------------------------------------------------------------------


class TestBuildGenerator:
    def test_single_parameter_gate(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        gen = tapering._build_generator(op, wire_order=[0, 1, 2])
        assert isinstance(gen, PauliSentence)
        expected = PauliSentence(
            {PauliWord({0: "Y", 2: "X"}): -0.25, PauliWord({0: "X", 2: "Y"}): 0.25}
        )
        expected.simplify()
        gen.simplify()
        assert gen == expected

    def test_non_parametrized_gate(self):
        op = qp.Hadamard(wires=[0])
        gen = tapering._build_generator(op, wire_order=[0])
        assert isinstance(gen, PauliSentence)

    def test_gate_without_generator_raises_notimplemented(self):
        op = qp.QubitUnitary(np.eye(2), wires=[0])
        with pytest.raises(NotImplementedError, match="not implemented"):
            tapering._build_generator(op, wire_order=[0])

    def test_user_gen_not_operator_raises_valueerror(self):
        with pytest.raises(ValueError, match="valid operator"):
            tapering._build_generator(qp.SingleExcitation(0.5, wires=[0, 1]), [0, 1], op_gen=5)

    def test_user_gen_valid(self):
        op = qp.SingleExcitation(np.pi / 2, wires=[0, 1])
        # The exact generator of SingleExcitation is 0.25 (X0 Y1 - Y0 X1).
        gen = op.generator()
        result = tapering._build_generator(op, [0, 1], op_gen=gen)
        assert isinstance(result, PauliSentence)
        assert np.isclose(result[PauliWord({0: "X", 1: "Y"})], 0.25)

    def test_user_gen_incorrect_raises_valueerror(self):
        op = qp.SingleExcitation(np.pi / 2, wires=[0, 1])
        wrong_gen = qp.Hamiltonian([1.0], [qp.Z(0)])
        with pytest.raises(ValueError, match="correct generator"):
            tapering._build_generator(op, [0, 1], op_gen=wrong_gen)


# ---------------------------------------------------------------------------
# taper_operation
# ---------------------------------------------------------------------------


class TestTaperOperation:
    def test_returns_list_of_ops(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap_op = tapering.taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        ops = tap_op(3.14159)
        assert isinstance(ops, list)
        assert all(isinstance(op, qp.ops.Exp) for op in ops)

    def test_commuting_operation_kept(self, h2_hamiltonian, h2_symmetry):
        # RZ(0) has generator proportional to Z(0), which commutes with every
        # Z-string symmetry, so the tapered generator survives.
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap_op = tapering.taper_operation(
            qp.RZ,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0],
        )
        ops = tap_op(0.7)
        assert len(ops) == 1
        assert isinstance(ops[0], qp.ops.Exp)

    def test_non_commuting_operation_discarded(self, h2_hamiltonian, h2_symmetry):
        # SingleExcitation generator contains X(0), which anticommutes with the
        # Z(0) in every symmetry generator, so the tapered generator is discarded.
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap_op = tapering.taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        assert tap_op(3.14159) == []

    def test_callable_op_returns_callable(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap_op = tapering.taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0, 2],
        )
        assert callable(tap_op)

    def test_circuit_use(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap_op = tapering.taper_operation(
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

        val = circuit([3.14159])
        assert np.isfinite(val)

    def test_op_gen_provided(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        op_fun = qp.QubitUnitary(
            np.array(
                [
                    [0.0, 0.0, 0.0, -1j],
                    [0.0, 0.0, -1j, 0.0],
                    [0.0, -1j, 0.0, 0.0],
                    [-1j, 0.0, 0.0, 0.0],
                ]
            ),
            wires=[0, 2],
        )
        op_gen = qp.Hamiltonian([-0.5 * np.pi], [qp.X(0) @ qp.X(2)])
        result = tapering.taper_operation(
            op_fun, generators, paulixops, sector, wire_order=H.wires, op_gen=op_gen
        )
        assert isinstance(result, list)



# ---------------------------------------------------------------------------
# module-level constants
# ---------------------------------------------------------------------------


class TestModuleConstants:
    def test_splitting_size(self):
        assert tapering.PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000


# ---------------------------------------------------------------------------
# Additional edge-case / integration coverage
# ---------------------------------------------------------------------------


class TestTaperEdgeCases:
    def test_taper_identity_keeps_all_wires(self, h2_symmetry, h2_hamiltonian):
        generators, paulixops, sector = h2_symmetry
        _, qubits = h2_hamiltonian
        identity = qp.Identity(wires=range(qubits))
        tapered = tapering.taper(identity, generators, paulixops, sector)
        # Tapering a trivial operator must preserve the tapered wire ordering.
        assert tapered.wires.toset() == set(range(qubits - len(sector)))

    def test_taper_scaled_hamiltonian_scales_result(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        base = tapering.taper(H, generators, paulixops, sector)
        scaled = tapering.taper(2.0 * H, generators, paulixops, sector)
        n = len(base.wires)
        mats = qp.matrix(scaled, wire_order=list(range(n))) - 2.0 * qp.matrix(
            base, wire_order=list(range(n))
        )
        assert qp.math.allclose(mats, np.zeros_like(mats), atol=1e-8)

    def test_taper_pauli_sentence_with_identity_ps(self, h2_symmetry):
        generators, paulixops, sector = h2_symmetry
        ps = PauliSentence({PauliWord({0: "I"}): 1.0})
        out = tapering._taper_pauli_sentence(ps, generators, paulixops, sector)
        assert isinstance(out, qp.operation.Operator)


class TestTaperOperationEdgeCases:
    def test_invalid_op_gen_type_raises(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        with pytest.raises(ValueError, match="valid operator"):
            tapering.taper_operation(
                qp.RZ(0.3, wires=[0]),
                generators,
                paulixops,
                sector,
                wire_order=H.wires,
                op_gen=3.0,
            )

    def test_op_gen_as_arithmetic_operator(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        res = tapering.taper_operation(
            qp.RZ(0.3, wires=[0]),
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_gen=-0.5 * qp.Z(0),
        )
        assert len(res) == 1
        assert isinstance(res[0], qp.ops.Exp)

    def test_op_gen_as_pauli_sentence(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        gen_ps = PauliSentence({PauliWord({0: "Z"}): -0.5})
        res = tapering.taper_operation(
            qp.RZ,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0],
            op_gen=gen_ps,
        )
        assert len(res(0.3)) == 1

    def test_callable_op_gen(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        gen_fn = lambda wires: -0.5 * qp.Z(wires[0])
        tap = tapering.taper_operation(
            qp.RZ,
            generators,
            paulixops,
            sector,
            wire_order=H.wires,
            op_wires=[0],
            op_gen=gen_fn,
        )
        ops = tap(0.3)
        assert len(ops) == 1
        assert isinstance(ops[0], qp.ops.Exp)

    def test_callable_without_op_wires_raises(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        with pytest.raises(ValueError, match="op_wires"):
            tapering.taper_operation(
                qp.RZ, generators, paulixops, sector, wire_order=H.wires
            )

    def test_parameter_scaling_in_tapered_op(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap = tapering.taper_operation(
            qp.RZ, generators, paulixops, sector, wire_order=H.wires, op_wires=[0]
        )
        op_small = tap(0.1)[0]
        op_big = tap(1.0)[0]
        # Exp parameters scale linearly with the variational parameter.
        assert np.isclose(op_big.parameters[0], 10 * op_small.parameters[0])

    def test_recording_path_queues_ops(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, paulixops, sector = h2_symmetry
        tap = tapering.taper_operation(
            qp.RZ, generators, paulixops, sector, wire_order=H.wires, op_wires=[0]
        )
        with qp.queuing.QueuingManager.stop_recording():
            pass
        dev = qp.device("default.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circuit():
            tap(0.3)
            return qp.expval(qp.Z(0))

        assert np.isfinite(circuit())


class TestPaulixOpsEdgeCases:
    def test_no_anticommuting_column_returns_fewer_ops(self):
        # A purely-Z generator on wire 0 with num_qubits=1: the X column picks the
        # single wire, but requesting it against itself yields one op.
        generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])]
        paulixops = tapering.paulix_ops(generators, 2)
        assert len(paulixops) == 1
        assert paulixops[0] in (qp.X(0), qp.X(1))

    def test_returns_single_qubit_x_ops(self, h2_symmetry):
        _, paulixops, _ = h2_symmetry
        for op in paulixops:
            assert len(op.wires) == 1


class TestSymmetryGeneratorsInvariants:
    def test_generator_count(self, h2_hamiltonian):
        H, qubits = h2_hamiltonian
        generators = tapering.symmetry_generators(H)
        # H2 has 4 qubits and 3 independent Z2 symmetries.
        assert len(generators) == 3

    def test_generators_are_independent(self, h2_hamiltonian):
        H, qubits = h2_hamiltonian
        generators = tapering.symmetry_generators(H)
        binary = tapering._binary_matrix_from_pws(
            [pw for g in generators for pw in pauli_sentence(g)], qubits
        )
        # Rank equals the number of generators -> linearly independent symmetry set.
        rank = np.linalg.matrix_rank(binary % 2)
        assert rank == len(generators)


class TestBuildGeneratorMore:
    def test_non_parametrized_non_clifford_gate(self):
        op = qp.S(wires=[0])
        gen = tapering._build_generator(op, wire_order=[0])
        assert isinstance(gen, PauliSentence)

    def test_op_gen_pauli_sentence_accepted(self):
        op = qp.RZ(0.5, wires=[0])
        gen = PauliSentence({PauliWord({0: "Z"}): -0.5})
        result = tapering._build_generator(op, [0], op_gen=gen)
        assert isinstance(result, PauliSentence)

    def test_two_qubit_parametrized_gate_generator(self):
        op = qp.IsingXX(0.5, wires=[0, 1])
        gen = tapering._build_generator(op, wire_order=[0, 1])
        assert isinstance(gen, PauliSentence)
        assert np.isclose(gen[PauliWord({0: "X", 1: "X"})], -0.5)


class TestBoundaryConditions:
    def test_optimal_sector_electrons_equal_orbitals(self, h2_hamiltonian, h2_symmetry):
        H, qubits = h2_hamiltonian
        generators, _, _ = h2_symmetry
        # Boundary: electrons == number of orbitals must NOT raise.
        sector = tapering.optimal_sector(H, generators, qubits)
        assert all(s in (1, -1) for s in sector)

    def test_taper_hf_zero_electrons(self, h2_symmetry, h2_hamiltonian):
        generators, paulixops, sector = h2_symmetry
        _, qubits = h2_hamiltonian
        hf = tapering.taper_hf(generators, paulixops, sector, 0, qubits)
        assert isinstance(hf, np.ndarray)
        assert set(np.unique(hf)).issubset({0, 1})

    def test_negative_electrons_raises(self, h2_hamiltonian, h2_symmetry):
        H, _ = h2_hamiltonian
        generators, _, _ = h2_symmetry
        with pytest.raises(ValueError):
            tapering.optimal_sector(H, generators, -1)

    def test_build_callables_does_not_validate_gen(self):
        # _build_callables only handles callables; it must not raise for a bad gen.
        op = qp.SingleExcitation(0.5, wires=[0, 1])
        result_op, result_gen = tapering._build_callables(op, op_gen=object())
        assert result_op is op
        assert result_gen is not None

    def test_split_pauli_sentence_empty(self):
        ps = PauliSentence({})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=5))
        assert chunks == []

# === Segment 1 ===
import functools
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence

def _binary_matrix_from_pws(pws, num_qubits):
    """Reference binary matrix builder: rows = [x bits | z bits]."""
    mat = np.zeros((len(pws), 2 * num_qubits), dtype=int)
    for i, pw in enumerate(pws):
        for w in range(num_qubits):
            p = pw[w] if w in pw else 'I'
            if p in ('X', 'Y'):
                mat[i, w] = 1
            if p in ('Z', 'Y'):
                mat[i, num_qubits + w] = 1
    return mat

def _gf2_kernel_reference(mat):
    """Brute-force kernel over GF(2) for small matrices."""
    n_rows, n_cols = mat.shape
    ker = []
    for bits in range(1 << n_cols):
        vec = np.array([bits >> k & 1 for k in range(n_cols)], dtype=int)
        if np.all(mat @ vec % 2 == 0):
            ker.append(vec)
    return np.array(ker, dtype=int)

def _commutes_pauli(pw1, pw2):
    """Symplectic commutation of two PauliWords (same wire support)."""
    wires = set(pw1.keys()) | set(pw2.keys())
    parity = 0
    for w in wires:
        a = pw1.get(w, 'I')
        b = pw2.get(w, 'I')
        if a != 'I' and b != 'I' and (a != b):
            parity ^= 1
    return parity == 0

def test_qsc_noobs_r1_kernel_identity_matrix_s1_1():
    mat = np.eye(4, dtype=int)
    ker = tapering._kernel(mat)
    assert ker.shape == (0, 4)

def test_qsc_noobs_r1_symmetry_generators_commute_with_hamiltonian_s1_2():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    assert len(gens) >= 1
    ps_h = pauli_sentence(H)
    for g in gens:
        ps_g = pauli_sentence(g)
        comm = ps_h.commutator(ps_g)
        comm.simplify()
        assert comm == PauliSentence({})

def test_qsc_noobs_r1_symmetry_generators_returns_pauli_operators_s1_3():
    H = qp.Hamiltonian([1.0, 0.4], [qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.X(1)])
    gens = tapering.symmetry_generators(H)
    for g in gens:
        ps = pauli_sentence(g)
        assert len(ps) == 1
        (pw, coeff), = ps.items()
        assert np.isclose(coeff, 1.0)

def test_qsc_noobs_r1_paulix_ops_anticommute_with_generators_s1_4():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, num_qubits=2)
    assert len(xops) == len(gens)
    for xop, gen in zip(xops, gens):
        ps_x = pauli_sentence(xop)
        ps_g = pauli_sentence(gen)
        comm = ps_x.commutator(ps_g)
        comm.simplify()
        assert comm != PauliSentence({})
        (pw_x, _), = ps_x.items()
        (pw_g, _), = ps_g.items()
        assert not _commutes_pauli(pw_x, pw_g)

def test_qsc_noobs_r1_paulix_ops_are_single_qubit_x_s1_5():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, num_qubits=2)
    for xop in xops:
        assert isinstance(xop, qp.X)
        assert len(xop.wires) == 1

def test_qsc_noobs_r1_clifford_is_unitary_and_conjugates_generators_s1_6():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, num_qubits=2)
    U = tapering.clifford(gens, xops)
    mat = qp.matrix(U, wire_order=[0, 1])
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-07)
    for xop, gen in zip(xops, gens):
        g_mat = qp.matrix(gen, wire_order=[0, 1])
        x_mat = qp.matrix(xop, wire_order=[0, 1])
        conj = mat @ g_mat @ mat.conj().T
        assert np.allclose(conj, x_mat, atol=1e-07) or np.allclose(conj, -x_mat, atol=1e-07)

def test_qsc_noobs_r1_split_pauli_sentence_preserves_content_s1_7():
    ps = PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 0.5 + 0.3j, PauliWord({0: 'Y'}): -1.2, PauliWord({1: 'Z'}): 0.7, PauliWord({0: 'I', 1: 'I'}): 2.0, PauliWord({0: 'X', 1: 'X'}): 0.1j})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    merged = PauliSentence()
    for c in chunks:
        assert len(c) <= 2
        merged += c
    assert merged == ps

def test_qsc_noobs_r1_split_pauli_sentence_single_chunk_s1_8():
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=100))
    assert len(chunks) == 1
    assert chunks[0] == ps

def test_qsc_noobs_r1_taper_pauli_sentence_complex_coeffs_s1_9():
    ps = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0 + 0.5j, PauliWord({0: 'Z'}): 0.3 - 0.2j})
    gens = [qp.X(0) @ qp.X(1)]
    xops = [qp.X(0)]
    H_tap = tapering._taper_pauli_sentence(ps, gens, xops, [1])
    ps_tap = pauli_sentence(H_tap)
    assert any((np.abs(np.imag(c)) > 1e-06 for c in ps_tap.values()))

def test_qsc_noobs_r1_optimal_sector_returns_pm_one_s1_10():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    sector = tapering.optimal_sector(H, gens, active_electrons=1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (1, -1)

def test_qsc_noobs_r1_optimal_sector_parity_matches_hf_s1_11():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    sector = tapering.optimal_sector(H, gens, active_electrons=1)
    for g, s in zip(gens, sector):
        ps_g = pauli_sentence(g)
        (pw, _), = ps_g.items()
        hf = np.array([1, 0])
        symm = np.array([1 if w in pw else 0 for w in range(2)])
        expected = -1 if np.logical_xor.reduce(np.logical_and(symm, hf)) else 1
        assert s == expected

def test_qsc_noobs_r1_optimal_sector_invalid_electrons_s1_12():
    H = qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        tapering.optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        tapering.optimal_sector(H, gens, active_electrons=5)

def test_qsc_noobs_r1_build_callables_raises_without_wires_s1_13():
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        tapering._build_callables(qp.RX, op_wires=None)

def test_qsc_noobs_r1_build_callables_instantiates_operation_s1_14():
    op, gen = tapering._build_callables(qp.RX, op_wires=[0])
    assert isinstance(op, qp.RX)
    assert np.isclose(op.parameters[0], 1.0)
    assert gen is None

def test_qsc_noobs_r1_build_callables_op_gen_bad_signature_s1_15():

    def bad_gen(x):
        return qp.X(x)
    with pytest.raises(TypeError, match='wires'):
        tapering._build_callables(qp.RX, op_wires=[0], op_gen=bad_gen)

def test_qsc_noobs_r1_build_callables_op_gen_ok_s1_16():

    def good_gen(wires):
        return qp.X(wires[0])
    op, gen = tapering._build_callables(qp.RX, op_wires=[0], op_gen=good_gen)
    assert isinstance(op, qp.RX)
    assert isinstance(gen, qp.X)

def test_qsc_noobs_r1_build_generator_rx_s1_17():
    op = qp.RX(0.7, wires=0)
    gen = tapering._build_generator(op, wire_order=[0])
    ps = pauli_sentence(gen)
    assert len(ps) == 1
    (pw, coeff), = ps.items()
    assert pw == PauliWord({0: 'X'})
    assert np.isclose(coeff, -0.5)

def test_qsc_noobs_r1_build_generator_ry_rz_s1_18():
    op_y = qp.RY(0.37, wires=0)
    gen_y = tapering._build_generator(op_y, wire_order=[0])
    (pw_y, c_y), = pauli_sentence(gen_y).items()
    assert pw_y == PauliWord({0: 'Y'})
    assert np.isclose(c_y, -0.5)
    op_z = qp.RZ(0.73, wires=0)
    gen_z = tapering._build_generator(op_z, wire_order=[0])
    (pw_z, c_z), = pauli_sentence(gen_z).items()
    assert pw_z == PauliWord({0: 'Z'})
    assert np.isclose(c_z, -0.5)

def test_qsc_noobs_r1_build_generator_nonparametrized_gate_s1_19():
    op = qp.Hadamard(wires=0)
    gen = tapering._build_generator(op, wire_order=[0])
    ps = pauli_sentence(gen)
    assert len(ps) == 2
    coeffs = {pw: c for pw, c in ps.items()}
    assert PauliWord({0: 'X'}) in coeffs
    assert PauliWord({0: 'Z'}) in coeffs
    gen_mat = qp.matrix(gen, wire_order=[0])
    U = scipy.linalg.expm(1j * gen_mat)
    H_mat = qp.matrix(op, wire_order=[0])
    ratio = U / H_mat
    nz = ratio[np.abs(H_mat) > 1e-08]
    np.testing.assert_allclose(nz / nz[0], np.ones_like(nz), atol=1e-06)

def test_qsc_noobs_r1_build_generator_user_provided_valid_s1_20():
    op = qp.RX(0.5, wires=0)
    gen = PauliSentence({PauliWord({0: 'X'}): -0.5})
    out = tapering._build_generator(op, wire_order=[0], op_gen=gen)
    assert out == gen

def test_qsc_noobs_r1_build_generator_user_provided_invalid_s1_21():
    op = qp.RX(0.5, wires=0)
    gen = PauliSentence({PauliWord({0: 'Z'}): -0.5})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tapering._build_generator(op, wire_order=[0], op_gen=gen)

def test_qsc_noobs_r1_build_generator_user_provided_wrong_type_s1_22():
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        tapering._build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_noobs_r1_taper_operation_callable_returns_function_s1_23():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, num_qubits=2)
    sector = [1]
    fn = tapering.taper_operation(qp.RX, gens, xops, sector, wire_order=[0, 1], op_wires=[0])
    assert callable(fn)
    out = fn(0.5)
    assert isinstance(out, list)

def test_qsc_noobs_r1_taper_operation_noncommuting_gate_empty_s1_24():
    H = qp.Hamiltonian([1.0, 0.5, 0.3], [qp.Z(0) @ qp.Z(1), qp.Z(0), qp.Z(1)])
    gens = tapering.symmetry_generators(H)
    xops = tapering.paulix_ops(gens, num_qubits=2)
    sector = [1]
    op = qp.RX(0.37, wires=0)
    tapered = tapering.taper_operation(op, gens, xops, sector, wire_order=[0, 1])
    assert tapered == []

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence

def _hf_taper_setup():
    """Small 2-qubit symmetry setup: generators Z0, Z1 with X0, X1 paulix ops."""
    generators = [qp.Z(0), qp.Z(1)]
    paulixops = [qp.X(0), qp.X(1)]
    return (generators, paulixops)

def test_qsc_noobs_r2_taper_hf_zero_branch_and_exact_values_s2_1():
    """Exercise taper_hf line 443 (zero entries) and verify exact HF bitstring."""
    generators, paulixops = _hf_taper_setup()
    res = tapering.taper_hf(generators, paulixops, [1, 1], num_electrons=2, num_wires=2)
    assert isinstance(res, np.ndarray)
    assert res.dtype == int
    assert res.shape == (0,)
    res1 = tapering.taper_hf(generators, paulixops, [1, 1], num_electrons=1, num_wires=2)
    assert res1.shape == (0,)
    res0 = tapering.taper_hf(generators, paulixops, [1, 1], num_electrons=0, num_wires=2)
    assert res0.shape == (0,)
    assert np.array_equal(res0, np.array([], dtype=int))

def test_qsc_noobs_r2_taper_hf_sector_sign_flip_s2_2():
    """Sector sign should not change the HF bitstring for Z-type generators."""
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    res_pos = tapering.taper_hf(generators, paulixops, [1], num_electrons=1, num_wires=2)
    res_neg = tapering.taper_hf(generators, paulixops, [-1], num_electrons=1, num_wires=2)
    assert np.array_equal(res_pos, res_neg)
