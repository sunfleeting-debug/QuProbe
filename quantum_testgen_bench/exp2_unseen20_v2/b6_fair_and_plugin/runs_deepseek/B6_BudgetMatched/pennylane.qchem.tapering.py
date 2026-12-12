"""Deterministic unit tests for the installed ``pennylane.qchem.tapering`` module.

Only the public/private symbols of the installed package are exercised here; the
read-only copy ``target_source_readonly.py`` is never imported.
"""

import numpy as np
import pytest

import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires

import pennylane.qchem.tapering as tap
from pennylane.qchem.tapering import (
    PAULI_SENTENCE_MEMORY_SPLITTING_SIZE,
    _kernel,
    symmetry_generators,
    paulix_ops,
    clifford,
    _split_pauli_sentence,
    _taper_pauli_sentence,
    taper,
    optimal_sector,
    taper_hf,
    _build_callables,
    _build_generator,
    taper_operation,
)

Z, X, Y = qp.Z, qp.X, qp.Y


# --------------------------------------------------------------------------- helpers
def _h3():
    """Three commuting ZZ symmetry generators on wires 0..3 (H2-like)."""
    return [
        qp.Hamiltonian([1.0], [Z(0) @ Z(1)]),
        qp.Hamiltonian([1.0], [Z(0) @ Z(2)]),
        qp.Hamiltonian([1.0], [Z(0) @ Z(3)]),
    ]


def _commutes(a, b):
    if not isinstance(a, PauliSentence):
        a = pauli_sentence(a)
    if not isinstance(b, PauliSentence):
        b = pauli_sentence(b)
    comm = a.commutator(b)
    comm.simplify()
    return comm == PauliSentence({})


def _toy_taper_setup():
    gen = [qp.Hamiltonian([1.0], [Z(0) @ Z(1)])]
    h = qp.Hamiltonian([1.0, 1.0], [Z(0) @ Z(1), Z(0)])
    return h, gen, [X(1)]


# --------------------------------------------------------------------------- _kernel
class TestKernel:
    def test_docstring_example(self):
        matrix = np.array(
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
        assert np.array_equal(_kernel(matrix), expected)

    def test_rows_annihilate_matrix(self):
        matrix = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
        kernel = _kernel(matrix)
        assert kernel.shape[1] == matrix.shape[1]
        for vec in kernel:
            assert np.array_equal((matrix @ vec) % 2, np.zeros(matrix.shape[0]))

    def test_identity_has_trivial_kernel(self):
        kernel = _kernel(np.eye(3, dtype=int))
        assert kernel.size == 0
        assert kernel.shape == (0, 3)

    def test_dtype_is_integer(self):
        matrix = np.array([[1, 0, 0, 0, 0, 1, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1]])
        assert np.issubdtype(_kernel(matrix).dtype, np.integer)


# --------------------------------------------------------------- symmetry_generators
class TestSymmetryGenerators:
    def test_returns_commuting_generators(self):
        h = qp.Hamiltonian([1.0, 1.0, 1.0], [Z(0) @ Z(1), Z(0) @ Z(2), Z(0) @ Z(3)])
        generators = symmetry_generators(h)
        assert isinstance(generators, list)
        assert len(generators) == 5
        h_ps = pauli_sentence(h)
        for gen in generators:
            assert _commutes(gen, h_ps)

    def test_exact_generator_words(self):
        h = qp.Hamiltonian([1.0, 1.0, 1.0], [Z(0) @ Z(1), Z(0) @ Z(2), Z(0) @ Z(3)])
        generators = symmetry_generators(h)
        words = [list(pauli_sentence(g).keys()) for g in generators]
        expected = [
            [PauliWord({0: "X", 1: "X", 2: "X", 3: "X"})],
            [PauliWord({0: "Z"})],
            [PauliWord({1: "Z"})],
            [PauliWord({2: "Z"})],
            [PauliWord({3: "Z"})],
        ]
        assert words == expected

    def test_single_generator_hamiltonian(self):
        h = qp.Hamiltonian([2.0], [Z(0) @ Z(1)])
        generators = symmetry_generators(h)
        # each returned generator must commute with h
        for gen in generators:
            assert _commutes(gen, h)
        # returned objects expose wires and are usable by paulix_ops
        assert all(len(g.wires) >= 1 for g in generators)


# --------------------------------------------------------------------- paulix_ops
class TestPaulixOps:
    def test_docstring_example(self):
        generators = _h3()
        ops = paulix_ops(generators, 4)
        assert [op.wires for op in ops] == [Wires([1]), Wires([2]), Wires([3])]
        assert [op.name for op in ops] == ["PauliX", "PauliX", "PauliX"]

    def test_anticommutes_with_own_commutes_with_rest(self):
        generators = _h3()
        ops = paulix_ops(generators, 4)
        for i, op in enumerate(ops):
            op_ps = PauliSentence({PauliWord({op.wires.tolist()[0]: "X"}): 1.0})
            for j, gen in enumerate(generators):
                if i == j:
                    assert not _commutes(op_ps, gen)
                else:
                    assert _commutes(op_ps, gen)

    def test_num_qubits_limits_matrix_width(self):
        generators = _h3()
        ops = paulix_ops(generators, 4)
        assert all(op.wires[0] < 4 for op in ops)


# ----------------------------------------------------------------------- clifford
class TestClifford:
    def test_docstring_example_structure(self):
        u = clifford(_h3(), [X(1), X(2), X(3)])
        ps_u = pauli_sentence(u)
        assert len(ps_u) == 8
        assert np.allclose(
            list(ps_u.values()), [1 / 2**1.5] * 8, atol=1e-12
        )

    def test_clifford_is_unitary(self):
        u = clifford(_h3(), [X(1), X(2), X(3)])
        mat = qp.matrix(u)
        assert mat.shape == (16, 16)
        assert np.allclose(mat @ mat.conj().T, np.eye(16))

    def test_single_generator_clifford(self):
        u = clifford([qp.Hamiltonian([1.0], [Z(0) @ Z(1)])], [X(1)])
        ps_u = pauli_sentence(u)
        assert ps_u == PauliSentence(
            {
                PauliWord({0: "Z", 1: "Z"}): 1 / 2**0.5,
                PauliWord({1: "X"}): 1 / 2**0.5,
            }
        )
        mat = qp.matrix(u)
        assert np.allclose(mat @ mat.conj().T, np.eye(4))


# ----------------------------------------------------------- _split_pauli_sentence
class TestSplitPauliSentence:
    def _sentence(self, n=5):
        return PauliSentence({PauliWord({i: "Z"}): float(i + 1) for i in range(n)})

    def test_chunk_sizes(self):
        chunks = list(_split_pauli_sentence(self._sentence(5), max_size=2))
        assert [len(c) for c in chunks] == [2, 2, 1]

    def test_chunk_contents(self):
        chunks = list(_split_pauli_sentence(self._sentence(5), max_size=2))
        assert list(chunks[0].keys()) == [PauliWord({0: "Z"}), PauliWord({1: "Z"})]
        assert list(chunks[1].keys()) == [PauliWord({2: "Z"}), PauliWord({3: "Z"})]
        assert list(chunks[2].keys()) == [PauliWord({4: "Z"})]
        assert chunks[0][PauliWord({0: "Z"})] == 1.0
        assert chunks[2][PauliWord({4: "Z"})] == 5.0

    def test_round_trip_preserves_sentence(self):
        original = self._sentence(7)
        rebuilt = PauliSentence()
        for chunk in _split_pauli_sentence(original, max_size=3):
            for word, coeff in chunk.items():
                rebuilt[word] = rebuilt[word] + coeff
        assert rebuilt == original

    def test_max_size_one(self):
        chunks = list(_split_pauli_sentence(self._sentence(4), max_size=1))
        assert len(chunks) == 4
        assert all(len(c) == 1 for c in chunks)

    def test_max_size_larger_than_sentence(self):
        chunks = list(_split_pauli_sentence(self._sentence(3), max_size=99))
        assert len(chunks) == 1
        assert len(chunks[0]) == 3

    def test_default_constant(self):
        assert PAULI_SENTENCE_MEMORY_SPLITTING_SIZE == 15000
        chunks = list(_split_pauli_sentence(self._sentence(3)))
        assert len(chunks) == 1


# -------------------------------------------------------------------------- taper
class TestTaper:
    def test_taper_identity_sector(self):
        h, gen, px = _toy_taper_setup()
        tapered = taper(h, gen, px, [1])
        ps = pauli_sentence(tapered)
        assert ps.wires == Wires([0])
        assert np.isclose(ps[PauliWord({})], 1.0)
        assert np.isclose(ps[PauliWord({0: "Z"})], 1.0)

    def test_taper_negative_sector_flips_identity(self):
        h, gen, px = _toy_taper_setup()
        ps = pauli_sentence(taper(h, gen, px, [-1]))
        assert np.isclose(ps[PauliWord({})], -1.0)
        assert np.isclose(ps[PauliWord({0: "Z"})], 1.0)

    def test_taper_pauli_sentence_directly(self):
        h, gen, px = _toy_taper_setup()
        direct = _taper_pauli_sentence(pauli_sentence(h), gen, px, [1])
        assert pauli_sentence(direct).wires == Wires([0])

    def test_taper_with_memory_splitting(self, monkeypatch):
        h, gen, px = _toy_taper_setup()
        reference = pauli_sentence(taper(h, gen, px, [1]))
        monkeypatch.setattr(tap, "PAULI_SENTENCE_MEMORY_SPLITTING_SIZE", 1)
        split_result = pauli_sentence(tap.taper(h, gen, px, [1]))
        assert split_result.wires == reference.wires
        # compare term-by-term
        for word in set(reference.keys()) | set(split_result.keys()):
            assert np.isclose(reference[word], split_result[word])

    def test_taper_preserves_spectrum_of_projected_block(self):
        # Z0Z1 + Z0 tapered with the Z0Z1 symmetry and sector +1 -> I(0) + Z(0)
        h, gen, px = _toy_taper_setup()
        tapered = taper(h, gen, px, [1])
        mat = qp.matrix(tapered)
        expected = qp.matrix(qp.Identity(0) + Z(0))
        assert np.allclose(mat, expected)


# ------------------------------------------------------------------ optimal_sector
class TestOptimalSector:
    def test_docstring_value(self):
        qubit_op = qp.Hamiltonian([1.0], [Z(0) @ Z(1)])
        assert optimal_sector(qubit_op, _h3(), 2) == [1, -1, -1]

    def test_values_are_pm_one(self):
        qubit_op = qp.Hamiltonian([1.0], [Z(0) @ Z(1)])
        sector = optimal_sector(qubit_op, _h3(), 1)
        assert set(sector).issubset({1, -1})
        assert len(sector) == 3

    def test_all_electrons_occupied(self):
        qubit_op = qp.Hamiltonian([1.0, 1.0], [Z(0) @ Z(1), Z(2) @ Z(3)])
        sector = optimal_sector(qubit_op, _h3(), 4)
        assert set(sector).issubset({1, -1})
        assert len(sector) == 3

    def test_zero_electrons_raises(self):
        qubit_op = qp.Hamiltonian([1.0], [Z(0) @ Z(1)])
        with pytest.raises(ValueError, match="greater than zero"):
            optimal_sector(qubit_op, _h3(), 0)

    def test_negative_electrons_raises(self):
        qubit_op = qp.Hamiltonian([1.0], [Z(0) @ Z(1)])
        with pytest.raises(ValueError, match="greater than zero"):
            optimal_sector(qubit_op, _h3(), -3)

    def test_too_many_electrons_raises(self):
        qubit_op = qp.Hamiltonian([1.0, 1.0], [Z(0) @ Z(1), Z(2) @ Z(3)])
        with pytest.raises(ValueError, match="smaller than number of active electrons"):
            optimal_sector(qubit_op, _h3(), 9)


# ----------------------------------------------------------------------- taper_hf
class TestTaperHF:
    def test_docstring_like_value(self):
        result = taper_hf(_h3(), [X(1), X(2), X(3)], [1, -1, -1], 2, 4)
        assert np.array_equal(result, np.array([1]))
        assert result.shape == (1,)
        assert np.issubdtype(result.dtype, np.integer)

    def test_binary_entries_and_length(self):
        generators = [
            qp.Hamiltonian([1.0], [Z(0) @ Z(1)]),
            qp.Hamiltonian([1.0], [Z(2) @ Z(3)]),
        ]
        paulixops = [X(1), X(3)]
        result = taper_hf(generators, paulixops, [1, -1], 2, 4)
        assert result.shape == (2,)
        assert set(result.tolist()).issubset({0, 1})

    def test_deterministic(self):
        first = taper_hf(_h3(), [X(1), X(2), X(3)], [1, -1, -1], 2, 4)
        second = taper_hf(_h3(), [X(1), X(2), X(3)], [1, -1, -1], 2, 4)
        assert np.array_equal(first, second)

    def test_sector_changes_result_or_is_consistent(self):
        result = taper_hf(_h3(), [X(1), X(2), X(3)], [-1, 1, 1], 2, 4)
        assert set(result.tolist()).issubset({0, 1})


# --------------------------------------------------------------- _build_callables
class TestBuildCallables:
    @staticmethod
    def _gen_fn(wires):
        return qp.Hamiltonian(
            [0.25, -0.25],
            [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
        )

    def test_instantiates_callable_operation_and_gen(self):
        op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=self._gen_fn)
        assert isinstance(op, qp.SingleExcitation)
        assert op.parameters == [1.0]
        assert op.wires == Wires([0, 2])
        assert gen is not None

    def test_callable_without_wires_raises(self):
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            _build_callables(qp.SingleExcitation, op_gen=self._gen_fn)

    def test_bad_gen_signature_raises_type_error(self):
        with pytest.raises(TypeError, match="wires"):
            _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=lambda x: None)

    def test_non_callable_passthrough(self):
        op = qp.SingleExcitation(0.7, wires=[0, 1])
        returned_op, gen = _build_callables(op)
        assert returned_op is op
        assert gen is None

    def test_callable_gen_with_operation_instance(self):
        op = qp.SingleExcitation(0.5, wires=[0, 2])
        returned_op, gen = _build_callables(op, op_wires=[0, 2], op_gen=self._gen_fn)
        assert returned_op is op
        assert gen is not None


# ----------------------------------------------------------------- _build_generator
class TestBuildGenerator:
    def test_non_parametrized_gate(self):
        gen = _build_generator(qp.H(0), [0])
        assert isinstance(gen, PauliSentence)
        expected = PauliSentence(
            {
                PauliWord({0: "X"}): 1.110720734539591,
                PauliWord({0: "Z"}): 1.110720734539591,
            }
        )
        assert gen == expected

    def test_parametrized_gate_internal_generator(self):
        gen = _build_generator(qp.SingleExcitation(0.5, wires=[0, 1]), [0, 1])
        expected = PauliSentence(
            {
                PauliWord({0: "X", 1: "Y"}): 0.25,
                PauliWord({0: "Y", 1: "X"}): -0.25,
            }
        )
        assert gen == expected

    def test_provided_hamiltonian_generator(self):
        op = qp.SingleExcitation(1.0, wires=[0, 1])
        correct = qp.Hamiltonian(
            [0.25, -0.25], [qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.X(1)]
        )
        assert _build_generator(op, [0, 1], op_gen=correct) == pauli_sentence(correct)

    def test_provided_pauli_sentence_generator(self):
        op = qp.SingleExcitation(1.0, wires=[0, 1])
        correct = qp.Hamiltonian(
            [0.25, -0.25], [qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.X(1)]
        )
        assert _build_generator(op, [0, 1], op_gen=pauli_sentence(correct)) == pauli_sentence(
            correct
        )

    def test_invalid_generator_type_raises(self):
        op = qp.SingleExcitation(1.0, wires=[0, 1])
        with pytest.raises(ValueError, match="valid operator"):
            _build_generator(op, [0, 1], op_gen=5)

    def test_wrong_generator_raises(self):
        op = qp.SingleExcitation(1.0, wires=[0, 1])
        wrong = qp.Hamiltonian([0.5], [Z(0)])
        with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
            _build_generator(op, [0, 1], op_gen=wrong)

    def test_missing_generator_raises_not_implemented(self):
        op = qp.QubitUnitary(np.eye(2), wires=[0])
        with pytest.raises(NotImplementedError, match="not implemented"):
            _build_generator(op, [0])


# ----------------------------------------------------------------- taper_operation
class TestTaperOperation:
    def _setup(self):
        generators = [qp.Hamiltonian([1.0], [Z(0)])]
        paulixops = [X(0)]
        return generators, paulixops, [1]

    def test_non_callable_operation(self):
        generators, paulixops, sector = self._setup()
        ops = taper_operation(
            qp.SingleExcitation(1.0, wires=[1, 2]),
            generators,
            paulixops,
            sector,
            wire_order=[0, 1, 2],
        )
        assert isinstance(ops, list)
        assert len(ops) == 2
        assert all(op.name == "Exp" for op in ops)
        bases = {list(pauli_sentence(op.base).keys())[0] for op in ops}
        assert bases == {PauliWord({0: "X", 1: "Y"}), PauliWord({0: "Y", 1: "X"})}
        scalars = [op.scalar for op in ops]
        assert any(np.isclose(s, 0.25j) for s in scalars)
        assert any(np.isclose(s, -0.25j) for s in scalars)

    def test_non_callable_scales_with_parameter(self):
        generators, paulixops, sector = self._setup()
        ops = taper_operation(
            qp.SingleExcitation(2.0, wires=[1, 2]),
            generators,
            paulixops,
            sector,
            wire_order=[0, 1, 2],
        )
        assert any(np.isclose(op.scalar, 0.5j) for op in ops)
        assert any(np.isclose(op.scalar, -0.5j) for op in ops)

    def test_callable_operation_returns_function(self):
        generators, paulixops, sector = self._setup()
        fun = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=[0, 1, 2],
            op_wires=[1, 2],
        )
        assert callable(fun)
        ops = fun(1.0)
        assert len(ops) == 2
        assert any(np.isclose(op.scalar, 0.25j) for op in ops)

    def test_callable_operation_in_qnode(self):
        generators, paulixops, sector = self._setup()
        fun = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=[0, 1, 2],
            op_wires=[1, 2],
        )
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x):
            fun(x)
            return qp.expval(Z(0) @ Z(1))

        result = circuit(0.3)
        assert np.isfinite(result)

    def test_non_commuting_operation_is_discarded(self):
        generators, paulixops, sector = self._setup()
        ops = taper_operation(
            qp.SingleExcitation(1.0, wires=[0, 1]),
            generators,
            paulixops,
            sector,
            wire_order=[0, 1, 2],
        )
        assert ops == []

    def test_callable_without_op_wires_raises(self):
        generators, paulixops, sector = self._setup()
        with pytest.raises(ValueError, match="Wires for the operation must be provided"):
            taper_operation(
                qp.SingleExcitation,
                generators,
                paulixops,
                sector,
                wire_order=[0, 1, 2],
            )

    def test_invalid_op_gen_value_raises(self):
        generators, paulixops, sector = self._setup()
        with pytest.raises(ValueError, match="valid operator"):
            taper_operation(
                qp.SingleExcitation(1.0, wires=[1, 2]),
                generators,
                paulixops,
                sector,
                wire_order=[0, 1, 2],
                op_gen=5,
            )

    def test_generator_function_path(self):
        generators, paulixops, sector = self._setup()

        def gen_fn(wires):
            return qp.Hamiltonian(
                [0.25, -0.25],
                [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])],
            )

        fun = taper_operation(
            qp.SingleExcitation,
            generators,
            paulixops,
            sector,
            wire_order=[0, 1, 2],
            op_wires=[1, 2],
            op_gen=gen_fn,
        )
        ops = fun(1.0)
        assert len(ops) == 2

    def test_missing_internal_generator_raises_not_implemented(self):
        generators, paulixops, sector = self._setup()
        with pytest.raises(NotImplementedError):
            taper_operation(
                qp.QubitUnitary(np.eye(2), wires=[1]),
                generators,
                paulixops,
                sector,
                wire_order=[0, 1],
            )

    def test_manual_matrix_generator(self):
        # A QubitUnitary whose generator is supplied explicitly.
        generators = [qp.Hamiltonian([1.0], [Z(1)])]
        paulixops = [X(1)]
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
            [1],
            wire_order=[0, 1, 2],
            op_gen=op_gen,
        )
        assert len(ops) == 1
        assert ops[0].name == "Exp"
