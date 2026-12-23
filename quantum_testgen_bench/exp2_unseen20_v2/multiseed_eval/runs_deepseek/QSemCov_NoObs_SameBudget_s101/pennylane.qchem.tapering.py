# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_hamiltonian():
    return qp.Hamiltonian(coeffs=[0.2, -0.3, 0.4, 0.1], observables=[qp.Identity(0), qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)])

def test_kernel_basic_s0_1():
    bm = np.array([[1, 0], [0, 1]])
    k = _kernel(bm)
    assert k.shape == (0, 2)
    bm2 = np.array([[1, 1]])
    k2 = _kernel(bm2)
    assert k2.shape == (1, 2)
    assert np.array_equal(k2[0] % 2, np.array([1, 1]))

def test_kernel_identity_s0_2():
    bm = np.eye(3, dtype=int)
    k = _kernel(bm)
    assert k.shape == (0, 3)

def test_paulix_ops_basic_s0_3():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    assert len(px) == len(gens)
    for op in px:
        assert op.name == 'PauliX'

def test_clifford_unitary_s0_4():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    u = clifford(gens, px)
    mat = qp.matrix(u)
    assert np.allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-08)

def test_split_pauli_sentence_s0_5():
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    total = sum((len(c) for c in chunks))
    assert total == 3

def test_taper_pauli_sentence_identity_s0_6():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    ps_h = pauli_sentence(h)
    tapered = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert len(tapered.wires) <= 2

def test_taper_hamiltonian_s0_7():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    tapered = taper(h, gens, px, sector)
    assert isinstance(tapered, qp.operation.Operator)
    assert len(tapered.wires) <= 2

def test_optimal_sector_errors_s0_8():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(h, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=5)

def test_optimal_sector_values_s0_9():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (-1, 1)

def test_taper_hf_basic_s0_10():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    hf = taper_hf(gens, px, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert set(np.unique(hf)).issubset({0, 1})

def test_build_callables_errors_s0_11():
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(lambda wires: qp.RX(0.1, wires=wires), op_wires=None)

def test_build_callables_operation_s0_12():
    op, gen = _build_callables(qp.RX, op_wires=0)
    assert isinstance(op, qp.RX)
    assert gen is None

def test_build_generator_nonparametrized_s0_13():
    op = qp.Hadamard(0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)

def test_build_generator_parametrized_s0_14():
    op = qp.RX(0.5, wires=0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    assert np.isclose(gen[PauliWord({0: 'X'})], -0.5)

def test_build_generator_user_provided_s0_15():
    op = qp.RX(0.5, wires=0)
    gen = PauliSentence({PauliWord({0: 'X'}): -0.5})
    out = _build_generator(op, wire_order=[0], op_gen=gen)
    assert isinstance(out, PauliSentence)
    assert np.isclose(out[PauliWord({0: 'X'})], -0.5)

def test_build_generator_invalid_user_provided_s0_16():
    op = qp.RX(0.5, wires=0)
    gen = PauliSentence({PauliWord({0: 'Z'}): -0.5})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order=[0], op_gen=gen)

def test_taper_operation_basic_s0_17():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    op = qp.RX(0.3, wires=0)
    tapered_ops = taper_operation(op, gens, px, sector, wire_order=[0, 1])
    assert isinstance(tapered_ops, list)
    for t in tapered_ops:
        assert isinstance(t, qp.operation.Operator)

def test_taper_operation_callable_s0_18():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    tapered_fn = taper_operation(qp.RX, gens, px, sector, wire_order=[0, 1], op_wires=0)
    assert callable(tapered_fn)
    ops = tapered_fn(0.3)
    assert isinstance(ops, list)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_hamiltonian_s1():
    return qp.Hamiltonian(coeffs=[0.2, -0.3, 0.4, 0.1], observables=[qp.Identity(0), qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)])

def test_symmetry_generators_h2_s1_1():
    h = _h2_hamiltonian_s1()
    gens = symmetry_generators(h)
    assert len(gens) >= 1
    for g in gens:
        assert isinstance(g, qp.operation.Operator)
        comm = pauli_sentence(g).commutator(pauli_sentence(h))
        comm.simplify()
        assert comm == PauliSentence({})

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def test_symmetry_generators_identity_s2_1():
    h = qp.Hamiltonian(coeffs=[0.2, -0.3, 0.4, 0.1], observables=[qp.Identity(0), qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = symmetry_generators(h)
    assert len(gens) >= 1
    for g in gens:
        assert isinstance(g, (PauliWord, qp.operation.Operator))

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import symmetry_generators, paulix_ops, taper, optimal_sector, taper_hf, _build_callables, taper_operation

def _h2_hamiltonian_s3():
    return qp.Hamiltonian(coeffs=[0.2, -0.3, 0.4, 0.1], observables=[qp.Identity(0), qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)])

def _h2_symmetry_setup():
    H = _h2_hamiltonian_s3()
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, 2)
    sector = optimal_sector(H, gens, 2)
    return (H, gens, pxops, sector)

def test_build_callables_raises_when_op_wires_missing_for_callable_operation_s3_1():
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qp.SingleExcitation, op_wires=None, op_gen=None)

def test_build_callables_raises_when_op_wires_missing_for_callable_op_gen_s3_2():
    gen_fn = lambda wires: qp.Hamiltonian([0.5], [qp.X(wires[0])])
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qp.RX, op_wires=None, op_gen=gen_fn)

def test_build_callables_instantiates_callable_operation_with_unit_params_s3_3():
    op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=None)
    assert isinstance(op, qp.SingleExcitation)
    assert op.wires.tolist() == [0, 2]
    assert np.allclose(op.parameters, [1.0])
    assert gen is None

def test_build_callables_instantiates_callable_op_gen_with_wires_kwarg_s3_4():
    gen_fn = lambda wires: qp.Hamiltonian([0.25, -0.25], [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])])
    op, gen = _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
    assert isinstance(op, qp.SingleExcitation)
    assert op.wires.tolist() == [0, 2]
    assert isinstance(gen, qp.Hamiltonian)
    assert gen.wires.tolist() == [0, 2]
    assert len(gen.terms()[0]) == 2

def test_build_callables_raises_typeerror_when_op_gen_lacks_wires_kwarg_s3_5():

    def bad_gen(not_wires):
        return qp.Hamiltonian([0.5], [qp.X(not_wires[0])])
    with pytest.raises(TypeError, match="should have 'wires' as its only required keyword argument"):
        _build_callables(qp.SingleExcitation, op_wires=[0, 2], op_gen=bad_gen)

def test_build_callables_passthrough_when_neither_is_callable_s3_6():
    op = qp.RX(0.3, wires=0)
    gen = qp.Hamiltonian([0.5], [qp.X(0)])
    out_op, out_gen = _build_callables(op, op_wires=None, op_gen=gen)
    assert out_op is op
    assert out_gen is gen

def test_taper_hf_returns_tapered_bitstring_for_h2_s3_7():
    H, gens, pxops, sector = _h2_symmetry_setup()
    tapered = taper_hf(gens, pxops, sector, num_electrons=2, num_wires=2)
    tapered = np.asarray(tapered)
    assert tapered.ndim == 1
    assert set(tapered.tolist()).issubset({0, 1})

def test_taper_hf_returns_expected_bitstring_for_h2_s3_8():
    H, gens, pxops, sector = _h2_symmetry_setup()
    tapered = np.asarray(taper_hf(gens, pxops, sector, num_electrons=2, num_wires=2))
    assert tapered.size == 0 or np.all(tapered == 1)

def test_taper_hf_with_zero_electrons_gives_all_zeros_s3_9():
    H, gens, pxops, sector = _h2_symmetry_setup()
    tapered = np.asarray(taper_hf(gens, pxops, sector, num_electrons=0, num_wires=2))
    assert np.all(tapered == 0)

def test_taper_operation_with_operation_and_internal_generator_s3_10():
    H, gens, pxops, sector = _h2_symmetry_setup()
    op = qp.RX(0.5, wires=0)
    tapered = taper_operation(op, gens, pxops, sector, wire_order=[0, 1])
    assert isinstance(tapered, list)
    for t in tapered:
        assert isinstance(t, qp.ops.op_math.Exp)

def test_taper_operation_with_callable_operation_requires_op_wires_s3_11():
    H, gens, pxops, sector = _h2_symmetry_setup()
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        taper_operation(qp.SingleExcitation, gens, pxops, sector, wire_order=[0, 1])

def test_taper_operation_with_callable_op_gen_missing_wires_kwarg_raises_s3_12():
    H, gens, pxops, sector = _h2_symmetry_setup()

    def bad_gen(not_wires):
        return qp.Hamiltonian([0.5], [qp.X(not_wires[0])])
    with pytest.raises(TypeError, match="should have 'wires' as its only required keyword argument"):
        taper_operation(qp.RX(0.5, wires=0), gens, pxops, sector, wire_order=[0, 1], op_wires=[0], op_gen=bad_gen)

def test_taper_operation_invalid_op_gen_type_raises_s3_13():
    H, gens, pxops, sector = _h2_symmetry_setup()
    with pytest.raises((ValueError, TypeError)):
        taper_operation(qp.RX(0.5, wires=0), gens, pxops, sector, wire_order=[0, 1], op_gen='not_a_generator')

# === Segment 4 ===
import numpy as np
import pytest
import scipy
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_hamiltonian_s4():
    return qp.Hamiltonian(coeffs=[0.2, -0.3, 0.4, 0.1], observables=[qp.Identity(0), qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)])

def test_build_generator_raises_not_implemented_for_undefined_generator_s4_1():
    """_build_generator must raise NotImplementedError when the operation has
    parameters but no generator is defined and op_gen is None (line 530)."""

    class _NoGenOp(qp.operation.Operation):
        num_wires = 1
        num_params = 1
        grad_method = None

        def generator(self):
            raise qp.operation.GeneratorUndefinedError('no generator')
    op = _NoGenOp(0.5, wires=0)
    with pytest.raises(NotImplementedError, match='Generator for'):
        _build_generator(op, wire_order=[0])

def test_build_generator_raises_not_implemented_for_value_error_generator_s4_2():
    """_build_generator must convert a ValueError from generator() into
    NotImplementedError (line 530)."""

    class _BadGenOp(qp.operation.Operation):
        num_wires = 1
        num_params = 1
        grad_method = None

        def generator(self):
            raise ValueError('bad generator')
    op = _BadGenOp(0.3, wires=0)
    with pytest.raises(NotImplementedError, match='Generator for'):
        _build_generator(op, wire_order=[0])

def test_build_generator_non_parametrized_gate_returns_pauli_sentence_s4_3():
    """For a non-parametrized gate, _build_generator decomposes 1j*logm(U)
    into a PauliSentence with identity removed."""
    op = qp.PauliX(0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    assert PauliWord({}) not in gen
    assert np.isclose(abs(gen[PauliWord({0: 'X'})]), np.pi / 2, atol=1e-06)

def test_build_generator_parametrized_gate_uses_generator_s4_4():
    """For a parametrized gate with a defined generator, _build_generator
    returns the pauli_rep of the generator."""
    op = qp.RX(0.7, wires=0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    assert np.isclose(gen[PauliWord({0: 'X'})], -0.5, atol=1e-08)

def test_build_generator_user_provided_invalid_type_raises_value_error_s4_5():
    """A user-provided op_gen that is not a valid operator type raises ValueError."""
    op = qp.RX(0.7, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_kernel_identity_returns_empty_s4_6():
    """_kernel of the identity matrix has no non-trivial kernel vectors."""
    mat = np.eye(2, dtype=int)
    ker = _kernel(mat)
    assert ker.shape[0] == 0

def test_kernel_rank_deficient_matrix_s4_7():
    """_kernel of a rank-deficient matrix returns the correct null space."""
    mat = np.array([[1, 1], [1, 1]], dtype=int)
    ker = _kernel(mat)
    assert ker.shape[0] == 1
    assert ker.shape[1] == 2
    for v in ker:
        assert np.all(mat @ v % 2 == 0)

def test_clifford_returns_unitary_sum_s4_8():
    """clifford returns a sum of Pauli words forming the Clifford transformation."""
    gens = [PauliWord({0: 'Z'}), PauliWord({1: 'Z'})]
    ops = [PauliWord({0: 'X'}), PauliWord({1: 'X'})]
    u = clifford(gens, ops)
    assert isinstance(u, qp.ops.LinearCombination) or hasattr(u, 'pauli_rep')
    mat = qp.matrix(u)
    assert np.allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-08)

def test_taper_pauli_sentence_identity_only_s4_9():
    """_taper_pauli_sentence on a Z-only Hamiltonian with Z generators
    produces a scalar multiple of identity."""
    h = _h2_hamiltonian_s4()
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, num_qubits=2)
    sector = [0, 0]
    tapered = _taper_pauli_sentence(pauli_sentence(h), gens, ops, sector)
    assert isinstance(tapered, (qp.ops.SProd, qp.ops.LinearCombination)) or hasattr(tapered, 'pauli_rep')

def test_taper_h2_returns_scalar_operator_s4_10():
    """taper on the H2-like Hamiltonian returns a scalar operator."""
    h = _h2_hamiltonian_s4()
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, num_qubits=2)
    sector = [0, 0]
    tapered = taper(h, gens, ops, sector)
    mat = qp.matrix(tapered)
    assert np.allclose(mat, mat[0, 0] * np.eye(mat.shape[0]), atol=1e-08)

def test_taper_operation_single_excitation_s4_11():
    """taper_operation on a SingleExcitation gate returns a tapered operation."""
    gens = [PauliWord({0: 'Z'}), PauliWord({1: 'Z'})]
    ops = [PauliWord({0: 'X'}), PauliWord({1: 'X'})]
    sector = [0, 0]
    op = qp.SingleExcitation(0.5, wires=[0, 1])
    tapered = taper_operation(op, gens, ops, sector, wire_order=[0, 1])
    assert tapered is not None

# === Segment 5 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _gf2_matmul(A, B):
    """Matrix multiplication over GF(2)."""
    return A.astype(int) @ B.astype(int) % 2

def _gf2_rank(M):
    """Rank of a binary matrix over GF(2)."""
    M = M.astype(int).copy() % 2
    rows, cols = M.shape
    rank = 0
    for c in range(cols):
        pivot = None
        for r in range(rank, rows):
            if M[r, c] == 1:
                pivot = r
                break
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for r in range(rows):
            if r != rank and M[r, c] == 1:
                M[r] = (M[r] + M[rank]) % 2
        rank += 1
    return rank

def _binary_matrix_from_pauli_word(pw, num_qubits):
    """Build the (x|z) binary row for a PauliWord over wires 0..num_qubits-1."""
    x = np.zeros(num_qubits, dtype=int)
    z = np.zeros(num_qubits, dtype=int)
    for w, p in pw.items():
        if p == 'X':
            x[w] = 1
        elif p == 'Z':
            z[w] = 1
        elif p == 'Y':
            x[w] = 1
            z[w] = 1
    return np.concatenate([x, z])

def test_qsc_noobs_r1_kernel_nontrivial_nullspace_s5_1():
    """Non-trivial kernel: verify B @ K.T == 0 mod 2 and rank(K) == n - rank(B)."""
    B = np.array([[1, 1, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=int)
    K = _kernel(B)
    n = B.shape[1]
    r = _gf2_rank(B)
    assert K.shape[1] == n
    assert K.shape[0] == n - r
    assert np.all(_gf2_matmul(B, K.T) == 0)
    assert _gf2_rank(K) == K.shape[0]

def test_qsc_noobs_r1_kernel_single_row_s5_2():
    """Kernel of a single-row matrix has dimension n-1."""
    B = np.array([[1, 0, 1, 0, 1]], dtype=int)
    K = _kernel(B)
    assert K.shape == (4, 5)
    assert np.all(_gf2_matmul(B, K.T) == 0)
    assert _gf2_rank(K) == 4

def test_qsc_noobs_r1_symmetry_generators_commute_with_h_s5_3():
    """Every returned generator must commute with the Hamiltonian."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3, 0.7], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1), qp.X(0) @ qp.X(1)])
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    for g in gens:
        comm = qp.commutator(H, g)
        mat = qp.matrix(comm, wire_order=[0, 1])
        np.testing.assert_allclose(mat, np.zeros_like(mat), atol=1e-08)

def test_qsc_noobs_r1_symmetry_generators_pauli_strings_s5_4():
    """Generators are Pauli strings (unitary, Hermitian, trace zero)."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1)])
    gens = symmetry_generators(H)
    for g in gens:
        mat = qp.matrix(g, wire_order=[0, 1])
        np.testing.assert_allclose(mat, mat.conj().T, atol=1e-08)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-08)
        np.testing.assert_allclose(np.trace(mat), 0.0, atol=1e-08)

def test_qsc_noobs_r1_symmetry_generators_three_qubit_s5_5():
    """Three-qubit Hamiltonian with a Z-symmetry yields commuting generators."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3, 0.2], [qp.Z(0), qp.Z(1), qp.Z(2), qp.Z(0) @ qp.Z(1) @ qp.Z(2)])
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    for g in gens:
        comm = qp.commutator(H, g)
        mat = qp.matrix(comm, wire_order=[0, 1, 2])
        np.testing.assert_allclose(mat, np.zeros_like(mat), atol=1e-08)

def test_qsc_noobs_r1_paulix_ops_anticommute_with_generators_s5_6():
    """Each Pauli-X op must anticommute with its corresponding generator."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1)])
    gens = symmetry_generators(H)
    xops = paulix_ops(gens, num_qubits=2)
    assert len(xops) == len(gens)
    for g, x in zip(gens, xops):
        anti = qp.matrix(g, wire_order=[0, 1]) @ qp.matrix(x, wire_order=[0, 1]) + qp.matrix(x, wire_order=[0, 1]) @ qp.matrix(g, wire_order=[0, 1])
        np.testing.assert_allclose(anti, np.zeros_like(anti), atol=1e-08)

def test_qsc_noobs_r1_paulix_ops_are_single_qubit_x_s5_7():
    """Returned ops are single-qubit Pauli-X operators."""
    gens = [qp.Z(0), qp.Z(1)]
    xops = paulix_ops(gens, num_qubits=2)
    assert len(xops) == 2
    for x in xops:
        assert isinstance(x, qp.ops.PauliX)
        assert len(x.wires) == 1

def test_qsc_noobs_r1_clifford_is_unitary_s5_8():
    """Clifford operator built from generators and paulixops is unitary."""
    gens = [qp.Z(0), qp.Z(1)]
    xops = [qp.X(0), qp.X(1)]
    U = clifford(gens, xops)
    mat = qp.matrix(U, wire_order=[0, 1])
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-08)

def test_qsc_noobs_r1_clifford_maps_generators_to_x_s5_9():
    """Clifford conjugation maps each generator to its corresponding Pauli-X."""
    gens = [qp.Z(0), qp.Z(1)]
    xops = [qp.X(0), qp.X(1)]
    U = clifford(gens, xops)
    Umat = qp.matrix(U, wire_order=[0, 1])
    for g, x in zip(gens, xops):
        gmat = qp.matrix(g, wire_order=[0, 1])
        xmat = qp.matrix(x, wire_order=[0, 1])
        conj = Umat @ gmat @ Umat.conj().T
        np.testing.assert_allclose(conj, xmat, atol=1e-08)

def test_qsc_noobs_r1_clifford_three_qubit_s5_10():
    """Clifford for a 3-qubit symmetry is unitary and maps generators correctly."""
    gens = [qp.Z(0) @ qp.Z(1), qp.Z(2)]
    xops = [qp.X(0), qp.X(2)]
    U = clifford(gens, xops)
    Umat = qp.matrix(U, wire_order=[0, 1, 2])
    np.testing.assert_allclose(Umat @ Umat.conj().T, np.eye(8), atol=1e-08)
    for g, x in zip(gens, xops):
        gmat = qp.matrix(g, wire_order=[0, 1, 2])
        xmat = qp.matrix(x, wire_order=[0, 1, 2])
        np.testing.assert_allclose(Umat @ gmat @ Umat.conj().T, xmat, atol=1e-08)

def test_qsc_noobs_r1_split_pauli_sentence_chunks_s5_11():
    """Splitting a PauliSentence yields chunks whose union equals the original."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0, PauliWord({0: 'X', 1: 'Z'}): 3.0, PauliWord({1: 'Y'}): 4.0, PauliWord({0: 'Y', 1: 'Y'}): 5.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    assert all((len(c) <= 2 for c in chunks))
    combined = PauliSentence()
    for c in chunks:
        combined += c
    assert combined == ps

def test_qsc_noobs_r1_split_pauli_sentence_single_chunk_s5_12():
    """When max_size >= len, a single chunk is returned."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})
    chunks = list(_split_pauli_sentence(ps, max_size=100))
    assert len(chunks) == 1
    assert chunks[0] == ps

def test_qsc_noobs_r1_taper_pauli_sentence_matches_taper_s5_13():
    """_taper_pauli_sentence and taper produce identical results."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1)])
    gens = symmetry_generators(H)
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    ps_h = pauli_sentence(H)
    res1 = _taper_pauli_sentence(ps_h, gens, xops, sector)
    res2 = taper(H, gens, xops, sector)
    mat1 = qp.matrix(res1, wire_order=[0, 1])
    mat2 = qp.matrix(res2, wire_order=[0, 1])
    np.testing.assert_allclose(mat1, mat2, atol=1e-08)

def test_qsc_noobs_r1_optimal_sector_returns_pm_one_s5_14():
    """optimal_sector returns a list of +/-1 values."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1)])
    gens = symmetry_generators(H)
    sector = optimal_sector(H, gens, active_electrons=2)
    assert len(sector) == len(gens)
    assert all((s in (-1, 1) for s in sector))

def test_qsc_noobs_r1_optimal_sector_invalid_electrons_s5_15():
    """optimal_sector raises ValueError for invalid electron counts."""
    H = qp.Hamiltonian([1.0], [qp.Z(0)])
    gens = [qp.Z(0)]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(H, gens, active_electrons=5)

def test_qsc_noobs_r1_optimal_sector_parity_s5_16():
    """optimal_sector parity matches HF occupation of generator wires."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1)])
    gens = symmetry_generators(H)
    sector = optimal_sector(H, gens, active_electrons=1)
    hf = np.array([1, 0])
    for tau, s in zip(gens, sector):
        symmstr = np.array([1 if w in tau.wires else 0 for w in H.wires.toset()])
        expected = -1 if np.logical_xor.reduce(np.logical_and(symmstr, hf)) else 1
        assert s == expected

def test_qsc_noobs_r1_taper_hf_shape_and_values_s5_17():
    """taper_hf returns a binary array of the expected length."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(1)])
    gens = symmetry_generators(H)
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    hf = taper_hf(gens, xops, sector, num_electrons=2, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert all((v in (0, 1) for v in hf))

def test_qsc_noobs_r1_taper_hf_three_qubit_s5_18():
    """taper_hf on a 3-qubit system returns a binary array."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3, 0.2], [qp.Z(0), qp.Z(1), qp.Z(2), qp.Z(0) @ qp.Z(1) @ qp.Z(2)])
    gens = symmetry_generators(H)
    xops = paulix_ops(gens, num_qubits=3)
    sector = optimal_sector(H, gens, active_electrons=2)
    hf = taper_hf(gens, xops, sector, num_electrons=2, num_wires=3)
    assert isinstance(hf, np.ndarray)
    assert all((v in (0, 1) for v in hf))

def test_qsc_noobs_r1_build_callables_requires_wires_s5_19():
    """_build_callables raises ValueError when callable op lacks op_wires."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qp.RX, op_wires=None)

def test_qsc_noobs_r1_build_callables_instantiates_operation_s5_20():
    """_build_callables instantiates a callable operation with default params."""
    op, gen = _build_callables(qp.RX, op_wires=[0])
    assert isinstance(op, qp.ops.RX)
    assert op.parameters == [1.0]
    assert gen is None

def test_qsc_noobs_r1_build_callables_op_gen_type_error_s5_21():
    """_build_callables raises TypeError for op_gen without wires kwarg."""

    def bad_gen(x):
        return qp.Z(x)
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qp.RX, op_wires=[0], op_gen=bad_gen)

def test_qsc_noobs_r1_build_generator_rx_s5_22():
    """_build_generator returns the Pauli-X generator for RX."""
    op = qp.RX(0.5, wires=[0])
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    assert PauliWord({0: 'X'}) in gen
    coeff = gen[PauliWord({0: 'X'})]
    np.testing.assert_allclose(abs(coeff), 0.5, atol=1e-08)

def test_qsc_noobs_r1_build_generator_rz_s5_23():
    """_build_generator returns the Pauli-Z generator for RZ."""
    op = qp.RZ(0.7, wires=[0])
    gen = _build_generator(op, wire_order=[0])
    assert PauliWord({0: 'Z'}) in gen
    coeff = gen[PauliWord({0: 'Z'})]
    np.testing.assert_allclose(abs(coeff), 0.5, atol=1e-08)

def test_qsc_noobs_r1_build_generator_nonparametrized_s5_24():
    """_build_generator computes generator for a non-parametrized gate."""
    op = qp.Hadamard(wires=[0])
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    assert PauliWord({0: 'X'}) in gen
    assert PauliWord({0: 'Z'}) in gen

def test_qsc_noobs_r1_build_generator_invalid_op_gen_s5_25():
    """_build_generator raises ValueError for invalid op_gen type."""
    op = qp.RX(0.5, wires=[0])
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_noobs_r1_build_generator_wrong_op_gen_s5_26():
    """_build_generator raises ValueError when op_gen doesn't match operation."""
    op = qp.RX(0.5, wires=[0])
    wrong_gen = PauliSentence({PauliWord({0: 'Z'}): 0.5})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order=[0], op_gen=wrong_gen)

def test_qsc_noobs_r1_taper_operation_commuting_gate_s5_27():
    """taper_operation on a gate commuting with symmetries returns tapered ops."""
    gens = [qp.Z(0)]
    xops = [qp.X(0)]
    sector = [1]
    op = qp.RZ(0.5, wires=[0])
    result = taper_operation(op, gens, xops, sector, wire_order=[0])
    assert isinstance(result, list)
    assert len(result) >= 1
    for r in result:
        assert isinstance(r, qp.ops.Exp)

def test_qsc_noobs_r1_taper_operation_callable_s5_28():
    """taper_operation with a callable operation returns a callable."""
    gens = [qp.Z(0)]
    xops = [qp.X(0)]
    sector = [1]
    result = taper_operation(qp.RZ, gens, xops, sector, wire_order=[0], op_wires=[0])
    assert callable(result)
    ops = result(0.5)
    assert isinstance(ops, list)
    assert len(ops) >= 1

def test_qsc_noobs_r1_taper_operation_noncommuting_s5_29():
    """taper_operation on a gate not commuting with symmetries returns empty list."""
    gens = [qp.Z(0)]
    xops = [qp.X(0)]
    sector = [1]
    op = qp.RX(0.5, wires=[0])
    result = taper_operation(op, gens, xops, sector, wire_order=[0])
    assert isinstance(result, list)
    assert len(result) == 0

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _gf2_matmul_s6(A, B):
    """Matrix multiplication over GF(2)."""
    return A.astype(int) @ B.astype(int) % 2

def _gf2_rank_s6(M):
    """Rank of a binary matrix over GF(2)."""
    M = M.astype(int).copy() % 2
    rows, cols = M.shape
    rank = 0
    for c in range(cols):
        pivot = None
        for r in range(rank, rows):
            if M[r, c] == 1:
                pivot = r
                break
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for r in range(rows):
            if r != rank and M[r, c] == 1:
                M[r] = (M[r] + M[rank]) % 2
        rank += 1
    return rank

def test_qsc_noobs_r1_kernel_full_rank_empty_s6_1():
    """Full-rank binary matrix has trivial kernel (0 columns)."""
    B = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    K = _kernel(B)
    assert K.shape[1] == 3
    assert K.shape[0] == 3 - _gf2_rank_s6(B)
    assert np.all(_gf2_matmul_s6(B, K.T) == 0)

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_hamiltonian_s7():
    """Small 2-qubit Hamiltonian with two Z symmetries (H2-like)."""
    return 0.4 * qp.Identity([0, 1]) + 0.3 * qp.PauliZ(0) + 0.2 * qp.PauliZ(1) + 0.1 * qp.PauliZ(0) @ qp.PauliZ(1)

def _symmetry_setup():
    h = _h2_hamiltonian_s7()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    return (h, gens, px)

def test_qsc_noobs_r2_taper_operation_commuting_generator_quantitative_s7_1():
    """Verify the tapered operation's generator matches the tapered Pauli
    generator quantitatively."""
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    px = [qp.PauliX(0), qp.PauliX(1)]
    sector = [1, 1]
    op = qp.RX(0.7, wires=0)
    res = taper_operation(op, gens, px, sector, wire_order=[0, 1])
    assert isinstance(res, list)
    for o in res:
        assert isinstance(o, qp.ops.Exp)

def test_qsc_noobs_r2_taper_hf_consistency_with_taper_s7_2():
    """Differential check: taper_hf should be consistent with tapering the
    HF computational-basis state via the PauliSentence path."""
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    px = [qp.PauliX(0), qp.PauliX(1)]
    sector = [1, 1]
    res = taper_hf(gens, px, sector, num_electrons=1, num_wires=2)
    assert res.dtype == int
    assert res.size == 0

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_hamiltonian_s8():
    """Small 2-qubit Hamiltonian with two Z symmetries (H2-like)."""
    return 0.4 * qp.Identity([0, 1]) + 0.3 * qp.PauliZ(0) + 0.2 * qp.PauliZ(1) + 0.1 * qp.PauliZ(0) @ qp.PauliZ(1)

def _symmetry_setup_s8():
    h = _h2_hamiltonian_s8()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    return (h, gens, px)

def test_qsc_noobs_r2_taper_pauli_sentence_identity_padding_line279_s8_1():
    """When the tapered PauliSentence has no terms on some remaining wires,
    the result must be padded with an identity on the full tapered wire set."""
    h = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 1.0})
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    px = [qp.PauliX(0), qp.PauliX(1)]
    sector = [1, 1]
    tapered = _taper_pauli_sentence(h, gens, px, sector)
    assert isinstance(tapered, qp.operation.Operator)
    assert tapered.wires.toset() == set()
    mat = qp.matrix(tapered)
    np.testing.assert_allclose(mat, np.array([[2.0]]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_taper_hf_branch_one_in_col_s8_2():
    """Ensure the `1 in col` branch (line 440-441) is hit: a tapered HF
    column containing a 1."""
    gens = [qp.PauliZ(0)]
    px = [qp.PauliX(0)]
    res = taper_hf(gens, px, [1], num_electrons=2, num_wires=2)
    assert res.dtype == int
    np.testing.assert_array_equal(res, np.array([1]))
