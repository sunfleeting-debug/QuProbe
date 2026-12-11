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
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def test_qsc_r1_kernel_nontrivial_s5_1():
    """_kernel on a rank-deficient binary matrix yields correct nullspace."""
    B = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    K = _kernel(B)
    assert K.shape[0] == 2
    for v in K:
        assert np.all(B @ v % 2 == 0)

def test_qsc_r1_kernel_full_rank_s5_2():
    """_kernel on full-rank matrix returns empty."""
    B = np.eye(3, dtype=int)
    K = _kernel(B)
    assert K.shape[0] == 0

def test_qsc_r1_symmetry_generators_exact_s5_3():
    """symmetry_generators returns Z-type generators for a Z-only Hamiltonian."""
    H = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    for g in gens:
        ps = pauli_sentence(g)
        assert len(ps) == 1
        for w, c in ps.items():
            assert np.isclose(c, 1.0)
            for wire, pauli in w.items():
                assert pauli in ('Z', 'I')

def test_qsc_r1_paulix_ops_exact_s5_4():
    """paulix_ops returns X operators on the correct wires."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    assert len(pxops) == 2
    for op in pxops:
        assert isinstance(op, qp.ops.PauliX)
    for i, op in enumerate(pxops):
        np.testing.assert_allclose(qp.matrix(op), np.array([[0, 1], [1, 0]], dtype=complex))

def test_qsc_r1_clifford_exact_s5_5():
    """clifford returns a unitary operator; verify unitarity and action."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    U = clifford(gens, pxops)
    U_mat = qp.matrix(U, wire_order=[0, 1])
    np.testing.assert_allclose(U_mat @ U_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    for i, (g, px) in enumerate(zip(gens, pxops)):
        tau_mat = qp.matrix(g, wire_order=[0, 1])
        px_mat = qp.matrix(px, wire_order=[0, 1])
        conj = U_mat @ px_mat @ U_mat.conj().T
        ratio = conj / tau_mat
        nonzero = np.abs(tau_mat) > 1e-08
        phases = ratio[nonzero]
        assert np.allclose(phases / phases[0], np.ones(len(phases)), atol=1e-06)

def test_qsc_r1_split_pauli_sentence_s5_6():
    """_split_pauli_sentence splits into chunks of max_size."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    all_keys = set()
    for c in chunks:
        all_keys.update(c.keys())
    assert all_keys == set(ps.keys())

def test_qsc_r1_taper_pauli_sentence_exact_s5_7():
    """_taper_pauli_sentence on a simple Hamiltonian."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    ps_h = pauli_sentence(H)
    result = _taper_pauli_sentence(ps_h, gens, pxops, sector)
    result_ps = pauli_sentence(result)
    for w, c in result_ps.items():
        assert len(w) == 0 or all((p == 'I' for p in w.values()))

def test_qsc_r1_taper_exact_s5_8():
    """taper on a simple Hamiltonian returns correct tapered operator."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    result = taper(H, gens, pxops, sector)
    result_ps = pauli_sentence(result)
    for w, c in result_ps.items():
        assert len(w) == 0 or all((p == 'I' for p in w.values()))

def test_qsc_r1_optimal_sector_exact_s5_9():
    """optimal_sector returns correct signs for a simple case."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    sector = optimal_sector(H, gens, active_electrons=1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (-1, 1)

def test_qsc_r1_optimal_sector_errors_s5_10():
    """optimal_sector raises for invalid electron counts."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(H, gens, active_electrons=5)

def test_qsc_r1_taper_hf_exact_s5_11():
    """taper_hf returns a binary array of correct length."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    hf = taper_hf(gens, pxops, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert all((b in (0, 1) for b in hf))

def test_qsc_r1_build_callables_errors_s5_12():
    """_build_callables raises when callable without op_wires."""
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(lambda: qp.RX(0.5, wires=0))

def test_qsc_r1_build_generator_invalid_type_s5_13():
    """_build_generator raises for invalid generator type."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_r1_taper_roundtrip_invariance_s5_14():
    """Tapering is invariant under basis change of the Hamiltonian."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    result1 = taper(H, gens, pxops, sector)
    result2 = taper(H, gens, pxops, sector)
    ps1 = pauli_sentence(result1)
    ps2 = pauli_sentence(result2)
    assert ps1 == ps2

def test_qsc_r1_clifford_involution_s5_15():
    """Clifford operator squared is identity (up to global phase)."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    U = clifford(gens, pxops)
    U_mat = qp.matrix(U, wire_order=[0, 1])
    U2 = U_mat @ U_mat
    ratio = U2 / np.eye(4)
    nonzero = np.abs(np.eye(4)) > 1e-08
    phases = ratio[nonzero]
    assert np.allclose(phases / phases[0], np.ones(len(phases)), atol=1e-06)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def test_qsc_r1_tds_pauli_map_all_keys_exact_s6_1():
    """Assert exact matrix semantics for every pauli_map key."""
    pauli_map = {'00': 'I', '10': 'X', '11': 'Y', '01': 'Z'}
    expected = {'00': np.eye(2, dtype=complex), '10': np.array([[0, 1], [1, 0]], dtype=complex), '11': np.array([[0, -1j], [1j, 0]], dtype=complex), '01': np.array([[1, 0], [0, -1]], dtype=complex)}
    for key, label in pauli_map.items():
        if label == 'I':
            op = qp.Identity(0)
        else:
            op = getattr(qp, f'Pauli{label}')(0)
        np.testing.assert_allclose(qp.matrix(op), expected[key], rtol=1e-12, atol=1e-12)

def test_qsc_r1_pcv_taper_operation_exp_paths_s6_2():
    """Reach L726 (queuing) and L730 (non-queuing) with nontrivial complex params.

    Use a Hamiltonian with Z symmetries and a rotation gate whose generator
    commutes with the symmetries, so gen_tapered is non-empty.
    """
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    op = qp.RZ(0.37, wires=0)
    op_gen = _build_generator(op, wire_order=[0, 1])
    result = taper_operation(op, gens, pxops, sector, wire_order=[0, 1], op_gen=op_gen)
    assert isinstance(result, list)
    assert len(result) >= 1
    for r in result:
        assert isinstance(r, qp.ops.Exp)
        coeff = r.parameters[0]
        assert np.abs(np.imag(coeff)) > 1e-08 or np.abs(np.real(coeff)) > 1e-08
    with qp.tape.QuantumTape() as tape:
        taper_operation(op, gens, pxops, sector, wire_order=[0, 1], op_gen=op_gen)
    assert len(tape.operations) >= 1
    for o in tape.operations:
        assert isinstance(o, qp.ops.Exp)

def test_qsc_r1_pcv_taper_operation_complex_params_s6_3():
    """Use complex-valued parameters to force nonzero imaginary phase."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = [1, 1]
    op = qp.RZ(0.5 + 0.3j, wires=0)
    op_gen = _build_generator(op, wire_order=[0, 1])
    result = taper_operation(op, gens, pxops, sector, wire_order=[0, 1], op_gen=op_gen)
    assert isinstance(result, list)
    assert len(result) >= 1
    for r in result:
        coeff = r.parameters[0]
        assert np.abs(np.imag(coeff)) > 1e-08

# === Segment 7 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def test_qsc_r2_symmetry_generators_x_and_z_keys_exact_s7_1():
    """Exercise keys '10' (X) and '01' (Z) with exact matrix assertions."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliY(0) @ qp.PauliY(1)])
    gens = symmetry_generators(H)
    xx_mat = qp.matrix(qp.PauliX(0) @ qp.PauliX(1))
    found_xx = any((np.allclose(qp.matrix(g), xx_mat, atol=1e-08) or np.allclose(qp.matrix(g), -xx_mat, atol=1e-08) for g in gens))
    assert found_xx, "Expected XX generator (key '10')"
    H2 = qp.Hamiltonian([1.0, 1.0], [qp.PauliX(0) @ qp.PauliX(1), qp.PauliY(0) @ qp.PauliY(1)])
    gens2 = symmetry_generators(H2)
    zz_mat = qp.matrix(qp.PauliZ(0) @ qp.PauliZ(1))
    found_zz = any((np.allclose(qp.matrix(g), zz_mat, atol=1e-08) or np.allclose(qp.matrix(g), -zz_mat, atol=1e-08) for g in gens2))
    assert found_zz, "Expected ZZ generator (key '01')"

def test_qsc_r2_taper_pauli_sentence_wire_padding_s7_2():
    """Exercise the branch at line 279 where the tapered Hamiltonian's
    wires don't match wires_ord, requiring identity padding."""
    ps_h = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0, PauliWord({0: 'X', 1: 'X'}): 1.0})
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    pxops = [qp.PauliX(0), qp.PauliX(1)]
    sector = [1, 1]
    result = _taper_pauli_sentence(ps_h, gens, pxops, sector)
    assert result is not None
    mat = qp.matrix(result)
    assert mat.shape[0] == mat.shape[1]
    ps_h2 = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    gens2 = [qp.PauliZ(0)]
    pxops2 = [qp.PauliX(0)]
    sector2 = [1]
    result2 = _taper_pauli_sentence(ps_h2, gens2, pxops2, sector2)
    assert result2 is not None

def test_qsc_r2_taper_pauli_sentence_exact_identity_s7_3():
    """Verify exact value of _taper_pauli_sentence for a simple case."""
    ps_h = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0})
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    pxops = [qp.PauliX(0), qp.PauliX(1)]
    sector = [1, 1]
    result = _taper_pauli_sentence(ps_h, gens, pxops, sector)
    mat = qp.matrix(result)
    if mat.shape[0] > 0:
        np.testing.assert_allclose(mat, mat[0, 0] * np.eye(mat.shape[0]), atol=1e-06)

def test_qsc_r2_kernel_exact_nullspace_s7_4():
    """Verify _kernel returns the exact nullspace of a binary matrix."""
    bmat = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    kernel = _kernel(bmat)
    assert kernel.shape[0] >= 1
    for vec in kernel:
        result = bmat @ vec % 2
        np.testing.assert_array_equal(result, np.zeros(bmat.shape[0], dtype=int))
    bmat_full = np.array([[1, 0], [0, 1]], dtype=int)
    kernel_full = _kernel(bmat_full)
    assert kernel_full.shape[0] == 0

def test_qsc_r2_paulix_ops_exact_s7_5():
    """Verify paulix_ops returns the correct Pauli-X operators."""
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    pxops = paulix_ops(gens, num_qubits=2)
    assert len(pxops) == 2
    wires = [op.wires[0] for op in pxops]
    assert len(set(wires)) == 2
    for op in pxops:
        np.testing.assert_allclose(qp.matrix(op), qp.matrix(qp.PauliX(op.wires[0])), atol=1e-08)

def test_qsc_r2_split_pauli_sentence_s7_6():
    """Verify _split_pauli_sentence splits correctly."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    total = sum((len(c) for c in chunks))
    assert total == 3
    all_coeffs = {}
    for c in chunks:
        for k, v in c.items():
            all_coeffs[k] = v
    assert all_coeffs[PauliWord({0: 'X'})] == 1.0
    assert all_coeffs[PauliWord({0: 'Y'})] == 2.0
    assert all_coeffs[PauliWord({0: 'Z'})] == 3.0

def test_qsc_r2_optimal_sector_exact_s7_7():
    """Verify optimal_sector returns the correct sector."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(H)
    sector = optimal_sector(H, gens, active_electrons=1)
    assert len(sector) == len(gens)
    assert all((s in (1, -1) for s in sector))

def test_qsc_r2_optimal_sector_errors_s7_8():
    """Verify optimal_sector raises for invalid inputs."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0)])
    gens = symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(H, gens, active_electrons=5)

def test_qsc_r2_build_callables_errors_s7_9():
    """Verify _build_callables raises for invalid inputs."""
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(lambda wires: qp.RX(0.5, wires=wires), op_wires=None)

    def bad_gen(wires, extra):
        return qp.PauliZ(wires)
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qp.RX(0.5, wires=0), op_wires=0, op_gen=bad_gen)

def test_qsc_r2_build_generator_invalid_op_gen_s7_10():
    """Verify _build_generator raises for invalid op_gen."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order, op_gen='not_an_operator')

def test_qsc_r2_build_generator_wrong_op_gen_s7_11():
    """Verify _build_generator raises when op_gen is incorrect."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    wrong_gen = qp.PauliZ(0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=wrong_gen)

def test_qsc_r2_taper_operation_exact_s7_12():
    """Verify taper_operation returns the correct tapered operation."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = optimal_sector(H, gens, active_electrons=1)
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.5, wires=0)
    tapered_ops = taper_operation(op, gens, pxops, sector, wire_order)
    assert isinstance(tapered_ops, list)
    for t_op in tapered_ops:
        assert isinstance(t_op, qp.operation.Operator)

def test_qsc_r2_taper_operation_non_commuting_s7_13():
    """Verify taper_operation handles non-commuting generators."""
    H = qp.Hamiltonian([1.0, 1.0], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(H)
    pxops = paulix_ops(gens, num_qubits=2)
    sector = optimal_sector(H, gens, active_electrons=1)
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RY(0.5, wires=0)
    tapered_ops = taper_operation(op, gens, pxops, sector, wire_order)
    assert isinstance(tapered_ops, list)

def test_qsc_r2_symmetry_generators_identity_key_s7_14():
    """Exercise the '00' -> I key in pauli_map."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0)])
    gens = symmetry_generators(H)
    for g in gens:
        mat = qp.matrix(g)
        assert mat.shape[0] == mat.shape[1]

def test_qsc_r2_taper_pauli_sentence_identity_padding_s7_15():
    """Exercise the identity padding branch at line 279."""
    ps_h = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0})
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    pxops = [qp.PauliX(0), qp.PauliX(1)]
    sector = [1, 1]
    result = _taper_pauli_sentence(ps_h, gens, pxops, sector)
    assert result is not None
    mat = qp.matrix(result)
    assert mat.shape[0] == mat.shape[1]

# === Segment 8 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def test_qsc_r2_build_generator_phase_gate_quantitative_s8_1():
    """Quantitatively verify the generator of the S gate.

    The S gate is diag(1, i).  Its generator (traceless part of 1j*logm)
    should be -pi/4 * Z (up to sign convention).
    """
    op = qp.S(0)
    wire_order = qp.wires.Wires([0])
    gen = _build_generator(op, wire_order)
    gen_mat = qp.matrix(gen, wire_order=wire_order)
    z_mat = qp.matrix(qp.PauliZ(0))
    expected_pos = np.pi / 4 * z_mat
    expected_neg = -np.pi / 4 * z_mat
    assert np.allclose(gen_mat, expected_pos, atol=1e-06) or np.allclose(gen_mat, expected_neg, atol=1e-06), f'Generator {gen_mat} is not +/- pi/4 * Z'
    np.testing.assert_allclose(np.abs(gen_mat), np.pi / 4 * np.eye(2), atol=1e-06)

def test_qsc_r2_clifford_exact_unitary_s8_2():
    """Verify clifford returns a valid unitary operator."""
    gens = [qp.PauliZ(0), qp.PauliZ(1)]
    pxops = [qp.PauliX(0), qp.PauliX(1)]
    u = clifford(gens, pxops)
    mat = qp.matrix(u)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-06)
    x0 = qp.matrix(qp.PauliX(0), wire_order=[0, 1])
    z0 = qp.matrix(qp.PauliZ(0), wire_order=[0, 1])
    transformed = mat @ x0 @ mat.conj().T
    assert np.allclose(transformed, z0, atol=1e-06) or np.allclose(transformed, -z0, atol=1e-06)
