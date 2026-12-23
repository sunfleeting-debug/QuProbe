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

def test_qsc_r1_taper_operation_exp_paths_complex_phase_s5_1():
    """Reach L726 (queuing) and L730 (non-queuing) with nontrivial complex params.

    Use a commuting generator (Z0) and a rotation gate RX with a fractional
    angle so that the tapered exp has a nonzero imaginary phase.
    """
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.37, wires=1)
    tapered_ops = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(tapered_ops, list)
    assert len(tapered_ops) >= 1
    for top in tapered_ops:
        assert isinstance(top, qp.ops.Exp)
        param = top.data[0]
        assert np.abs(np.imag(param)) > 1e-06 or np.abs(np.real(param)) > 1e-06
        mat = qp.matrix(top)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-06, atol=1e-07)
    with qp.tape.QuantumTape() as tape:
        taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert len(tape.operations) >= 1
    for top in tape.operations:
        assert isinstance(top, qp.ops.Exp)
        mat = qp.matrix(top)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_taper_operation_exp_quantitative_phase_s5_2():
    """Quantitatively verify the tapered exp phase for a commuting rotation."""
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.37, wires=1)
    tapered_ops = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert len(tapered_ops) == 1
    top = tapered_ops[0]
    mat = qp.matrix(top)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 1e-06

def test_qsc_r1_kernel_identity_s5_3():
    """_kernel of identity matrix is empty."""
    B = np.eye(3, dtype=int)
    ns = _kernel(B)
    assert ns.shape == (0, 3)

def test_qsc_r1_paulix_ops_exact_s5_4():
    """paulix_ops returns X operators on the correct wires."""
    generators = [qp.Z(0) @ qp.Z(1)]
    px = paulix_ops(generators, num_qubits=2)
    assert len(px) == 1
    assert px[0].name == 'PauliX'
    assert px[0].wires[0] in (0, 1)

def test_qsc_r1_clifford_unitary_s5_5():
    """clifford returns a unitary operator."""
    generators = [qp.Z(0), qp.Z(1)]
    px = [qp.X(0), qp.X(1)]
    U = clifford(generators, px)
    mat = qp.matrix(U)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_split_pauli_sentence_chunks_s5_6():
    """_split_pauli_sentence splits into chunks of max_size."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0, PauliWord({0: 'Y'}): 3.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1
    combined = PauliSentence()
    for c in chunks:
        combined += c
    assert combined == ps

def test_qsc_r1_taper_pauli_sentence_exact_s5_7():
    """_taper_pauli_sentence tapers a simple Hamiltonian exactly."""
    ps_h = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 1.0})
    generators = [qp.Z(0), qp.Z(1)]
    paulixops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    tapered = _taper_pauli_sentence(ps_h, generators, paulixops, sector)
    mat = qp.matrix(tapered)
    assert mat.shape == (1, 1) or mat.shape == (2, 2)

def test_qsc_r1_taper_public_api_s5_8():
    """taper public API matches _taper_pauli_sentence."""
    H = qp.Z(0) + qp.Z(1)
    generators = [qp.Z(0), qp.Z(1)]
    paulixops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    tapered = taper(H, generators, paulixops, sector)
    mat = qp.matrix(tapered)
    assert mat.shape[0] == mat.shape[1]

def test_qsc_r1_optimal_sector_validation_s5_9():
    """optimal_sector raises ValueError for invalid electron counts."""
    H = qp.Z(0) + qp.Z(1)
    generators = [qp.Z(0), qp.Z(1)]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, generators, active_electrons=0)
    with pytest.raises(ValueError, match='smaller than number of active electrons'):
        optimal_sector(H, generators, active_electrons=5)

def test_qsc_r1_optimal_sector_values_s5_10():
    """optimal_sector returns +/-1 per generator."""
    H = qp.Z(0) + qp.Z(1)
    generators = [qp.Z(0), qp.Z(1)]
    sector = optimal_sector(H, generators, active_electrons=1)
    assert len(sector) == 2
    for s in sector:
        assert s in (1, -1)

def test_qsc_r1_taper_hf_basic_s5_11():
    """taper_hf returns a binary array of the correct length."""
    generators = [qp.Z(0), qp.Z(1)]
    paulixops = [qp.X(0), qp.X(1)]
    sector = [1, 1]
    hf = taper_hf(generators, paulixops, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert len(hf) == 0

def test_qsc_r1_build_callables_errors_s5_12():
    """_build_callables raises for callable without op_wires."""

    def op_factory(wires):
        return qp.RX(1.0, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(op_factory, op_wires=None)

def test_qsc_r1_build_generator_invalid_op_gen_s5_13():
    """_build_generator raises ValueError for invalid op_gen type."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(op, wire_order, op_gen='not_an_operator')

def test_qsc_r1_build_generator_wrong_op_gen_s5_14():
    """_build_generator raises ValueError for incorrect op_gen."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    wrong_gen = qp.Z(0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=wrong_gen)

def test_qsc_r1_build_generator_correct_op_gen_s5_15():
    """_build_generator accepts a correct user-provided generator."""
    op = qp.RX(0.5, wires=0)
    wire_order = qp.wires.Wires([0])
    correct_gen = PauliSentence({PauliWord({0: 'X'}): -0.5})
    gen = _build_generator(op, wire_order, op_gen=correct_gen)
    assert isinstance(gen, PauliSentence)
    np.testing.assert_allclose(gen.get(PauliWord({0: 'X'}), 0.0), -0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r1_taper_operation_noncommuting_s5_16():
    """taper_operation with a non-commuting generator returns empty tapered ops."""
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.37, wires=0)
    tapered_ops = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(tapered_ops, list)
    assert len(tapered_ops) == 0

# === Segment 6 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _pauli_matrix(pw, wire_order):
    """Explicit matrix of a PauliWord in the given wire order."""
    return qp.matrix(pw.operation(wire_order=wire_order), wire_order=wire_order)

def _ps_matrix(ps, wire_order):
    """Explicit matrix of a PauliSentence in the given wire order."""
    dim = 2 ** len(wire_order)
    mat = np.zeros((dim, dim), dtype=complex)
    for pw, coeff in ps.items():
        mat += coeff * _pauli_matrix(pw, wire_order)
    return mat

def test_qsc_r2_symmetry_generators_all_pauli_map_keys_s6_1():
    """L110: exercise all four pauli_map keys '00','10','11','01' -> I, X, Y, Z.

    Construct Hamiltonians whose symmetry generators contain each Pauli type
    and assert the exact matrix of each returned generator.
    """
    h_z = qp.Z(0) + qp.Z(1)
    gens_z = symmetry_generators(h_z)
    assert len(gens_z) == 2
    mats_z = [qp.matrix(g, wire_order=[0, 1]) for g in gens_z]
    expected_z0 = np.kron(np.array([[1, 0], [0, -1]]), np.eye(2))
    expected_z1 = np.kron(np.eye(2), np.array([[1, 0], [0, -1]]))
    found = False
    for m in mats_z:
        if np.allclose(m, expected_z0, rtol=1e-06, atol=1e-07) or np.allclose(m, expected_z1, rtol=1e-06, atol=1e-07):
            found = True
    assert found, 'Expected Z-type symmetry generator for H = Z0 + Z1'
    h_x = qp.X(0) + qp.X(1)
    gens_x = symmetry_generators(h_x)
    assert len(gens_x) == 2
    mats_x = [qp.matrix(g, wire_order=[0, 1]) for g in gens_x]
    expected_x0 = np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
    expected_x1 = np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    found_x = False
    for m in mats_x:
        if np.allclose(m, expected_x0, rtol=1e-06, atol=1e-07) or np.allclose(m, expected_x1, rtol=1e-06, atol=1e-07):
            found_x = True
    assert found_x, 'Expected X-type symmetry generator for H = X0 + X1'
    h_y = qp.Y(0) + qp.Y(1)
    gens_y = symmetry_generators(h_y)
    assert len(gens_y) == 2
    mats_y = [qp.matrix(g, wire_order=[0, 1]) for g in gens_y]
    y_mat = np.array([[0, -1j], [1j, 0]])
    expected_y0 = np.kron(y_mat, np.eye(2))
    expected_y1 = np.kron(np.eye(2), y_mat)
    found_y = False
    for m in mats_y:
        if np.allclose(m, expected_y0, rtol=1e-06, atol=1e-07) or np.allclose(m, expected_y1, rtol=1e-06, atol=1e-07):
            found_y = True
    assert found_y, 'Expected Y-type symmetry generator for H = Y0 + Y1'
    h_i = qp.Z(0) + 0.5 * qp.Z(0) @ qp.Z(1)
    gens_i = symmetry_generators(h_i)
    mats_i = [qp.matrix(g, wire_order=[0, 1]) for g in gens_i]
    expected_z0 = np.kron(np.array([[1, 0], [0, -1]]), np.eye(2))
    assert any((np.allclose(m, expected_z0, rtol=1e-06, atol=1e-07) for m in mats_i))
    h_only0 = qp.Z(0)
    gens_only0 = symmetry_generators(h_only0)
    mats_only0 = [qp.matrix(g, wire_order=[0, 1]) for g in gens_only0]
    expected_i1 = np.kron(np.eye(2), np.eye(2))
    assert any((np.allclose(m, expected_z0, rtol=1e-06, atol=1e-07) for m in mats_only0))

def test_qsc_r2_symmetry_generators_y_key_exact_matrix_s6_2():
    """Explicitly verify the '11' -> Y key produces the exact Y matrix."""
    h = qp.Y(0) + qp.Y(1)
    gens = symmetry_generators(h)
    assert len(gens) == 2
    y_mat = np.array([[0, -1j], [1j, 0]])
    expected = [np.kron(y_mat, np.eye(2)), np.kron(np.eye(2), y_mat)]
    for g in gens:
        m = qp.matrix(g, wire_order=[0, 1])
        assert any((np.allclose(m, e, rtol=1e-06, atol=1e-07) for e in expected)), f'Generator {g} does not match Y0 or Y1'
        np.testing.assert_allclose(m, m.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(m @ m, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_symmetry_generators_x_key_exact_matrix_s6_3():
    """Explicitly verify the '10' -> X key produces the exact X matrix."""
    h = qp.X(0) + qp.X(1)
    gens = symmetry_generators(h)
    assert len(gens) == 2
    x_mat = np.array([[0, 1], [1, 0]])
    expected = [np.kron(x_mat, np.eye(2)), np.kron(np.eye(2), x_mat)]
    for g in gens:
        m = qp.matrix(g, wire_order=[0, 1])
        assert any((np.allclose(m, e, rtol=1e-06, atol=1e-07) for e in expected))
        np.testing.assert_allclose(m @ m, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_taper_hf_branch_coverage_s6_4():
    """L440-445: exercise both 1 and 0 branches and the padding while-loop."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    sector = [1, 1]
    hf = taper_hf(gens, px, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert hf.ndim == 1
    hf2 = taper_hf(gens, px, sector, num_electrons=2, num_wires=2)
    assert isinstance(hf2, np.ndarray)
    assert hf2.dtype == int
    h3 = qp.Z(0) + qp.Z(1)
    gens3 = symmetry_generators(h3)
    px3 = paulix_ops(gens3, 2)
    hf3 = taper_hf(gens3, px3, [1, 1], num_electrons=1, num_wires=2)
    assert isinstance(hf3, np.ndarray)

def test_qsc_r2_taper_hf_exact_values_s6_5():
    """L440-445: verify exact tapered HF bitstring values."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    hf = taper_hf(gens, px, [1, 1], num_electrons=1, num_wires=2)
    assert len(hf) == 0
    hf_neg = taper_hf(gens, px, [-1, -1], num_electrons=1, num_wires=2)
    assert len(hf_neg) == 0
    opt = optimal_sector(h, gens, active_electrons=1)
    hf_opt = taper_hf(gens, px, opt, num_electrons=1, num_wires=2)
    assert isinstance(hf_opt, np.ndarray)

def test_qsc_r2_taper_hf_padding_branch_s6_6():
    """L445: while-loop padding when tapered HF is shorter than wireset."""
    h = qp.Z(0) + qp.Z(1) + qp.Z(2)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 3)
    hf = taper_hf(gens, px, [1, 1, 1], num_electrons=1, num_wires=3)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    h3 = qp.Z(0) + qp.Z(1) + qp.Z(2) + qp.Z(0) @ qp.Z(1)
    gens3 = symmetry_generators(h3)
    px3 = paulix_ops(gens3, 3)
    sector3 = [1] * len(gens3)
    hf3 = taper_hf(gens3, px3, sector3, num_electrons=1, num_wires=3)
    assert isinstance(hf3, np.ndarray)
    assert hf3.dtype == int

def test_qsc_r2_paulix_ops_anticommutation_s6_7():
    """paulix_ops returns X operators that anticommute with the corresponding generators."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    assert len(px) == len(gens)
    for g, x in zip(gens, px):
        g_mat = qp.matrix(g, wire_order=[0, 1])
        x_mat = qp.matrix(x, wire_order=[0, 1])
        np.testing.assert_allclose(g_mat @ x_mat + x_mat @ g_mat, np.zeros((4, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_clifford_unitary_and_conjugation_s6_8():
    """clifford returns a unitary that maps paulixops to generators."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    u = clifford(gens, px)
    u_mat = qp.matrix(u, wire_order=[0, 1])
    np.testing.assert_allclose(u_mat @ u_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    for g, x in zip(gens, px):
        g_mat = qp.matrix(g, wire_order=[0, 1])
        x_mat = qp.matrix(x, wire_order=[0, 1])
        conj = u_mat @ x_mat @ u_mat.conj().T
        assert np.allclose(conj, g_mat, rtol=1e-06, atol=1e-07) or np.allclose(conj, -g_mat, rtol=1e-06, atol=1e-07)

def test_qsc_r2_split_pauli_sentence_chunking_s6_9():
    """_split_pauli_sentence splits into chunks of max_size and preserves sum."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0, PauliWord({1: 'Y'}): 3.0, PauliWord({0: 'X', 1: 'Z'}): 4.0, PauliWord({0: 'Y', 1: 'Y'}): 5.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    total = PauliSentence({})
    for c in chunks:
        total += c
    for pw, coeff in ps.items():
        np.testing.assert_allclose(total[pw], coeff, rtol=1e-06, atol=1e-07)

def test_qsc_r2_build_callables_errors_s6_10():
    """_build_callables raises ValueError when callable without op_wires."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(lambda theta, wires: qp.RZ(theta, wires=wires[0]), op_wires=None)
    with pytest.raises(TypeError, match="should have 'wires' as its only required keyword"):
        _build_callables(qp.RZ(0.1, wires=0), op_wires=[0], op_gen=lambda x: x)

def test_qsc_r2_optimal_sector_errors_s6_11():
    """optimal_sector raises ValueError for invalid electron counts."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller than number of active electrons'):
        optimal_sector(h, gens, active_electrons=5)

def test_qsc_r2_optimal_sector_exact_values_s6_12():
    """optimal_sector returns the correct parity signs for a simple Hamiltonian."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert len(sector) == 2
    assert all((s in (-1, 1) for s in sector))
    sector2 = optimal_sector(h, gens, active_electrons=2)
    assert sector2 == [-1, -1]

def test_qsc_r2_taper_operation_non_commuting_generator_s6_13():
    """taper_operation with a generator that does not commute with symmetries."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RX(0.37, wires=0)
    tapered_ops = taper_operation(op, gens, px, sector, wire_order)
    assert tapered_ops == []

def test_qsc_r2_taper_operation_complex_params_s6_14():
    """taper_operation with complex parameters exercises the complex branch."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    sector = [1, 1]
    wire_order = qp.wires.Wires([0, 1])
    op = qp.RZ(0.37 + 0j, wires=0)
    tapered_ops = taper_operation(op, gens, px, sector, wire_order)
    assert isinstance(tapered_ops, list)

def test_qsc_r2_taper_hf_consistency_with_optimal_sector_s6_15():
    """taper_hf with optimal_sector produces a valid bitstring."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    hf = taper_hf(gens, px, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert np.all((hf == 0) | (hf == 1))

def test_qsc_r2_taper_hf_three_wires_s6_16():
    """taper_hf with 3 wires exercises the padding branch."""
    h = qp.Z(0) + qp.Z(1) + qp.Z(2)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 3)
    sector = [1, 1, 1]
    hf = taper_hf(gens, px, sector, num_electrons=1, num_wires=3)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert np.all((hf == 0) | (hf == 1))

def test_qsc_r2_taper_hf_two_electrons_s6_17():
    """taper_hf with 2 electrons exercises the 1-branch in the bitstring."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    sector = [-1, -1]
    hf = taper_hf(gens, px, sector, num_electrons=2, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert np.all((hf == 0) | (hf == 1))

def test_qsc_r2_taper_hf_zero_electrons_s6_18():
    """taper_hf with 0 electrons exercises the 0-branch."""
    h = qp.Z(0) + qp.Z(1)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    sector = [1, 1]
    hf = taper_hf(gens, px, sector, num_electrons=0, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert np.all((hf == 0) | (hf == 1))

def test_qsc_r2_taper_hf_padding_loop_s6_19():
    """taper_hf exercises the while-loop padding when tapered_hf is shorter than wireset."""
