# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _simple_hamiltonian():
    """H2-like Hamiltonian with Z2 symmetries (4 qubits)."""
    return -1.0523732457727275 * qp.Identity(wires=[0, 1, 2, 3]) + 0.3979374248431804 * qp.Z(0) - 0.3979374248431804 * qp.Z(1) - 0.3979374248431804 * qp.Z(2) + 0.3979374248431804 * qp.Z(3) + 0.18093119978423156 * qp.X(0) @ qp.X(1) + 0.18093119978423156 * qp.Y(0) @ qp.Y(1) - 0.22575348172557347 * qp.X(1) @ qp.X(2) - 0.22575348172557347 * qp.Y(1) @ qp.Y(2) + 0.17218393261915543 * qp.X(2) @ qp.X(3) + 0.17218393261915543 * qp.Y(2) @ qp.Y(3) + 0.16620390581719227 * qp.Z(0) @ qp.Z(1) - 0.16620390581719227 * qp.Z(0) @ qp.Z(2) - 0.16620390581719227 * qp.Z(1) @ qp.Z(3) + 0.16620390581719227 * qp.Z(2) @ qp.Z(3) - 0.16620390581719227 * qp.Z(0) @ qp.Z(3) + 0.1209126325507475 * qp.Z(1) @ qp.Z(2)

def _trivial_hamiltonian():
    """Simple 2-qubit Hamiltonian with no symmetries."""
    return 1.0 * qp.X(0) @ qp.Z(1) + 0.5 * qp.Z(0) + 0.3 * qp.Z(1)

def _single_qubit_hamiltonian():
    """Single-qubit Hamiltonian."""
    return 1.0 * qp.Z(0) + 0.5 * qp.X(0)

def test_kernel_identity_matrix_s0_1_s0_1():
    """Kernel of the identity matrix over GF(2) is trivial (no null vectors)."""
    mat = np.eye(4, dtype=int)
    result = _kernel(mat)
    assert result.shape[0] == 0

def test_kernel_known_matrix_s0_2_s0_2():
    """Test kernel of a known matrix."""
    mat = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=int)
    result = _kernel(mat)
    assert result.shape[0] == 1
    for row_idx in range(result.shape[0]):
        v = result[row_idx]
        assert np.all(mat @ v % 2 == 0)

def test_symmetry_generators_returns_list_s0_3_s0_3():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    assert isinstance(gens, list)

def test_symmetry_generators_are_operators_s0_4_s0_4():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    for g in gens:
        assert isinstance(g, qp.operation.Operator)

def test_symmetry_generators_commute_with_hamiltonian_s0_5_s0_5():
    """Each generator should commute with the Hamiltonian."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    h_ps = pauli_sentence(h)
    for g in gens:
        g_ps = pauli_sentence(g)
        commutator = h_ps.commutator(g_ps)
        commutator.simplify()
        assert commutator == PauliSentence({})

def test_symmetry_generators_single_qubit_s0_6_s0_6():
    """Single qubit Hamiltonian should return a list."""
    h = _single_qubit_hamiltonian()
    gens = symmetry_generators(h)
    assert isinstance(gens, list)

def test_paulix_ops_returns_list_s0_7_s0_7():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    assert isinstance(ops, list)

def test_paulix_ops_are_x_operators_s0_8_s0_8():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    for op in ops:
        assert isinstance(op, qp.X)

def test_paulix_ops_count_matches_generators_s0_9_s0_9():
    """Number of paulix ops should equal number of generators."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    assert len(ops) == len(gens)

def test_paulix_ops_have_valid_wires_s0_10_s0_10():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    for op in ops:
        assert op.wires[0] in range(num_qubits)

def test_clifford_returns_operator_s0_11_s0_11():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    u = clifford(gens, ops)
    assert isinstance(u, qp.operation.Operator)

def test_clifford_is_unitary_s0_12_s0_12():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    u = clifford(gens, ops)
    mat = qp.matrix(u, wire_order=range(num_qubits))
    identity = np.eye(mat.shape[0])
    np.testing.assert_allclose(mat @ mat.conj().T, identity, atol=1e-08)

def test_split_pauli_sentence_single_chunk_s0_13_s0_13():
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 0.5})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_split_pauli_sentence_exact_split_s0_14_s0_14():
    terms = {PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0}
    ps = PauliSentence(terms)
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_split_pauli_sentence_empty_s0_15_s0_15():
    ps = PauliSentence({})
    chunks = list(_split_pauli_sentence(ps, max_size=5))
    assert len(chunks) == 0

def test_taper_reduces_qubits_s0_16_s0_16():
    """Tapering should reduce the number of qubits."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    tapered_h = taper(h, gens, ops, sector)
    assert len(tapered_h.wires) < num_qubits

def test_taper_returns_operator_s0_17_s0_17():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    tapered_h = taper(h, gens, ops, sector)
    assert isinstance(tapered_h, qp.operation.Operator)

def test_taper_sector_mixed_s0_18_s0_18():
    """Tapering with mixed sector values."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, -1] * (len(gens) // 2)
    if len(gens) % 2 == 1:
        sector.append(1)
    tapered_h = taper(h, gens, ops, sector)
    assert isinstance(tapered_h, qp.operation.Operator)

def test_optimal_sector_returns_list_s0_19_s0_19():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=2)
    assert isinstance(sector, list)
    for val in sector:
        assert val in (1, -1)

def test_optimal_sector_length_matches_generators_s0_20_s0_20():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=2)
    assert len(sector) == len(gens)

def test_optimal_sector_invalid_electrons_zero_s0_21_s0_21():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=0)

def test_optimal_sector_invalid_electrons_negative_s0_22_s0_22():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=-1)

def test_optimal_sector_electrons_exceed_orbitals_s0_23_s0_23():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=10)

def test_taper_hf_returns_numpy_array_s0_24_s0_24():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert isinstance(result, np.ndarray)

def test_taper_hf_result_is_binary_s0_25_s0_25():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert all((v in (0, 1) for v in result))

def test_taper_hf_result_dtype_int_s0_26_s0_26():
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert np.issubdtype(result.dtype, np.integer)

def test_taper_hf_result_length_s0_27_s0_27():
    """Result length should be at most num_qubits."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert len(result) <= num_qubits

def test_build_callables_non_callable_operation_s0_28_s0_28():
    op = qp.RX(0.5, wires=0)
    result_op, result_gen = _build_callables(op)
    assert result_op is op
    assert result_gen is None

def test_build_callables_callable_without_wires_raises_s0_29_s0_29():
    op = qp.RX
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(op, op_wires=None)

def test_build_callables_callable_with_wires_s0_30_s0_30():
    op = qp.RX
    result_op, result_gen = _build_callables(op, op_wires=qp.wires.Wires(0))
    assert isinstance(result_op, qp.RX)

def test_build_generator_parametrized_gate_s0_31_s0_31():
    op = qp.RX(0.5, wires=0)
    wire_order = Wires(0)
    gen = _build_generator(op, wire_order)
    assert gen is not None

def test_build_generator_non_parametrized_gate_s0_32_s0_32():
    op = qp.X(0)
    wire_order = Wires(0)
    gen = _build_generator(op, wire_order)
    assert gen is not None

def test_build_generator_provided_op_gen_s0_33_s0_33():
    op = qp.RX(0.5, wires=0)
    wire_order = Wires(0)
    op_gen = op.generator()
    gen = _build_generator(op, wire_order, op_gen=op_gen)
    assert gen is not None

def test_build_generator_invalid_op_gen_raises_s0_34_s0_34():
    op = qp.RX(0.5, wires=0)
    wire_order = Wires(0)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order, op_gen='not_an_operator')

def test_taper_operation_rx_s0_35_s0_35():
    """Taper an RX gate and verify it returns a list of operations."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    wire_order = list(range(num_qubits))
    op = qp.RX(0.5, wires=0)
    result = taper_operation(op, gens, ops, sector, wire_order)
    assert isinstance(result, list)

def test_taper_operation_callable_s0_36_s0_36():
    """When operation is callable, should return a function."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    wire_order = list(range(num_qubits))
    result = taper_operation(qp.RX, gens, ops, sector, wire_order, op_wires=qp.wires.Wires(0))
    assert callable(result)

def test_taper_operation_callable_invocation_s0_37_s0_37():
    """The returned callable should produce operations when called."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1] * len(gens)
    wire_order = list(range(num_qubits))
    tapered_fn = taper_operation(qp.RX, gens, ops, sector, wire_order, op_wires=qp.wires.Wires(0))
    result = tapered_fn(0.5)
    assert isinstance(result, list)

def test_full_tapering_pipeline_s0_38_s0_38():
    """Run the full tapering pipeline and verify consistency."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered_h = taper(h, gens, ops, sector)
    assert len(tapered_h.wires) < num_qubits
    assert isinstance(tapered_h, qp.operation.Operator)

def test_full_tapering_with_hf_s0_39_s0_39():
    """Run tapering and taper_hf together."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered_h = taper(h, gens, ops, sector)
    hf_state = taper_hf(gens, ops, sector, num_electrons=2, num_wires=num_qubits)
    assert len(tapered_h.wires) < num_qubits
    assert isinstance(hf_state, np.ndarray)

def test_taper_operation_in_pipeline_s0_40_s0_40():
    """Use taper_operation within a tapering pipeline."""
    h = _simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = optimal_sector(h, gens, active_electrons=2)
    wire_order = list(range(num_qubits))
    op = qp.RX(0.5, wires=0)
    result = taper_operation(op, gens, ops, sector, wire_order)
    assert isinstance(result, list)
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation, PAULI_SENTENCE_MEMORY_SPLITTING_SIZE

def test_kernel_identity_matrix_s1_1_s0_41():
    """Kernel of the identity matrix over GF(2) should be the zero matrix."""
    mat = np.eye(3, dtype=int)
    result = _kernel(mat)
    assert result.shape[0] == 0 or np.all(result == 0)

def test_kernel_zero_matrix_s1_2_s0_42():
    """Kernel of a zero matrix should return the full space."""
    mat = np.zeros((2, 4), dtype=int)
    result = _kernel(mat)
    assert result.shape[1] == 4

def test_kernel_single_row_s1_3_s0_43():
    """Kernel of a single-row binary matrix."""
    mat = np.array([[1, 0, 1]], dtype=int)
    result = _kernel(mat)
    assert np.all(mat @ result.T % 2 == 0)

def test_paulix_ops_single_generator_s1_4_s0_44():
    """paulix_ops with a single Z generator should find X ops."""
    gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    result = paulix_ops([gen], 2)
    assert isinstance(result, list)

def test_split_pauli_sentence_small_s1_5_s0_45():
    """Splitting a small PauliSentence should yield one chunk."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 0.5})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_split_pauli_sentence_exact_boundary_s1_6_s0_46():
    """Splitting at exact boundary should yield correct number of chunks."""
    ps = PauliSentence({PauliWord({i: 'X'}): 1.0 for i in range(6)})
    chunks = list(_split_pauli_sentence(ps, max_size=3))
    assert len(chunks) == 2
    assert all((len(c) == 3 for c in chunks))

def test_split_pauli_sentence_uneven_s1_7_s0_47():
    """Splitting with remainder should produce a smaller last chunk."""
    ps = PauliSentence({PauliWord({i: 'Z'}): 1.0 for i in range(7)})
    chunks = list(_split_pauli_sentence(ps, max_size=3))
    assert len(chunks) == 3
    assert len(chunks[-1]) == 1

def test_split_pauli_sentence_max_size_one_s1_8_s0_48():
    """max_size=1 should yield one chunk per element."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 2.0})
    chunks = list(_split_pauli_sentence(ps, max_size=1))
    assert len(chunks) == 2

def test_optimal_sector_zero_electrons_raises_s1_9_s0_49():
    """optimal_sector should raise ValueError for active_electrons < 1."""
    h = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, [], active_electrons=0)

def test_optimal_sector_negative_electrons_raises_s1_10_s0_50():
    """optimal_sector should raise ValueError for negative electrons."""
    h = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, [], active_electrons=-1)

def test_optimal_sector_electrons_exceed_orbitals_raises_s1_11_s0_51():
    """optimal_sector should raise ValueError when electrons > orbitals."""
    h = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, [], active_electrons=5)

def test_optimal_sector_no_generators_s1_12_s0_52():
    """optimal_sector with no generators should return empty list."""
    h = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 0.5})
    result = optimal_sector(h, [], active_electrons=1)
    assert result == []

def test_optimal_sector_with_generators_s1_13_s0_53():
    """optimal_sector with generators should return +/-1 values."""
    h = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 0.5})
    gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    result = optimal_sector(h, [gen], active_electrons=1)
    assert len(result) == 1
    assert result[0] in [-1, 1]

def test_build_callables_no_callable_s1_14_s0_54():
    """_build_callables with non-callable operation should return as-is."""
    op = qp.PauliX(0)
    result_op, result_gen = _build_callables(op, op_wires=None, op_gen=None)
    assert result_op is op
    assert result_gen is None

def test_build_callables_callable_without_wires_raises_s1_15_s0_55():
    """_build_callables should raise ValueError if callable but no op_wires."""

    def my_op():
        return qp.PauliX(0)
    my_op.num_params = 0
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(my_op, op_wires=None, op_gen=None)

def test_build_callables_callable_operation_s1_16_s0_56():
    """_build_callables should instantiate a callable operation."""

    def my_op(*params, wires=None):
        return qp.PauliRot(params[0], 'X', wires=wires)
    my_op.num_params = 1
    result_op, result_gen = _build_callables(my_op, op_wires=Wires([0]), op_gen=None)
    assert isinstance(result_op, qp.PauliRot)

def test_build_callables_callable_op_gen_s1_17_s0_57():
    """_build_callables should call op_gen with wires."""

    def my_gen(wires=None):
        return PauliSentence({PauliWord({wires[0]: 'Z'}): 1.0})
    op = qp.PauliX(0)
    result_op, result_gen = _build_callables(op, op_wires=Wires([0]), op_gen=my_gen)
    assert result_op is op
    assert isinstance(result_gen, PauliSentence)

def test_build_callables_op_gen_bad_signature_raises_s1_18_s0_58():
    """_build_callables should raise TypeError if op_gen doesn't accept wires kwarg."""

    def my_gen():
        return PauliSentence({})
    op = qp.PauliX(0)
    with pytest.raises(TypeError, match='wires.*only required keyword argument'):
        _build_callables(op, op_wires=Wires([0]), op_gen=my_gen)

def test_build_generator_non_parametrized_s1_19_s0_59():
    """_build_generator for a non-parametrized gate should compute generator."""
    op = qp.PauliX(0)
    wire_order = Wires([0])
    result = _build_generator(op, wire_order, op_gen=None)
    assert result is not None

def test_build_generator_parametrized_with_generator_method_s1_20_s0_60():
    """_build_generator for RX should use the .generator() method."""
    op = qp.RX(0.5, wires=0)
    wire_order = Wires([0])
    result = _build_generator(op, wire_order, op_gen=None)
    assert result is not None

def test_build_generator_invalid_op_gen_raises_s1_21_s0_61():
    """_build_generator should raise ValueError for invalid op_gen type."""
    op = qp.RX(0.5, wires=0)
    wire_order = Wires([0])
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order, op_gen='not_an_operator')

def test_build_generator_wrong_op_gen_raises_s1_22_s0_62():
    """_build_generator should raise ValueError if op_gen doesn't match operation."""
    op = qp.RX(0.5, wires=0)
    wire_order = Wires([0])
    wrong_gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=wrong_gen)

def test_taper_operation_basic_s1_23_s0_63():
    """taper_operation with a commuting generator should taper."""
    op = qp.RX(0.5, wires=0)
    gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    paulix = [qp.X(0)]
    sector = [1]
    wire_order = Wires([0])
    result = taper_operation(op, [gen], paulix, sector, wire_order)
    assert isinstance(result, list)

def test_taper_operation_callable_s1_24_s0_64():
    """taper_operation with a callable should return a function."""

    def my_op(*params, wires=None):
        return qp.RX(params[0], wires=wires)
    my_op.num_params = 1
    gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    paulix = [qp.X(0)]
    sector = [1]
    wire_order = Wires([0])
    result = taper_operation(my_op, [gen], paulix, sector, wire_order, op_wires=Wires([0]))
    assert callable(result)

def test_memory_splitting_size_is_positive_s1_25_s0_65():
    """The memory splitting constant should be a positive integer."""
    assert PAULI_SENTENCE_MEMORY_SPLITTING_SIZE > 0
    assert isinstance(PAULI_SENTENCE_MEMORY_SPLITTING_SIZE, int)

# === Segment 1 ===
import pennylane as qp
from pennylane.qchem.tapering import _build_callables

def test_build_callables_callable_operation_uses_1_0_param_s1_1():
    """_build_callables should instantiate a callable operation with parameter 1.0."""

    def my_op(*params, wires=None):
        return qp.RX(params[0], wires=wires)
    my_op.num_params = 1
    result_op, result_gen = _build_callables(my_op, op_wires=qp.wires.Wires([0]))
    assert result_op.data[0] == 1.0
