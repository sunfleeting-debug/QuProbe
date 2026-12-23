# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, _build_callables, _build_generator, symmetry_generators, paulix_ops, clifford, taper, optimal_sector, taper_hf, taper_operation
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires

def _make_simple_hamiltonian():
    """H2/STO-3G minimal Hamiltonian (4 qubits, 2 electrons, 2 orbitals)."""
    return qp.Hamiltonian([0.69714773, 0.69043893, 0.66454472, 0.69048078, 0.66454472, 0.69048078, 0.17618917, 0.17893358, 0.17893358, 0.12293305], [PauliWord({0: 'I', 1: 'I', 2: 'I', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'Z', 1: 'I', 2: 'I', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'I', 1: 'Z', 2: 'I', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'Z', 1: 'Z', 2: 'I', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'I', 1: 'I', 2: 'Z', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'Z', 1: 'I', 2: 'Z', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'I', 1: 'Z', 2: 'Z', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'Z', 1: 'Z', 2: 'Z', 3: 'I'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'I', 1: 'I', 2: 'I', 3: 'Z'}).operation(wire_order=Wires(range(4))), PauliWord({0: 'Z', 1: 'Z', 2: 'Z', 3: 'Z'}).operation(wire_order=Wires(range(4)))])

def test_kernel_identity_matrix_s0_1():
    """Kernel of identity matrix over Z2.
    mat is (4,4). mat.T is (4,4). pivots from (mat.T!=0).argmax(axis=0) = [0,1,2,3].
    nonpivots = setdiff1d(range(4), [0,1,2,3]) = [].
    null_vector shape = (4, 0). nullspace = null_vector.T shape = (0, 4).
    """
    mat = np.eye(4, dtype=int)
    result = _kernel(mat)
    assert result.shape == (0, 4)

def test_kernel_zero_matrix_s0_2():
    """Kernel of a zero matrix.
    mat is (3,5). mat.T is (5,3). pivots from (mat.T!=0).argmax(axis=0):
    all-zero columns -> argmax returns 0 for each, pivots=[0,0,0,0,0].
    nonpivots = setdiff1d(range(5), [0]) = [1,2,3,4].
    null_vector shape = (5, 4). nullspace = null_vector.T shape = (4, 5).
    """
    mat = np.zeros((3, 5), dtype=int)
    result = _kernel(mat)
    assert result.shape == (4, 5)
    for i in range(result.shape[0]):
        v = result[i]
        assert np.all(mat @ v % 2 == 0)

def test_kernel_single_row_s0_3():
    """Kernel of a single-row binary matrix.
    mat is (1,6). mat.T is (6,1). pivots from (mat.T!=0).argmax(axis=0):
    mat.T[:,0] = [1,0,1,0,1,0], argmax=0. pivots=[0].
    nonpivots = setdiff1d(range(6), [0]) = [1,2,3,4,5].
    null_vector shape = (6, 5). nullspace = null_vector.T shape = (5, 6).
    """
    mat = np.array([[1, 0, 1, 0, 1, 0]], dtype=int)
    result = _kernel(mat)
    assert result.shape == (5, 6)
    for i in range(result.shape[0]):
        v = result[i]
        assert np.all(mat @ v % 2 == 0)

def test_kernel_full_rank_square_s0_4():
    """Kernel of a full-rank square matrix should be trivial.
    mat is (2,2) identity. pivots=[0,1], nonpivots=[].
    null_vector shape=(2,0), nullspace shape=(0,2).
    """
    mat = np.array([[1, 0], [0, 1]], dtype=int)
    result = _kernel(mat)
    assert result.shape == (0, 2)

def test_kernel_vectors_in_nullspace_s0_5():
    """All returned nullspace vectors should satisfy mat @ v = 0 mod 2."""
    mat = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0]], dtype=int)
    result = _kernel(mat)
    for i in range(result.shape[0]):
        v = result[i]
        assert np.all(mat @ v % 2 == 0)

def test_kernel_shape_s0_6():
    """Verify the shape of the kernel result for a specific matrix.
    mat is (2,3). mat.T is (3,2).
    pivots from (mat.T!=0).argmax(axis=0):
      col0 of mat.T = [1,0], argmax=0; col1 = [0,1], argmax=1.
    pivots=[0,1], nonpivots=setdiff1d(range(3),[0,1])=[2].
    null_vector shape=(3,1), nullspace shape=(1,3).
    """
    mat = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    result = _kernel(mat)
    assert result.shape == (1, 3)
    v = result[0]
    assert np.all(mat @ v % 2 == 0)

def test_paulix_ops_returns_list_s0_7():
    """paulix_ops should return a list of PauliX operators."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    assert isinstance(ops, list)
    for op in ops:
        assert isinstance(op, qp.X)

def test_paulix_ops_count_s0_8():
    """Number of PauliX ops should equal number of generators."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    assert len(ops) == len(gens)

def test_paulix_ops_wires_unique_s0_9():
    """Each PauliX op should act on a distinct wire."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    wires = [op.wires[0] for op in ops]
    assert len(wires) == len(set(wires))

def test_clifford_is_unitary_s0_10():
    """The Clifford operator should be unitary."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    u = clifford(gens, ops)
    mat = qp.matrix(u)
    identity = np.eye(mat.shape[0])
    assert np.allclose(mat @ mat.conj().T, identity, atol=1e-08)

def test_split_pauli_sentence_single_chunk_s0_11():
    """If the PauliSentence is smaller than max_size, should yield one chunk."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_split_pauli_sentence_empty_s0_12():
    """Empty PauliSentence should yield no chunks."""
    ps = PauliSentence({})
    chunks = list(_split_pauli_sentence(ps, max_size=5))
    assert len(chunks) == 0

def test_optimal_sector_returns_list_s0_13():
    """optimal_sector should return a list of +/-1 values."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=2)
    assert isinstance(sector, list)
    for s in sector:
        assert s in [1, -1]

def test_optimal_sector_length_s0_14():
    """Length of the sector should equal number of generators."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=2)
    assert len(sector) == len(gens)

def test_optimal_sector_invalid_electrons_zero_s0_15():
    """Should raise ValueError for active_electrons < 1."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=0)

def test_optimal_sector_invalid_electrons_negative_s0_16():
    """Should raise ValueError for negative active_electrons."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=-1)

def test_optimal_sector_electrons_exceed_orbitals_s0_17():
    """Should raise ValueError when electrons > orbitals."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=10)

def test_optimal_sector_electrons_equal_orbitals_s0_18():
    """Should work when electrons == orbitals."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=4)
    assert len(sector) == len(gens)

def test_taper_hf_returns_array_s0_19():
    """taper_hf should return a numpy array of ints."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, 1]
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int

def test_taper_hf_length_s0_20():
    """Length of tapered HF should be num_qubits - num_generators."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, 1]
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert len(result) == num_qubits - len(gens)

def test_taper_hf_values_binary_s0_21():
    """All values should be 0 or 1."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, 1]
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=4)
    assert all((v in [0, 1] for v in result))

def test_build_callables_non_callable_s0_22():
    """When operation is not callable, should return it as-is."""
    op = qp.PauliX(0)
    result_op, result_gen = _build_callables(op)
    assert result_op is op
    assert result_gen is None

def test_build_callables_callable_operation_s0_23():
    """When operation is callable, should instantiate it with op_wires."""
    op = qp.RX
    result_op, result_gen = _build_callables(op, op_wires=Wires([0]))
    assert isinstance(result_op, qp.RX)

def test_build_callables_callable_without_wires_raises_s0_24():
    """Should raise ValueError when callable operation has no op_wires."""
    op = qp.RX
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(op, op_wires=None)

def test_build_callables_callable_op_gen_s0_25():
    """When op_gen is callable, should call it with wires."""
    op = qp.PauliX(0)

    def my_gen(wires):
        return PauliSentence({PauliWord({wires[0]: 'Y'}): -0.5})
    result_op, result_gen = _build_callables(op, op_wires=Wires([0]), op_gen=my_gen)
    assert result_gen is not None

def test_build_callables_callable_op_gen_bad_signature_s0_26():
    """Should raise TypeError when op_gen doesn't accept wires kwarg."""
    op = qp.PauliX(0)

    def bad_gen():
        return None
    with pytest.raises(TypeError, match='wires.*only required keyword argument'):
        _build_callables(op, op_wires=Wires([0]), op_gen=bad_gen)

def test_build_generator_rx_s0_27():
    """Should compute generator for RX gate."""
    op = qp.RX(0.5, wires=0)
    wire_order = Wires([0])
    gen = _build_generator(op, wire_order)
    assert gen is not None

def test_build_generator_ry_s0_28():
    """Should compute generator for RY gate."""
    op = qp.RY(0.5, wires=0)
    wire_order = Wires([0])
    gen = _build_generator(op, wire_order)
    assert gen is not None

def test_build_generator_rz_s0_29():
    """Should compute generator for RZ gate."""
    op = qp.RZ(0.5, wires=0)
    wire_order = Wires([0])
    gen = _build_generator(op, wire_order)
    assert gen is not None

def test_build_generator_user_provided_invalid_type_s0_30():
    """Should raise ValueError for invalid generator type."""
    op = qp.RX(0.5, wires=0)
    wire_order = Wires([0])
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order, op_gen='not_a_generator')

def test_taper_operation_returns_list_s0_31():
    """taper_operation should return a list of operations when not queuing."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, 1]
    wire_order = h.wires
    op = qp.RX(0.5, wires=0)
    result = taper_operation(op, gens, ops, sector, wire_order)
    assert isinstance(result, list)

def test_taper_operation_callable_returns_callable_s0_32():
    """When operation is callable, taper_operation should return a callable."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, 1]
    wire_order = h.wires
    result = taper_operation(qp.RX, gens, ops, sector, wire_order, op_wires=Wires([0]))
    assert callable(result)

def test_taper_operation_callable_can_be_called_s0_33():
    """The returned callable should produce a list of ops when called."""
    h = _make_simple_hamiltonian()
    gens = symmetry_generators(h)
    num_qubits = len(h.wires)
    ops = paulix_ops(gens, num_qubits)
    sector = [1, 1]
    wire_order = h.wires
    tapered_fn = taper_operation(qp.RX, gens, ops, sector, wire_order, op_wires=Wires([0]))
    result = tapered_fn(0.5)
    assert isinstance(result, list)
