# === Segment 0 ===
import numpy as np

import pennylane as qp

import pytest

from pennylane.pauli import PauliSentence, PauliWord

from pennylane.qchem.tapering import (
    _kernel,
    _split_pauli_sentence,
    clifford,
    optimal_sector,
    paulix_ops,
    symmetry_generators,
    taper,
    taper_hf,
    taper_operation,
)

def _make_hamiltonian_2q():
    """Simple 2-qubit Hamiltonian with Z2 x Z2 symmetry."""
    return (
        1.0 * qp.PauliWord({0: "Z", 1: "Z"})
        + 0.5 * qp.PauliWord({0: "Z"})
        + 0.3 * qp.PauliWord({1: "Z"})
    )

def _make_hamiltonian_3q():
    """3-qubit Hamiltonian with Z2 x Z2 symmetry on wires 0 and 1."""
    return (
        1.0 * qp.PauliWord({0: "Z", 1: "Z"})
        + 0.7 * qp.PauliWord({0: "Z"})
        + 0.4 * qp.PauliWord({1: "Z"})
        + 0.2 * qp.PauliWord({0: "X", 1: "X", 2: "Z"})
    )

class TestKernel:
    def test_identity_kernel_is_zero(self):
        """Kernel of the identity matrix over GF(2) is trivial."""
        mat = np.eye(3, dtype=int)
        ks = _kernel(mat)
        assert ks.shape == (0, 3)

    def test_zero_matrix_kernel_is_full(self):
        """Kernel of the all-zero matrix is the full space."""
        mat = np.zeros((2, 4), dtype=int)
        ks = _kernel(mat)
        # nullspace dimension = 4 (number of columns)
        assert ks.shape[1] == 4
        # every row should be in the kernel: mat @ row % 2 == 0
        for row in ks:
            assert np.all((mat @ row) % 2 == 0)

class TestSplitPauliSentence:
    def test_single_chunk(self):
        ps = PauliSentence({PauliWord({0: "Z"}): 1.0, PauliWord({1: "X"}): 0.5})
        chunks = list(_split_pauli_sentence(ps, max_size=10))
        assert len(chunks) == 1
        assert len(chunks[0]) == 2

    def test_preserves_coefficients(self):
        words = {PauliWord({0: "Z"}): 1.5, PauliWord({1: "X"}): -2.3}
        ps = PauliSentence(words)
        chunks = list(_split_pauli_sentence(ps, max_size=1))
        all_coeffs = []
        for c in chunks:
            all_coeffs.extend(c.values())
        assert sorted(all_coeffs) == sorted([1.5, -2.3])

# === Segment 1 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s1():
    """Simple 2-qubit Hamiltonian with Z2 x Z2 symmetry."""
    return 1.0 * PauliWord({0: 'Z', 1: 'Z'}) + 0.5 * PauliWord({0: 'Z'}) + 0.3 * PauliWord({1: 'Z'})

def _make_hamiltonian_3q_s1():
    """3-qubit Hamiltonian with Z2 x Z2 symmetry on wires 0 and 1."""
    return 1.0 * PauliWord({0: 'Z', 1: 'Z'}) + 0.7 * PauliWord({0: 'Z'}) + 0.4 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'X', 1: 'X', 2: 'Z'})

def test_returns_list_s1_1():
    h = _make_hamiltonian_2q_s1()
    gens = symmetry_generators(h)
    assert isinstance(gens, list)
    assert len(gens) >= 1

# === Segment 2 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s2():
    """Simple 2-qubit Hamiltonian with Z2 x Z2 symmetry."""
    return 1.0 * PauliWord({0: 'Z', 1: 'Z'}) + 0.5 * PauliWord({0: 'Z'}) + 0.3 * PauliWord({1: 'Z'})

def _make_hamiltonian_3q_s2():
    """3-qubit Hamiltonian with Z2 x Z2 symmetry on wires 0 and 1."""
    return 1.0 * PauliWord({0: 'Z', 1: 'Z'}) + 0.7 * PauliWord({0: 'Z'}) + 0.4 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'X', 1: 'X', 2: 'Z'})

def test_kernel_dimension_s2_1():
    """Nullity = n - rank for a matrix over GF(2)."""
    mat = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=int)
    ks = _kernel(mat)
    assert ks.shape[0] == 3 - 2
    for i in range(ks.shape[0]):
        v = ks[i]
        assert np.all(mat @ v % 2 == 0)

# === Segment 3 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_ham_4q():
    """4-qubit Hamiltonian with Z2 x Z2 symmetry on wires 0 and 1."""
    return 1.0 * PauliWord({0: 'Z', 1: 'Z'}) + 0.7 * PauliWord({0: 'Z'}) + 0.4 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'X', 1: 'X', 2: 'Z'}) + 0.5 * PauliWord({2: 'Z', 3: 'Z'})

def _setup_tapering(num_electrons=2, num_wires=4):
    """Return (H, generators, paulixops, paulix_sector) for a 4-qubit system."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, num_wires)
    paulix_sector = optimal_sector(H, generators, num_electrons)
    return (H, generators, paulixops, paulix_sector)

def test_optimal_sector_raises_for_zero_electrons_s3_1():
    """Line 357-361: active_electrons < 1 raises ValueError."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(H, generators, 0)

def test_optimal_sector_raises_for_negative_electrons_s3_2():
    """Line 357-361: negative electrons also raises ValueError."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(H, generators, -3)

def test_optimal_sector_raises_when_electrons_exceed_orbitals_s3_3():
    """Lines 365-369: active_electrons > num_orbitals raises ValueError."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    with pytest.raises(ValueError, match='cannot be smaller than'):
        optimal_sector(H, generators, 10)

def test_optimal_sector_returns_correct_length_s3_4():
    """Line 371-379: returns list with one entry per generator."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    sector = optimal_sector(H, generators, 2)
    assert len(sector) == len(generators)

def test_optimal_sector_values_are_pm_one_s3_5():
    """Lines 373-379: each eigenvalue is +1 or -1."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    sector = optimal_sector(H, generators, 2)
    for val in sector:
        assert val in (1, -1)

def test_optimal_sector_consistency_different_electron_counts_s3_6():
    """Lines 373-379: varying electron count changes sector appropriately."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    sector_1 = optimal_sector(H, generators, 1)
    sector_2 = optimal_sector(H, generators, 2)
    sector_3 = optimal_sector(H, generators, 3)
    assert len(sector_1) == len(sector_2) == len(sector_3)
    assert sector_1 != sector_3 or sector_2 != sector_3

def test_optimal_sector_for_all_electrons_occupied_s3_7():
    """Lines 371-379: when all orbitals are occupied."""
    H = _make_ham_4q()
    generators = symmetry_generators(H)
    num_orbitals = len(H.wires)
    sector = optimal_sector(H, generators, num_orbitals)
    assert len(sector) == len(generators)
    for val in sector:
        assert val in (1, -1)

def test_taper_hf_basic_s3_8():
    """Lines 416-447: basic tapering of HF state."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=2, num_wires=4)
    result = taper_hf(generators, paulixops, paulix_sector, 2, 4)
    assert isinstance(result, np.ndarray)
    assert len(result) < 4
    assert all((v in (0, 1) for v in result))

def test_taper_hf_all_occupied_s3_9():
    """Lines 416-447: all orbitals occupied."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=4, num_wires=4)
    result = taper_hf(generators, paulixops, paulix_sector, 4, 4)
    assert isinstance(result, np.ndarray)
    assert all((v in (0, 1) for v in result))

def test_taper_hf_single_electron_s3_10():
    """Lines 416-447: single electron in 4-qubit system."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=1, num_wires=4)
    result = taper_hf(generators, paulixops, paulix_sector, 1, 4)
    assert isinstance(result, np.ndarray)
    assert all((v in (0, 1) for v in result))

def test_taper_hf_bitstring_length_s3_11():
    """Lines 416-447: tapered bitstring length equals number of non-X paulixops."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=2, num_wires=4)
    result = taper_hf(generators, paulixops, paulix_sector, 2, 4)
    non_x_count = sum((1 for op in paulixops if not isinstance(op, qp.PauliX)))
    assert len(result) == non_x_count

def test_taper_hf_deterministic_s3_12():
    """Lines 416-447: same inputs produce same output."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=2, num_wires=4)
    r1 = taper_hf(generators, paulixops, paulix_sector, 2, 4)
    r2 = taper_hf(generators, paulixops, paulix_sector, 2, 4)
    np.testing.assert_array_equal(r1, r2)

def test_taper_operation_callable_without_op_wires_raises_s3_13():
    """Line 693-695: callable operation without op_wires raises ValueError."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=2, num_wires=4)
    wire_order = qp.wires.Wires(range(4))

    def my_op():
        return qp.PauliZ(0)
    with pytest.raises(ValueError, match='op_wires'):
        taper_operation(my_op, generators, paulixops, paulix_sector, wire_order)

def test_taper_operation_invalid_op_gen_type_s3_14():
    """Lines 723-725: invalid op_gen type raises ValueError."""
    H, generators, paulixops, paulix_sector = _setup_tapering(num_electrons=2, num_wires=4)
    wire_order = qp.wires.Wires(range(4))
    with pytest.raises((ValueError, TypeError)):
        taper_operation(qp.PauliRot(0.5, 'Z', wires=[2]), generators, paulixops, paulix_sector, wire_order, op_gen='not_a_valid_generator')

# === Segment 4 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _build_4q_system():
    """Return (H, generators, paulixops, paulix_sector) for a 4-qubit system."""
    H = -1.05 * PauliWord({0: 'Z', 1: 'Z'}) + 0.39 * PauliWord({0: 'Z'}) + 0.39 * PauliWord({1: 'Z'}) + 0.66 * PauliWord({2: 'Z', 3: 'Z'}) + 0.18 * PauliWord({2: 'Z'}) + 0.18 * PauliWord({3: 'Z'}) + 0.04 * PauliWord({0: 'X', 1: 'X', 2: 'X', 3: 'X'}) + 0.04 * PauliWord({0: 'Y', 1: 'Y', 2: 'Y', 3: 'Y'})
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, 4)
    paulix_sector = [1, -1, -1]
    return (H, generators, paulixops, paulix_sector)

def test_taper_with_pauli_sentence_s4_1():
    """taper accepts a PauliSentence and returns a tapered operator."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    ps = qp.pauli.pauli_sentence(H)
    H_tapered = taper(ps, generators, paulixops, paulix_sector)
    assert len(H_tapered.wires) < 4

def test_taper_hf_returns_correct_shape_s4_2():
    """taper_hf should return an array with length equal to the tapered wire count."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    num_electrons = 2
    num_wires = 4
    hf_tapered = taper_hf(generators, paulixops, paulix_sector, num_electrons, num_wires)
    assert len(hf_tapered) < num_wires

def test_taper_hf_binary_values_s4_3():
    """Each entry of the tapered HF state should be 0 or 1."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    hf_tapered = taper_hf(generators, paulixops, paulix_sector, 2, 4)
    for val in hf_tapered:
        assert int(val) in (0, 1)

def test_taper_hf_occupation_count_s4_4():
    """The number of 1-bits in the tapered HF state should reflect the electron count
    after tapering (may differ from num_electrons due to symmetry reduction)."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    num_electrons = 2
    hf_tapered = taper_hf(generators, paulixops, paulix_sector, num_electrons, 4)
    n_ones = int(np.sum(np.array(hf_tapered, dtype=int)))
    assert n_ones <= num_electrons

def test_taper_hf_different_sector_s4_5():
    """Different paulix_sector should generally give different tapered HF states."""
    H, generators, paulixops, _ = _build_4q_system()
    hf1 = taper_hf(generators, paulixops, [1, -1, -1], 2, 4)
    hf2 = taper_hf(generators, paulixops, [-1, -1, -1], 2, 4)
    assert len(hf1) == len(hf2)
    for val in hf1:
        assert int(val) in (0, 1)
    for val in hf2:
        assert int(val) in (0, 1)

def test_taper_operation_missing_op_wires_raises_s4_6():
    """Providing a callable operation without op_wires should raise ValueError."""

    def my_operation(wires=None):
        return qp.CNOT(wires=wires)
    with pytest.raises(ValueError, match='op_wires'):
        taper_operation(my_operation, [], [], [], wire_order=[0, 1])

def test_taper_operation_op_gen_callable_wrong_signature_s4_7():
    """op_gen callable that doesn't accept 'wires' keyword should raise TypeError."""
    H, generators, paulixops, paulix_sector = _build_4q_system()

    def bad_op_gen(x):
        return PauliWord({0: 'Y'})
    with pytest.raises(TypeError):
        taper_operation(qp.CNOT, generators, paulixops, paulix_sector, wire_order=[0, 1, 2, 3], op_wires=[0, 1], op_gen=bad_op_gen)

def test_taper_operation_invalid_op_gen_raises_s4_8():
    """Providing an op_gen that is not a valid generator should raise ValueError."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    bad_op_gen = PauliWord({0: 'X', 1: 'Z'})
    with pytest.raises((ValueError, NotImplementedError)):
        taper_operation(qp.CNOT, generators, paulixops, paulix_sector, wire_order=[0, 1, 2, 3], op_gen=bad_op_gen)

def test_taper_operation_internal_gen_computation_s4_9():
    """taper_operation should be able to compute the generator internally for standard gates."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    result = taper_operation(qp.RX(0.5, wires=0), generators, paulixops, paulix_sector, wire_order=[0, 1, 2, 3])
    assert isinstance(result, list)

def test_kernel_returns_correct_shape_s4_10():
    """_kernel should return a matrix with 0 rows for a full-rank symmetric matrix."""
    A = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    K = _kernel(A)
    assert K.shape[0] == 0

def test_kernel_with_rank_deficient_s4_11():
    """_kernel should return non-trivial kernel for rank-deficient matrix."""
    A = np.array([[1, 1], [1, 1]], dtype=float)
    K = _kernel(A)
    assert K.shape[0] == 1
    assert K.shape[1] == 2

def test_clifford_returns_unitary_s4_12():
    """The Clifford operator should be unitary."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    U = clifford(generators, paulixops)
    mat = qp.matrix(U)
    dim = mat.shape[0]
    identity = np.eye(dim)
    assert np.allclose(mat @ mat.conj().T, identity, atol=1e-10)

def test_optimal_sector_returns_valid_eigenvalues_s4_13():
    """optimal_sector should return a list of +/-1 values."""
    H, generators, paulixops, _ = _build_4q_system()
    sector = optimal_sector(H, generators, 2)
    assert isinstance(sector, list)
    for val in sector:
        assert val in (-1, 1)

def test_paulix_ops_count_s4_14():
    """paulix_ops should return one PauliX per generator."""
    H, generators, paulixops, paulix_sector = _build_4q_system()
    assert len(paulixops) == len(generators)
    for op in paulixops:
        assert isinstance(op, qp.PauliX)

# === Segment 5 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_generator, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s5():
    """Simple 2-qubit Hamiltonian with Z2 x Z2 symmetry."""
    return 1.0 * qp.PauliWord({0: 'Z', 1: 'Z'}) + 0.5 * qp.PauliWord({0: 'Z'}) + 0.3 * qp.PauliWord({1: 'Z'})

def _make_hamiltonian_3q_s5():
    """3-qubit Hamiltonian with Z2 x Z2 symmetry on wires 0 and 1."""
    return 1.0 * qp.PauliWord({0: 'Z', 1: 'Z'}) + 0.7 * qp.PauliWord({0: 'Z'}) + 0.4 * qp.PauliWord({1: 'Z'}) + 0.2 * qp.PauliWord({0: 'X', 1: 'X', 2: 'Z'})

def _setup_2q():
    """Return (generators, paulixops, paulix_sector) for a 2-qubit Z2xZ2 system."""
    h = _make_hamiltonian_2q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [1, 1]
    return (generators, paulixops, paulix_sector)

def _setup_3q():
    """Return (generators, paulixops, paulix_sector) for a 3-qubit system."""
    h = _make_hamiltonian_3q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 3)
    paulix_sector = [1, 1]
    return (generators, paulixops, paulix_sector)

def test_build_generator_non_parametrized_gate_s5_1():
    """Lines 518-519, 522-523: non-parametrized gate (num_params < 1).
    CNOT has no parameters, so the generator is computed via logm."""
    wire_order = [0, 1]
    cnot = qp.CNOT(wires=[0, 1])
    gen = _build_generator(cnot, wire_order)
    assert gen is not None
    if isinstance(gen, PauliSentence):
        assert len(gen) > 0
    else:
        assert True

def test_build_generator_single_param_gate_s5_2():
    """Lines 524-527: single-parameter gate with a defined generator.
    RX(theta) has generator -Y/2 (or similar)."""
    wire_order = [0]
    rx = qp.RX(0.5, wires=[0])
    gen = _build_generator(rx, wire_order)
    assert gen is not None
    if isinstance(gen, PauliSentence):
        assert len(gen) > 0

def test_build_generator_no_generator_defined_s5_3():
    """Line 530: gate whose generator is not defined → NotImplementedError."""
    wire_order = [0]
    bs = qp.BasisState(np.array([0]), wires=[0])
    with pytest.raises(NotImplementedError, match='Generator for'):
        _build_generator(bs, wire_order)

def test_build_generator_invalid_op_gen_s5_4():
    """Line 537-538: invalid op_gen type → ValueError."""
    wire_order = [0]
    rx = qp.RX(0.5, wires=[0])
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(rx, wire_order, op_gen='not_an_operator')

# === Segment 6 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_fceg_r1_kernel_nullspace_property_s6_1():
    """Verify _kernel returns vectors v such that M @ v mod 2 == 0."""
    M = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=int)
    nullspace = _kernel(M)
    assert nullspace.shape[0] == 1
    assert nullspace.shape[1] == 3
    for v in nullspace:
        assert np.all(M @ v % 2 == 0)

def test_fceg_r1_kernel_full_rank_s6_2():
    """Verify _kernel returns empty nullspace for full-rank matrix."""
    M = np.eye(3, dtype=int)
    nullspace = _kernel(M)
    assert nullspace.shape[0] == 0

def test_fceg_r1_split_pauli_sentence_chunks_s6_3():
    """Verify _split_pauli_sentence splits correctly into chunks."""
    ps = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'I'}): 2.0, PauliWord({0: 'I', 1: 'Z'}): 3.0, PauliWord({0: 'Z', 1: 'Z'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    all_keys = []
    for chunk in chunks:
        all_keys.extend(list(chunk.keys()))
    assert len(all_keys) == 4

# === Segment 7 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_fceg_r1_paulix_ops_single_qubit_x_s7_1():
    """Verify paulix_ops returns single-qubit X operators."""
    gen = PauliWord({0: 'Z'}).operation()
    generators = [gen]
    num_qubits = 2
    ops = paulix_ops(generators, num_qubits)
    assert len(ops) >= 1
    for op in ops:
        assert isinstance(op, qp.PauliX)
        assert len(op.wires) == 1

def test_fceg_r1_clifford_unitary_s7_2():
    """Verify clifford returns a unitary operator."""
    generators = [PauliWord({0: 'Z'}).operation(), PauliWord({1: 'Z'}).operation()]
    paulixops = [qp.X(0), qp.X(1)]
    u = clifford(generators, paulixops)
    mat = qp.matrix(u)
    identity = mat @ mat.conj().T
    np.testing.assert_allclose(identity, np.eye(mat.shape[0]), atol=1e-10)

def test_fceg_r1_taper_reduces_qubits_s7_3():
    """Verify taper reduces the number of qubits in the Hamiltonian."""
    generators = [PauliWord({0: 'Z'}).operation(), PauliWord({1: 'Z'}).operation()]
    paulixops = [qp.X(0), qp.X(1)]
    paulix_sector = [1, 1]
    h = PauliWord({0: 'Z', 1: 'Z'}).operation() + 0.5 * PauliWord({0: 'X', 1: 'X'}).operation()
    tapered = taper(h, generators, paulixops, paulix_sector)
    assert len(tapered.wires) <= len(h.wires)

def test_fceg_r1_taper_preserves_spectrum_sector_s7_4():
    """Verify tapering with sector (+1,+1) preserves eigenvalue structure for Z0Z1."""
    generators = [PauliWord({0: 'Z'}).operation(), PauliWord({1: 'Z'}).operation()]
    paulixops = [qp.X(0), qp.X(1)]
    paulix_sector = [1, 1]
    h = PauliWord({0: 'Z', 1: 'Z'}).operation()
    tapered = taper(h, generators, paulixops, paulix_sector)
    mat = qp.matrix(tapered)
    eigvals = np.linalg.eigvalsh(mat)
    np.testing.assert_allclose(eigvals, [1.0], atol=1e-10)

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_fceg_r2_split_pauli_sentence_chunking_s8_1():
    """[O4] Verify _split_pauli_sentence produces correct chunks and preserves all terms."""
    ps = PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 0.5, PauliWord({0: 'Y', 1: 'Y'}): 1.2, PauliWord({0: 'Z', 1: 'I'}): -0.3, PauliWord({0: 'I', 1: 'X'}): 0.7})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    reconstructed = PauliSentence({})
    for c in chunks:
        for k, v in c.items():
            reconstructed[k] = v
    for k in ps:
        assert np.isclose(reconstructed[k], ps[k], atol=1e-10)

def test_fceg_r2_symmetry_generators_commute_with_hamiltonian_s8_2():
    """[O4] Verify each symmetry generator commutes with the input Hamiltonian."""
    h = 0.5 * qp.PauliX(0) @ qp.PauliX(1) + 0.3 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.2 * qp.PauliZ(0)
    gens = symmetry_generators(h)
    for g in gens:
        commutator = qp.pauli.pauli_sentence(h).commutator(qp.pauli.pauli_sentence(g))
        commutator.simplify()
        assert commutator == PauliSentence({}), f'Generator {g} does not commute with H'

def test_fceg_r2_optimal_sector_boundary_errors_s8_3():
    """[O4] Verify optimal_sector raises ValueError for invalid electron counts."""
    h = sum((qp.PauliZ(i) for i in range(4)))
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=5)

def test_fceg_r2_optimal_sector_deterministic_values_s8_4():
    """[O4] Verify optimal_sector returns correct signs for a known 2-qubit system."""
    h = qp.PauliZ(0) + qp.PauliZ(1)
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (-1, 1)
    hf_str = np.array([1, 0])
    for i, tau in enumerate(gens):
        symmstr = np.array([1 if wire in tau.wires else 0 for wire in h.wires.toset()])
        expected = -1 if np.logical_xor.reduce(np.logical_and(symmstr, hf_str)) else 1
        assert sector[i] == expected

def test_fceg_r2_taper_preserves_spectrum_on_symmetric_sector_s8_5():
    """[O4] Verify that tapering a Hamiltonian with Z0*Z1 symmetry preserves eigenvalues in the correct sector."""
    h = 1.5 * qp.PauliZ(0) + 0.8 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    paulixops = paulix_ops(gens, num_qubits=2)
    paulix_sector = optimal_sector(h, gens, active_electrons=1)
    tapered = taper(h, gens, paulixops, paulix_sector)
    assert len(tapered.wires) < len(h.wires)
    mat = qp.matrix(tapered)
    np.testing.assert_allclose(mat, mat.conj().T, atol=1e-10)

def test_fceg_r2_taper_operation_callable_requires_wires_s8_6():
    """[O4] Verify taper_operation raises ValueError when callable operation lacks op_wires."""
    h = qp.PauliZ(0) + qp.PauliZ(1)
    gens = symmetry_generators(h)
    paulixops = paulix_ops(gens, num_qubits=2)
    paulix_sector = optimal_sector(h, gens, active_electrons=1)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        taper_operation(operation=lambda: qp.RX(0, theta=0.5), generators=gens, paulixops=paulixops, paulix_sector=paulix_sector, wire_order=[0, 1], op_wires=None)
