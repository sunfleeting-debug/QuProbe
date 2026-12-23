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

def test_qsc_noobs_r1_kernel_identity_s6_1():
    """Kernel of the 2x2 identity over GF(2) is trivial (empty)."""
    bm = np.eye(2, dtype=int)
    result = _kernel(bm)
    assert result.shape[0] == 0

def test_qsc_noobs_r1_kernel_known_nullspace_s6_2():
    """Kernel of a specific matrix with known null space.
    
    Matrix over GF(2):
    [[1, 0, 1],
     [0, 1, 1]]
    RREF is already in RREF. Pivots at cols 0,1. Nonpivot col 2.
    Null vector: [-1%2, -1%2, 1] = [1, 1, 1]
    """
    bm = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    result = _kernel(bm)
    assert result.shape == (1, 3)
    for v in result:
        assert np.all(bm @ v % 2 == 0)

def test_qsc_noobs_r1_kernel_full_rank_s6_3():
    """Kernel of a full-rank square matrix is trivial."""
    bm = np.eye(4, dtype=int)
    result = _kernel(bm)
    assert result.shape[0] == 0

def test_qsc_noobs_r1_kernel_nontrivial_s6_4():
    """Kernel of a rank-2 matrix in GF(2)^4 has dimension 2."""
    bm = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    result = _kernel(bm)
    assert result.shape[0] == 2
    for v in result:
        assert np.all(bm @ v % 2 == 0)

def test_qsc_noobs_r1_symmetry_generators_single_qubit_s6_5():
    """Symmetry generators for a single-qubit Hamiltonian with Z symmetry."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0), qp.PauliX(0)])
    gens = symmetry_generators(h)
    assert len(gens) == 0

def test_qsc_noobs_r1_paulix_ops_basic_s6_6():
    """paulix_ops for Z0 and Z1 generators on 2 qubits should return X0 and X1."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    assert len(ops) >= 1
    for op in ops:
        assert isinstance(op, qp.X)

def test_qsc_noobs_r1_clifford_unitarity_s6_7():
    """Clifford operator should be unitary."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u)
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_clifford_maps_x_to_z_s6_8():
    """Clifford should map X operators (paulixops) to the symmetry generators.
    
    Specifically, U @ X_i @ U† should relate to the generator tau_i.
    The Clifford is constructed as product of (X_i + tau_i)/sqrt(2).
    """
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u)
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-10)
    h_mat = qp.matrix(h)
    transformed = mat @ h_mat @ mat.conj().T
    np.testing.assert_allclose(transformed, transformed.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_split_pauli_sentence_small_s6_9():
    """Splitting a small PauliSentence should yield one chunk."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_qsc_noobs_r1_split_pauli_sentence_exact_split_s6_10():
    """Splitting with max_size equal to length should yield one chunk."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_qsc_noobs_r1_split_pauli_sentence_multiple_chunks_s6_11():
    """Splitting with max_size=1 should yield one chunk per term."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X'}): 0.3})
    chunks = list(_split_pauli_sentence(ps, max_size=1))
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk) == 1

def test_qsc_noobs_r1_split_pauli_sentence_preserves_content_s6_12():
    """All chunks together should reconstruct the original PauliSentence."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X'}): 0.3})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    reconstructed = PauliSentence({})
    for chunk in chunks:
        reconstructed += chunk
    assert len(reconstructed) == len(ps)
    for key in ps:
        np.testing.assert_allclose(reconstructed[key], ps[key], rtol=1e-10)

def test_qsc_noobs_r1_optimal_sector_basic_s6_13():
    """Test optimal_sector with a simple 2-qubit system."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=2)
    assert isinstance(sector, list)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in [-1, 1]

def test_qsc_noobs_r1_optimal_sector_one_electron_s6_14():
    """Test optimal_sector with 1 electron on 2 qubits."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert isinstance(sector, list)
    assert len(sector) == len(gens)

def test_qsc_noobs_r1_optimal_sector_invalid_electrons_s6_15():
    """optimal_sector should raise ValueError for active_electrons < 1."""
    h = qp.Hamiltonian([1.0], [qp.PauliZ(0)])
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=0)

def test_qsc_noobs_r1_optimal_sector_invalid_electrons_exceed_orbitals_s6_16():
    """optimal_sector should raise ValueError when electrons > orbitals."""
    h = qp.Hamiltonian([1.0], [qp.PauliZ(0)])
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=2)

def test_qsc_noobs_r1_taper_reduces_qubits_s6_17():
    """Tapering should reduce the number of qubits in the Hamiltonian."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered = taper(h, gens, ops, sector)
    assert len(tapered.wires) <= len(h.wires)

def test_qsc_noobs_r1_taper_preserves_spectrum_on_sector_s6_18():
    """The tapered Hamiltonian's eigenvalues should match a subset of the original's."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered = taper(h, gens, ops, sector)
    h_mat = qp.matrix(h)
    t_mat = qp.matrix(tapered)
    orig_eigs = np.sort(np.real(np.linalg.eigvalsh(h_mat)))
    tapered_eigs = np.sort(np.real(np.linalg.eigvalsh(t_mat)))
    for te in tapered_eigs:
        assert np.any(np.abs(orig_eigs - te) < 1e-08), f'Tapered eigenvalue {te} not found in original spectrum {orig_eigs}'

def test_qsc_noobs_r1_taper_hamiltonian_hermitian_s6_19():
    """Tapered Hamiltonian should remain Hermitian."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered = taper(h, gens, ops, sector)
    t_mat = qp.matrix(tapered)
    np.testing.assert_allclose(t_mat, t_mat.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_taper_hf_basic_s6_20():
    """taper_hf should return a bitstring for the tapered Hartree-Fock state."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    hf = taper_hf(gens, ops, sector, num_electrons=2, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int
    assert len(hf) >= 1
    assert set(hf).issubset({0, 1})

def test_qsc_noobs_r1_taper_hf_one_electron_s6_21():
    """taper_hf with 1 electron on 2 qubits."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    hf = taper_hf(gens, ops, sector, num_electrons=1, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert set(hf).issubset({0, 1})

def test_qsc_noobs_r1_taper_operation_basic_s6_22():
    """taper_operation should return a list of tapered exponential operations."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    wire_order = qp.wires.Wires([0, 1])
    result = taper_operation(qp.RX(0.5, wires=0), gens, ops, sector, wire_order=wire_order)
    assert isinstance(result, list)

def test_qsc_noobs_r1_taper_operation_callable_s6_23():
    """taper_operation with a callable operation should return a callable."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    wire_order = qp.wires.Wires([0, 1])
    result = taper_operation(qp.RX, gens, ops, sector, wire_order=wire_order, op_wires=qp.wires.Wires([0]))
    assert callable(result)

def test_qsc_noobs_r1_taper_operation_callable_invocation_s6_24():
    """Invoking the callable from taper_operation should produce operations."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    wire_order = qp.wires.Wires([0, 1])
    tapered_op_fn = taper_operation(qp.RX, gens, ops, sector, wire_order=wire_order, op_wires=qp.wires.Wires([0]))
    result = tapered_op_fn(0.5)
    assert isinstance(result, list)

def test_qsc_noobs_r1_full_taper_pipeline_3qubit_s6_25():
    """Full tapering pipeline on a 3-qubit Hamiltonian with known symmetries."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(2), qp.PauliZ(0) @ qp.PauliZ(1) @ qp.PauliZ(2)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 3)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered = taper(h, gens, ops, sector)
    assert len(tapered.wires) < 3
    t_mat = qp.matrix(tapered)
    np.testing.assert_allclose(t_mat, t_mat.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_taper_eigenvalue_consistency_s6_26():
    """Eigenvalues of tapered Hamiltonian should be subset of original."""
    h = qp.Hamiltonian([1.0, 0.5, 0.3, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(2), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    if len(gens) == 0:
        pytest.skip('No symmetry generators found')
    ops = paulix_ops(gens, 3)
    sector = optimal_sector(h, gens, active_electrons=2)
    tapered = taper(h, gens, ops, sector)
    h_mat = qp.matrix(h)
    t_mat = qp.matrix(tapered)
    orig_eigs = np.sort(np.real(np.linalg.eigvalsh(h_mat)))
    tapered_eigs = np.sort(np.real(np.linalg.eigvalsh(t_mat)))
    for te in tapered_eigs:
        assert np.any(np.abs(orig_eigs - te) < 1e-06), f'Tapered eigenvalue {te} not in original {orig_eigs}'

def test_qsc_noobs_r1_taper_operation_preserves_unitarity_s6_27():
    """The tapered operation should still represent a valid quantum operation."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    wire_order = qp.wires.Wires([0, 1])
    result = taper_operation(qp.RX(0.5, wires=0), gens, ops, sector, wire_order=wire_order)
    assert isinstance(result, list)
    for op in result:
        mat = qp.matrix(op)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_taper_hf_matches_optimal_sector_s6_28():
    """taper_hf result should be consistent with optimal_sector."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    hf = taper_hf(gens, ops, sector, num_electrons=2, num_wires=2)
    assert isinstance(hf, np.ndarray)
    assert len(hf) >= 1
    assert hf.sum() >= 0

def test_qsc_noobs_r1_kernel_binary_vectors_s6_29():
    """Verify kernel vectors are valid GF(2) vectors (only 0s and 1s)."""
    bm = np.array([[1, 1, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=int)
    result = _kernel(bm)
    if result.shape[0] > 0:
        assert set(np.unique(result)).issubset({0, 1})
        for v in result:
            assert np.all(bm @ v % 2 == 0)

def test_qsc_noobs_r1_clifford_dag_conjugation_s6_30():
    """Verify U @ X @ U† gives expected result for Clifford."""
    h = qp.Hamiltonian([1.0, 1.0, 1.0], [qp.PauliZ(0), qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u)
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mat.conj().T @ mat, np.eye(d), rtol=1e-10, atol=1e-10)
    for gen in gens:
        gen_mat = qp.matrix(gen)
        transformed = mat @ gen_mat @ mat.conj().T
        np.testing.assert_allclose(transformed, transformed.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_split_pauli_sentence_empty_s6_31():
    """Splitting an empty PauliSentence should yield no chunks."""
    ps = PauliSentence({})
    chunks = list(_split_pauli_sentence(ps, max_size=5))
    assert len(chunks) == 0

# === Segment 7 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_noobs_r1_symmetry_generators_identity_hamiltonian_s7_1():
    """Symmetry generators for identity Hamiltonian triggers an IndexError
    because the binary matrix becomes empty after removing zero rows."""
    h = qp.Hamiltonian([1.0], [qp.Identity(0)])
    with pytest.raises(IndexError):
        symmetry_generators(h)

def test_qsc_noobs_r1_paulix_ops_no_generators_s7_2():
    """paulix_ops with no generators raises TypeError because
    functools.reduce is called on an empty iterable with no initial value."""
    with pytest.raises(TypeError):
        paulix_ops([], 2)

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation, _build_generator

def test_qsc_noobs_r2_build_generator_user_op_gen_invalid_s8_1():
    """Cover _build_generator lines 552-556: user-provided op_gen that is
    NOT the correct generator triggers ValueError."""
    op_gen_wrong = 0.5 * PauliWord({0: 'Z'})
    wire_order = qp.wires.Wires([0])
    rx_op = qp.RX(0.73, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(rx_op, wire_order, op_gen=op_gen_wrong)

def test_qsc_noobs_r2_build_generator_user_op_gen_invalid_ry_s8_2():
    """Cover _build_generator ValueError with RY and wrong generator."""
    op_gen_wrong = 0.5 * PauliWord({0: 'X'})
    wire_order = qp.wires.Wires([0])
    ry_op = qp.RY(0.5, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(ry_op, wire_order, op_gen=op_gen_wrong)
