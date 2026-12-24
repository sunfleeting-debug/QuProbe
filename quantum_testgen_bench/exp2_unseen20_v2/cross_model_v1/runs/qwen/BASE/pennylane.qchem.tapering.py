# === Segment 0 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q():
    """H = 0.5 Z0 + 0.3 Z1 + 0.2 Z0Z1  (2 qubits, Z-only symmetries)."""
    return 0.5 * qp.PauliWord({0: 'Z'}) + 0.3 * qp.PauliWord({1: 'Z'}) + 0.2 * qp.PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_3q():
    """H = 1.0 Z0 + 0.5 Z1 + 0.3 Z2 + 0.2 Z0Z1  (3 qubits, Z-only symmetries)."""
    return 1.0 * qp.PauliWord({0: 'Z'}) + 0.5 * qp.PauliWord({1: 'Z'}) + 0.3 * qp.PauliWord({2: 'Z'}) + 0.2 * qp.PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_4q():
    """H = Z0 + Z1 + Z2 + Z3 + 0.5 Z0Z1  (4 qubits, Z-only symmetries)."""
    return 1.0 * qp.PauliWord({0: 'Z'}) + 1.0 * qp.PauliWord({1: 'Z'}) + 1.0 * qp.PauliWord({2: 'Z'}) + 1.0 * qp.PauliWord({3: 'Z'}) + 0.5 * qp.PauliWord({0: 'Z', 1: 'Z'})

def test_kernel_vectors_in_nullspace_s0_1():
    """Every returned kernel vector satisfies M·v ≡ 0 (mod 2)."""
    mat = np.array([[1, 1, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=int)
    result = _kernel(mat)
    for v in result:
        assert np.array_equal(mat @ v % 2, np.zeros(mat.shape[0], dtype=int))

def test_split_pauli_sentence_single_chunk_s0_2():
    """When max_size >= len(ps), one chunk is returned."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_split_pauli_sentence_multiple_chunks_s0_3():
    """Splitting a 4-term PS into chunks of size 2 gives 2 chunks."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X'}): 0.3, PauliWord({1: 'Y'}): 0.7})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2

def test_split_pauli_sentence_preserves_terms_s0_4():
    """All terms are preserved across chunks."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X'}): 0.3})
    chunks = list(_split_pauli_sentence(ps, max_size=1))
    assert len(chunks) == 3
    all_keys = []
    for c in chunks:
        all_keys.extend(c.keys())
    assert len(all_keys) == 3

# === Segment 1 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s1():
    """H = 0.5 Z0 + 0.3 Z1 + 0.2 Z0Z1  (2 qubits, Z-only symmetries)."""
    return 0.5 * PauliWord({0: 'Z'}) + 0.3 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_3q_s1():
    """H = 1.0 Z0 + 0.5 Z1 + 0.3 Z2 + 0.2 Z0Z1  (3 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 0.5 * PauliWord({1: 'Z'}) + 0.3 * PauliWord({2: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_4q_s1():
    """H = Z0 + Z1 + Z2 + Z3 + 0.5 Z0Z1  (4 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 1.0 * PauliWord({1: 'Z'}) + 1.0 * PauliWord({2: 'Z'}) + 1.0 * PauliWord({3: 'Z'}) + 0.5 * PauliWord({0: 'Z', 1: 'Z'})

def test_kernel_identity_s1_1():
    """Kernel of the 2×2 identity over GF(2) is trivial (empty)."""
    mat = np.eye(2, dtype=int)
    result = _kernel(mat)
    assert result.shape[0] == 0

def test_kernel_single_row_s1_2():
    """Kernel of [[1,0,1]] (rank 1, 3 cols) has dimension 2."""
    mat = np.array([[1, 0, 1]], dtype=int)
    result = _kernel(mat)
    assert result.shape[0] == 2
    for v in result:
        assert np.array_equal(mat @ v % 2, np.zeros(mat.shape[0], dtype=int))

def test_kernel_full_rank_s1_3():
    """Kernel of a full-rank 3×3 identity is trivial."""
    mat = np.eye(3, dtype=int)
    result = _kernel(mat)
    assert result.shape[0] == 0

def test_symmetry_generators_count_z_only_2q_s1_4():
    """A 2-qubit Z-only Hamiltonian has 2 symmetry generators."""
    h = _make_hamiltonian_2q_s1()
    gens = symmetry_generators(h)
    assert len(gens) == 2

# === Segment 2 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s2():
    """H = 0.5 Z0 + 0.3 Z1 + 0.2 Z0Z1  (2 qubits, Z-only symmetries)."""
    return 0.5 * PauliWord({0: 'Z'}) + 0.3 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_3q_s2():
    """H = 1.0 Z0 + 0.5 Z1 + 0.3 Z2 + 0.2 Z0Z1  (3 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 0.5 * PauliWord({1: 'Z'}) + 0.3 * PauliWord({2: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_4q_s2():
    """H = Z0 + Z1 + Z2 + Z3 + 0.5 Z0Z1  (4 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 1.0 * PauliWord({1: 'Z'}) + 1.0 * PauliWord({2: 'Z'}) + 1.0 * PauliWord({3: 'Z'}) + 0.5 * PauliWord({0: 'Z', 1: 'Z'})

def test_kernel_zero_matrix_s2_1():
    """Kernel of a 2×3 zero matrix is the full 3-dim space."""
    mat = np.zeros((2, 3), dtype=int)
    result = _kernel(mat)
    assert result.shape == (2, 3)
    assert np.allclose(mat @ result.T, np.zeros((2, 2)))

# === Segment 3 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s3():
    """H = 0.5 Z0 + 0.3 Z1 + 0.2 Z0Z1  (2 qubits, Z-only symmetries)."""
    return 0.5 * PauliWord({0: 'Z'}) + 0.3 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_3q_s3():
    """H = 1.0 Z0 + 0.5 Z1 + 0.3 Z2 + 0.2 Z0Z1  (3 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 0.5 * PauliWord({1: 'Z'}) + 0.3 * PauliWord({2: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_4q_s3():
    """H = Z0 + Z1 + Z2 + Z3 + 0.5 Z0Z1  (4 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 1.0 * PauliWord({1: 'Z'}) + 1.0 * PauliWord({2: 'Z'}) + 1.0 * PauliWord({3: 'Z'}) + 0.5 * PauliWord({0: 'Z', 1: 'Z'})

def test_optimal_sector_raises_for_zero_electrons_s3_1():
    """Line 357-358: active_electrons < 1 raises ValueError."""
    h = _make_hamiltonian_2q_s3()
    generators = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, generators, 0)

def test_optimal_sector_raises_for_negative_electrons_s3_2():
    """Line 357-358: negative active_electrons raises ValueError."""
    h = _make_hamiltonian_2q_s3()
    generators = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, generators, -3)

def test_optimal_sector_raises_when_electrons_exceed_orbitals_s3_3():
    """Lines 365-366: active_electrons > num_orbitals raises ValueError."""
    h = _make_hamiltonian_2q_s3()
    generators = symmetry_generators(h)
    with pytest.raises(ValueError, match='cannot be smaller than'):
        optimal_sector(h, generators, 5)

def test_optimal_sector_2q_all_electrons_s3_4():
    """Lines 371-379: 2 qubits, 2 electrons -> all occupied."""
    h = _make_hamiltonian_2q_s3()
    generators = symmetry_generators(h)
    sector = optimal_sector(h, generators, 2)
    assert isinstance(sector, list)
    assert len(sector) == len(generators)
    for val in sector:
        assert val in (-1, 1)

def test_optimal_sector_2q_one_electron_s3_5():
    """Lines 371-379: 2 qubits, 1 electron -> partially occupied."""
    h = _make_hamiltonian_2q_s3()
    generators = symmetry_generators(h)
    sector = optimal_sector(h, generators, 1)
    assert isinstance(sector, list)
    assert len(sector) == len(generators)
    for val in sector:
        assert val in (-1, 1)

def test_optimal_sector_3q_two_electrons_s3_6():
    """Lines 371-379: 3 qubits, 2 electrons."""
    h = _make_hamiltonian_3q_s3()
    generators = symmetry_generators(h)
    sector = optimal_sector(h, generators, 2)
    assert isinstance(sector, list)
    assert len(sector) == len(generators)
    for val in sector:
        assert val in (-1, 1)

def test_optimal_sector_4q_two_electrons_s3_7():
    """Lines 371-379: 4 qubits, 2 electrons."""
    h = _make_hamiltonian_4q_s3()
    generators = symmetry_generators(h)
    sector = optimal_sector(h, generators, 2)
    assert isinstance(sector, list)
    assert len(sector) == len(generators)
    for val in sector:
        assert val in (-1, 1)

def test_taper_operation_raises_without_op_wires_for_callable_s3_8():
    """Line 693: ValueError when operation is callable but op_wires not provided."""
    h = _make_hamiltonian_2q_s3()
    generators = symmetry_generators(h)
    px_ops = paulix_ops(generators, 2)
    sector = optimal_sector(h, generators, 1)

    def my_op():
        return PauliWord({0: 'X'})
    with pytest.raises(ValueError, match='op_wires'):
        taper_operation(my_op, generators, px_ops, sector, [0, 1])

# === Segment 4 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s4():
    """H = 0.5 Z0 + 0.3 Z1 + 0.2 Z0Z1  (2 qubits, Z-only symmetries)."""
    return 0.5 * qp.PauliWord({0: 'Z'}) + 0.3 * qp.PauliWord({1: 'Z'}) + 0.2 * qp.PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_3q_s4():
    """H = 1.0 Z0 + 0.5 Z1 + 0.3 Z2 + 0.2 Z0Z1  (3 qubits, Z-only symmetries)."""
    return 1.0 * qp.PauliWord({0: 'Z'}) + 0.5 * qp.PauliWord({1: 'Z'}) + 0.3 * qp.PauliWord({2: 'Z'}) + 0.2 * qp.PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_4q_s4():
    """H = Z0 + Z1 + Z2 + Z3 + 0.5 Z0Z1  (4 qubits, Z-only symmetries)."""
    return 1.0 * qp.PauliWord({0: 'Z'}) + 1.0 * qp.PauliWord({1: 'Z'}) + 1.0 * qp.PauliWord({2: 'Z'}) + 1.0 * qp.PauliWord({3: 'Z'}) + 0.5 * qp.PauliWord({0: 'Z', 1: 'Z'})

def test_clifford_2q_basic_s4_1():
    """Test clifford with 2 generators on 2 qubits."""
    generators = [qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('Z')]), qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('Z')])]
    generators[0] = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZI')])
    generators[1] = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('IZ')])
    paulixops = [qp.X(0), qp.X(1)]
    u = clifford(generators, paulixops)
    mat = u.matrix()
    identity = np.eye(4)
    np.testing.assert_allclose(mat @ mat.conj().T, identity, atol=1e-10)

def test_clifford_single_generator_s4_2():
    """Test clifford with a single generator."""
    generators = [qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('Z')])]
    paulixops = [qp.X(0)]
    u = clifford(generators, paulixops)
    mat = u.matrix()
    assert mat.shape == (2, 2)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

# === Segment 5 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_2q_s5():
    """H = 0.5 Z0 + 0.3 Z1 + 0.2 Z0Z1  (2 qubits, Z-only symmetries)."""
    return 0.5 * PauliWord({0: 'Z'}) + 0.3 * PauliWord({1: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_3q_s5():
    """H = 1.0 Z0 + 0.5 Z1 + 0.3 Z2 + 0.2 Z0Z1  (3 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 0.5 * PauliWord({1: 'Z'}) + 0.3 * PauliWord({2: 'Z'}) + 0.2 * PauliWord({0: 'Z', 1: 'Z'})

def _make_hamiltonian_4q_s5():
    """H = Z0 + Z1 + Z2 + Z3 + 0.5 Z0Z1  (4 qubits, Z-only symmetries)."""
    return 1.0 * PauliWord({0: 'Z'}) + 1.0 * PauliWord({1: 'Z'}) + 1.0 * PauliWord({2: 'Z'}) + 1.0 * PauliWord({3: 'Z'}) + 0.5 * PauliWord({0: 'Z', 1: 'Z'})

def test_clifford_2q_basic_s5_1():
    """Test clifford with 2 generators on 2 qubits."""
    generators = [qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZI')]), qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('IZ')])]
    paulixops = [qp.X(0), qp.X(1)]
    u = clifford(generators, paulixops)
    mat = u.matrix()
    identity = np.eye(4)
    np.testing.assert_allclose(mat @ mat.conj().T, identity, atol=1e-10)

def test_clifford_3q_structure_s5_2():
    """Test clifford with 3 generators on 4 qubits (matching docstring example)."""
    t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZZII')])
    t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIZI')])
    t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIIZ')])
    generators = [t1, t2, t3]
    paulixops = [qp.X(1), qp.X(2), qp.X(3)]
    u = clifford(generators, paulixops)
    mat = u.matrix()
    dim = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(dim), atol=1e-10)
    assert mat.shape == (16, 16)

def test_clifford_single_generator_s5_3():
    """Test clifford with a single generator."""
    generators = [qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('Z')])]
    paulixops = [qp.X(0)]
    u = clifford(generators, paulixops)
    mat = u.matrix()
    assert mat.shape == (2, 2)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_taper_hf_2q_s5_4():
    """Test taper_hf with a 2-qubit system."""
    h = _make_hamiltonian_2q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = optimal_sector(h, generators, 2)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=2, num_wires=2)
    assert isinstance(result, np.ndarray)
    assert len(result.shape) >= 1

def test_taper_hf_4q_2electrons_s5_5():
    """Test taper_hf with 4 qubits and 2 electrons (He-H example)."""
    h = _make_hamiltonian_4q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 4)
    paulix_sector = optimal_sector(h, generators, 2)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=2, num_wires=4)
    assert isinstance(result, np.ndarray)
    assert len(result) <= 4

def test_taper_hf_3q_1electron_s5_6():
    """Test taper_hf with 3 qubits and 1 electron."""
    h = _make_hamiltonian_3q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 3)
    paulix_sector = optimal_sector(h, generators, 1)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=1, num_wires=3)
    assert isinstance(result, np.ndarray)
    assert all((v in (0, 1) for v in result))

def test_taper_hf_4q_4electrons_s5_7():
    """Test taper_hf with 4 qubits and 4 electrons (all occupied)."""
    h = _make_hamiltonian_4q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 4)
    paulix_sector = optimal_sector(h, generators, 4)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=4, num_wires=4)
    assert isinstance(result, np.ndarray)
    assert all((v in (0, 1) for v in result))

def test_taper_operation_missing_op_wires_raises_s5_8():
    """Test that ValueError is raised when op_wires is not provided for callable operation."""
    h = _make_hamiltonian_2q_s5()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = optimal_sector(h, generators, 2)

    def my_op(wires):
        return [qp.RZ(0.5, wires=wires[0])]
    with pytest.raises(ValueError):
        taper_operation(my_op, generators, paulixops, paulix_sector, wire_order=[0, 1], op_wires=None, op_gen=PauliSentence({PauliWord({0: 'Z'}): 1.0}))
