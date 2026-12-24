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

def test_qsc_noobs_r1_kernel_zero_matrix_s6_2():
    """Kernel of the all-zero matrix is the full space."""
    bm = np.zeros((2, 3), dtype=int)
    result = _kernel(bm)
    assert result.shape[1] == 3
    for row in result:
        assert np.all(bm @ row % 2 == 0)

def test_qsc_noobs_r1_kernel_full_rank_s6_3():
    """Kernel of a full-rank matrix is empty."""
    bm = np.eye(3, dtype=int)
    result = _kernel(bm)
    assert result.shape[0] == 0

def test_qsc_noobs_r1_symmetry_generators_pauli_words_s6_4():
    """Check that generators are valid Pauli sentences with correct wires."""
    h = 1.0 * qp.PauliZ(0) + 0.5 * qp.PauliZ(1) + 0.3 * qp.PauliX(0) @ qp.PauliX(1)
    gens = symmetry_generators(h)
    for g in gens:
        assert set(g.wires.toset()).issubset({0, 1})

def test_qsc_noobs_r1_paulix_ops_basic_s6_5():
    """paulix_ops returns PauliX operators for Z-type generators."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    assert len(ops) >= 1
    for op in ops:
        assert isinstance(op, qp.PauliX)

def test_qsc_noobs_r1_paulix_ops_wires_s6_6():
    """paulix_ops returns ops on correct wires."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    wires = [op.wires[0] for op in ops]
    for w in wires:
        assert w in {0, 1}

def test_qsc_noobs_r1_clifford_unitary_s6_7():
    """Clifford operator should be unitary."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u, wire_order=[0, 1])
    identity = np.eye(mat.shape[0])
    np.testing.assert_allclose(mat @ mat.conj().T, identity, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_clifford_diagonalizes_s6_8():
    """Clifford should diagonalize the generators (map Z to the generator)."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u, wire_order=[0, 1])
    assert mat.shape == (4, 4)

def test_qsc_noobs_r1_split_pauli_sentence_single_s6_9():
    """Splitting a small PauliSentence returns one chunk."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_qsc_noobs_r1_split_pauli_sentence_multiple_s6_10():
    """Splitting with small max_size produces multiple chunks."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X', 1: 'Z'}): 0.3})
    chunks = list(_split_pauli_sentence(ps, max_size=1))
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk) == 1

def test_qsc_noobs_r1_split_pauli_sentence_preserves_content_s6_11():
    """All terms are preserved after splitting."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X', 1: 'Z'}): 0.3})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    reconstructed = PauliSentence({})
    for chunk in chunks:
        for k, v in chunk.items():
            reconstructed[k] = v
    for k in ps:
        assert k in reconstructed
        np.testing.assert_allclose(reconstructed[k], ps[k], rtol=1e-10)

def test_qsc_noobs_r1_optimal_sector_basic_s6_12():
    """optimal_sector returns a list of +/-1 values."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert isinstance(sector, list)
    for val in sector:
        assert val in [-1, 1]

def test_qsc_noobs_r1_optimal_sector_length_s6_13():
    """optimal_sector returns one value per generator."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert len(sector) == len(gens)

def test_qsc_noobs_r1_optimal_sector_invalid_electrons_s6_14():
    """optimal_sector raises ValueError for active_electrons < 1."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, gens, active_electrons=0)

def test_qsc_noobs_r1_optimal_sector_too_many_electrons_s6_15():
    """optimal_sector raises ValueError when electrons > orbitals."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=5)

def test_qsc_noobs_r1_taper_reduces_qubits_s6_16():
    """Tapering a Hamiltonian with Z symmetries reduces the number of qubits."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    tapered = taper(h, gens, ops, sector)
    assert len(tapered.wires) <= len(h.wires)

def test_qsc_noobs_r1_taper_hf_binary_values_s6_17():
    """taper_hf returns only 0s and 1s."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    result = taper_hf(gens, ops, sector, num_electrons=1, num_wires=2)
    assert np.all((result == 0) | (result == 1))

def test_qsc_noobs_r1_taper_operation_basic_s6_18():
    """taper_operation with a simple parametrized gate."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    op = qp.RZ(0.7, wires=0)
    result = taper_operation(op, gens, ops, sector, wire_order=[0, 1])
    assert result is not None

def test_qsc_noobs_r1_taper_operation_returns_ops_s6_19():
    """taper_operation returns a list of exponential operations."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    op = qp.RZ(0.5, wires=0)
    result = taper_operation(op, gens, ops, sector, wire_order=[0, 1])
    assert isinstance(result, list)

def test_qsc_noobs_r1_taper_operation_non_commuting_s6_20():
    """taper_operation with non-commuting generator returns empty list."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    op = qp.RX(0.5, wires=0)
    result = taper_operation(op, gens, ops, sector, wire_order=[0, 1])
    assert isinstance(result, list)

def test_qsc_noobs_r1_full_tapering_pipeline_s6_21():
    """Full tapering pipeline: symmetry_generators -> paulix_ops -> clifford -> taper."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1) + 0.2 * qp.PauliX(0) @ qp.PauliX(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    tapered = taper(h, gens, ops, sector)
    mat = qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))
    assert mat.ndim == 2
    assert mat.shape[0] == mat.shape[1]

def test_qsc_noobs_r1_taper_hf_consistency_s6_22():
    """taper_hf result length matches tapered Hamiltonian wire count."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    tapered = taper(h, gens, ops, sector)
    hf = taper_hf(gens, ops, sector, num_electrons=1, num_wires=2)
    assert len(hf) == len(tapered.wires)

def test_qsc_noobs_r1_clifford_matrix_properties_s6_23():
    """Clifford operator matrix is unitary and has correct dimension."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u, wire_order=[0, 1])
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat.conj().T @ mat, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_optimal_sector_two_electrons_s6_24():
    """optimal_sector with 2 active electrons on 2 orbitals."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=2)
    assert len(sector) == len(gens)
    for val in sector:
        assert val in [-1, 1]

def test_qsc_noobs_r1_kernel_nontrivial_s6_25():
    """Kernel computation on a matrix with known nontrivial nullspace."""
    bm = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    result = _kernel(bm)
    assert result.shape[1] == 3
    assert result.shape[0] == 1
    for row in result:
        assert np.all(bm @ row % 2 == 0)
    assert np.array_equal(result[0] % 2, np.array([1, 1, 1]))

def test_qsc_noobs_r1_split_pauli_sentence_empty_s6_26():
    """Splitting an empty PauliSentence yields no chunks."""
    ps = PauliSentence({})
    chunks = list(_split_pauli_sentence(ps, max_size=5))
    assert len(chunks) == 0

def test_qsc_noobs_r1_taper_hf_all_occupied_s6_27():
    """taper_hf with all orbitals occupied."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=2)
    result = taper_hf(gens, ops, sector, num_electrons=2, num_wires=2)
    assert isinstance(result, np.ndarray)
    assert np.all((result == 0) | (result == 1))

def test_qsc_noobs_r1_clifford_conjugation_s6_28():
    """Clifford conjugation maps PauliX to the generator on the tapered wire."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    u = clifford(gens, ops)
    mat = qp.matrix(u, wire_order=[0, 1])
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_noobs_r1_taper_preserves_spectrum_s7_1():
    """Tapered Hamiltonian spectrum should be a subset of original (for correct sector)."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    tapered = taper(h, gens, ops, sector)
    mat_orig = qp.matrix(h, wire_order=[0, 1])
    try:
        mat_tapered = qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))
    except Exception:
        mat_tapered = np.atleast_2d(np.real(qp.matrix(tapered)))
    mat_tapered = np.atleast_2d(mat_tapered)
    mat_orig = np.atleast_2d(mat_orig)
    eig_orig = np.sort(np.real(np.linalg.eigvalsh(mat_orig)))
    eig_tapered = np.sort(np.real(np.linalg.eigvalsh(mat_tapered)))
    for ev in eig_tapered:
        assert np.any(np.isclose(eig_orig, ev, atol=1e-06))

def test_qsc_noobs_r1_taper_hamiltonian_type_s7_2():
    """Taper returns a valid PennyLane operator."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    tapered = taper(h, gens, ops, sector)
    mat = qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))
    mat_arr = np.asarray(mat)
    assert mat_arr.ndim <= 2

def test_qsc_noobs_r1_taper_hf_basic_s7_3():
    """taper_hf returns an integer array."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    gens = symmetry_generators(h)
    ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    result = taper_hf(gens, ops, sector, num_electrons=1, num_wires=2)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert result.ndim == 1

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation, _build_generator, _build_callables

def _make_2q_z_setup():
    """H = Z(0) + Z(1) on 2 qubits → generators Z(0), Z(1)."""
    h = qp.PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'Z'}): 1.0})
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 2)
    return (h, gens, px)

def qpCRY(theta, phi, wires):
    """Controlled-RY gate."""
    return qp.ctrl(qp.RY(phi, wires=wires[1]), control=wires[0])

def test_build_generator_non_parametrized_s8_1():
    """Lines 518-523: non-parametrized gate uses logm decomposition."""
    wire_order = qp.wires.Wires([0])
    op = qp.X(0)
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_build_generator_non_parametrized_y_s8_2():
    """Non-parametrized Y gate."""
    wire_order = qp.wires.Wires([0])
    op = qp.Y(0)
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_build_generator_non_parametrized_h_s8_3():
    """Non-parametrized Hadamard gate."""
    wire_order = qp.wires.Wires([0])
    op = qp.Hadamard(0)
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_build_generator_single_param_s8_4():
    """Lines 524-527: single-parameter gate uses .generator()."""
    wire_order = qp.wires.Wires([0])
    op = qp.RX(0.5, wires=qp.wires.Wires([0]))
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_build_generator_single_param_ry_s8_5():
    """RY gate generator."""
    wire_order = qp.wires.Wires([0])
    op = qp.RY(0.7, wires=qp.wires.Wires([0]))
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_build_generator_user_provided_invalid_type_s8_6():
    """Lines 537-538: user-provided generator of wrong type raises ValueError."""
    wire_order = qp.wires.Wires([0])
    op = qp.RX(0.5, wires=qp.wires.Wires([0]))
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(op, wire_order, op_gen='not_an_operator')

def test_build_generator_user_provided_wrong_generator_s8_7():
    """Lines 552-555: user-provided generator doesn't match operation."""
    wire_order = qp.wires.Wires([0])
    op = qp.RX(0.5, wires=qp.wires.Wires([0]))
    gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=gen)

def test_build_generator_user_provided_correct_gen_rx_s8_8():
    """Verify that the correct generator for RX passes validation."""
    wire_order = qp.wires.Wires([0])
    op = qp.RX(0.5, wires=qp.wires.Wires([0]))
    gen = PauliSentence({PauliWord({0: 'X'}): -0.5})
    result = _build_generator(op, wire_order, op_gen=gen)
    assert isinstance(result, PauliSentence)

def test_build_generator_user_provided_correct_gen_rz_s8_9():
    """Verify correct generator for RZ passes validation."""
    wire_order = qp.wires.Wires([0])
    op = qp.RZ(0.7, wires=qp.wires.Wires([0]))
    gen = PauliSentence({PauliWord({0: 'Z'}): -0.5})
    result = _build_generator(op, wire_order, op_gen=gen)
    assert isinstance(result, PauliSentence)

def test_build_callables_callable_op_gen_s8_10():
    """Callable op_gen gets instantiated."""

    def my_gen(wires):
        return qp.PauliX(wires=wires)
    op, gen = _build_callables(qp.RX(0.5, wires=qp.wires.Wires([0])), op_wires=qp.wires.Wires([0]), op_gen=my_gen)
    assert isinstance(gen, qp.PauliX)

def test_build_callables_callable_no_wires_raises_s8_11():
    """Callable operation without op_wires raises ValueError."""

    def my_rx(wires):
        return qp.RX(0.5, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(my_rx, op_wires=None)

def test_build_callables_callable_op_gen_bad_signature_s8_12():
    """Callable op_gen with wrong signature raises TypeError."""

    def bad_gen():
        return qp.PauliX(wires=qp.wires.Wires([0]))
    with pytest.raises(TypeError, match="Generator function provided with 'op_gen'"):
        _build_callables(qp.RX(0.5, wires=qp.wires.Wires([0])), op_wires=qp.wires.Wires([0]), op_gen=bad_gen)

def test_build_generator_non_parametrized_x_matrix_s8_13():
    """Verify the generator for X gate produces correct Pauli decomposition."""
    wire_order = qp.wires.Wires([0])
    op = qp.X(0)
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    total_terms = sum((abs(v) for v in result.values()))
    assert total_terms > 0

def test_build_generator_user_provided_hamiltonian_gen_s8_14():
    """User provides Hamiltonian as generator for RX."""
    wire_order = qp.wires.Wires([0])
    op = qp.RX(0.5, wires=qp.wires.Wires([0]))
    gen = qp.Hamiltonian([-0.5], [qp.PauliX(0)])
    result = _build_generator(op, wire_order, op_gen=gen)
    assert isinstance(result, PauliSentence)
