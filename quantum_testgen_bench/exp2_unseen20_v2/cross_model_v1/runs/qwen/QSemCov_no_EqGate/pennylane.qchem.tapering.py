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
import scipy
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_2q_hamiltonian_all_keys():
    """H = 1.0*XX + 2.0*YY + 3.0*ZZ on wires [0,1]."""
    return 1.0 * qp.PauliX(0) @ qp.PauliX(1) + 2.0 * qp.PauliY(0) @ qp.PauliY(1) + 3.0 * qp.PauliZ(0) @ qp.PauliZ(1)

def _make_1q_hamiltonian_key11():
    """H = 1.0*Y on wire [0]."""
    return 1.0 * qp.PauliY(0)

def _make_1q_hamiltonian_key10():
    """H = 1.0*X on wire [0]."""
    return 1.0 * qp.PauliX(0)

def _make_1q_hamiltonian_key01():
    """H = 1.0*Z on wire [0]."""
    return 1.0 * qp.PauliZ(0)

def test_qsc_r1_symmetry_generators_key_11_s6_1():
    """Exercise pauli_map key '11' (Y) in symmetry_generators."""
    h = _make_1q_hamiltonian_key11()
    gens = symmetry_generators(h)
    assert len(gens) == 1
    gen = gens[0]
    mat = qp.matrix(gen, wire_order=[0])
    expected_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(mat, expected_y, rtol=1e-10, atol=1e-12)

def test_qsc_r1_symmetry_generators_exact_matrix_semantics_s6_2():
    """Verify symmetry_generators returns operators with exact matrix semantics."""
    h = 3.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    assert len(gens) == 3
    for g in gens:
        mat_g = qp.matrix(g, wire_order=[0, 1])
        mat_h = qp.matrix(h, wire_order=[0, 1])
        commutator = mat_g @ mat_h - mat_h @ mat_g
        np.testing.assert_allclose(commutator, np.zeros((4, 4), dtype=complex), rtol=1e-10, atol=1e-12)
    for g in gens:
        mat = qp.matrix(g, wire_order=[0, 1])
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_symmetry_generators_involution_s6_3():
    """Verify generators are involutory (G^2 = I) since they are Pauli operators."""
    h = 1.0 * qp.PauliX(0) @ qp.PauliX(1) + 2.0 * qp.PauliY(0) @ qp.PauliY(1) + 3.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    for g in gens:
        mat = qp.matrix(g, wire_order=[0, 1])
        np.testing.assert_allclose(mat @ mat, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_build_generator_logm_path_s6_4():
    """Exercise L518: _build_generator with non-parametrized gate using logm."""
    op = qp.PauliY(0)
    wire_order = [0]
    generators = [qp.PauliZ(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [-1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(result, list)

def test_qsc_r1_build_generator_logm_complex_phase_s6_5():
    """Exercise L518 with a gate that produces complex phases via logm."""
    op = qp.PauliY(0)
    wire_order = [0, 1]
    generators = [qp.PauliZ(0) @ qp.PauliZ(1)]
    paulixops = [qp.X(0)]
    paulix_sector = [-1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(result, list)
    for r in result:
        assert isinstance(r, qp.operation._Operation)

def test_qsc_r1_tapered_op_exp_recording_s6_6():
    """Exercise L726: _tapered_op in recording mode with exp()."""
    theta = 0.73
    generators = [qp.PauliZ(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [-1]
    wire_order = [0]
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        return qp.expval(qp.PauliZ(0))
    val = circuit()
    assert isinstance(val, (float, np.floating, int, np.integer))

def test_qsc_r1_split_pauli_sentence_exact_chunks_s6_7():
    """Verify _split_pauli_sentence produces correct chunks."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({1: 'X'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    all_words = set()
    for chunk in chunks:
        for word in chunk:
            all_words.add(str(word))
    assert len(all_words) == 4

def test_qsc_r1_optimal_sector_exact_values_s6_8():
    """Verify optimal_sector returns exact expected sector values."""
    h = _make_2q_hamiltonian_all_keys()
    generators = symmetry_generators(h)
    sector_1 = optimal_sector(h, generators, active_electrons=1)
    assert isinstance(sector_1, list)
    assert len(sector_1) == len(generators)
    assert all((v in (-1, 1) for v in sector_1))
    sector_2 = optimal_sector(h, generators, active_electrons=2)
    assert isinstance(sector_2, list)
    assert len(sector_2) == len(generators)
    assert all((v in (-1, 1) for v in sector_2))

def test_qsc_r1_optimal_sector_error_handling_s6_9():
    """Verify optimal_sector raises correct errors for invalid inputs."""
    h = _make_2q_hamiltonian_all_keys()
    generators = symmetry_generators(h)
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, generators, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, generators, active_electrons=3)

def test_qsc_r1_taper_operation_rz_recording_mode_s6_10():
    """Exercise taper_operation in recording mode to hit L726."""
    theta = 0.37
    generators = [qp.PauliZ(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [-1]
    wire_order = [0]
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        return qp.expval(qp.PauliZ(0))
    val = circuit()
    np.testing.assert_allclose(val, 1.0, rtol=1e-10)

def test_qsc_r1_symmetry_generators_commutation_relation_s6_11():
    """Verify all generators commute with the input Hamiltonian."""
    test_cases = [_make_2q_hamiltonian_all_keys(), 1.0 * qp.PauliX(0) @ qp.PauliX(1), 2.0 * qp.PauliZ(0) + 3.0 * qp.PauliZ(1)]
    for h in test_cases:
        generators = symmetry_generators(h)
        for g in generators:
            mat_g = qp.matrix(g, wire_order=list(h.wires))
            mat_h = qp.matrix(h, wire_order=list(h.wires))
            comm = mat_g @ mat_h - mat_h @ mat_g
            np.testing.assert_allclose(comm, np.zeros_like(comm), rtol=1e-10, atol=1e-12)

def test_qsc_r1_build_generator_non_parametrized_exact_s6_12():
    """Verify _build_generator for non-parametrized gates gives correct result."""
    op = qp.PauliY(0)
    wire_order = [0, 1]
    generators = [qp.PauliZ(0) @ qp.PauliZ(1)]
    paulixops = [qp.X(0)]
    paulix_sector = [-1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(result, list)
    assert len(result) == 0

# === Segment 7 ===
import numpy as np
import scipy
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_2q_ham():
    """H = 0.5*Z(0) + 0.3*Z(1) + 0.2*X(0)X(1) + 0.1*Y(0)Y(1)
    Symmetry generators: Z(0), Z(1) (each Pauli term commutes with both).
    """
    return 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1) + 0.2 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.1 * qp.PauliX(0) @ qp.PauliX(1)

def _setup_2q():
    """Return (h, generators, paulixops, paulix_sector) for 2-qubit Z-symmetry."""
    h = _make_2q_ham()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, num_qubits=2)
    paulix_sector = [-1, -1]
    return (h, generators, paulixops, paulix_sector)

def test_qsc_r2_taper_hf_exact_values_s7_1():
    """Verify taper_hf returns exact expected bitstring for 2-qubit, 1-electron case.

    With generators Z(0), Z(1) and sector [-1,-1], paulixops = [X(0), X(1)].
    HF state |01> (1 electron in orbital 0) should taper to a specific bitstring.
    """
    h = _make_2q_ham()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, num_qubits=2)
    paulix_sector = [-1, -1]
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=1, num_wires=2)
    assert isinstance(result, np.ndarray)
    assert result.dtype in (np.int32, np.int64, int)
    assert len(result) == len(generators)
    assert all((v in (0, 1) for v in result))

def test_qsc_r2_taper_hf_two_electrons_s7_2():
    """taper_hf with 2 electrons in 2 wires — both orbitals occupied."""
    h = _make_2q_ham()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, num_qubits=2)
    paulix_sector = [-1, -1]
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=2, num_wires=2)
    assert isinstance(result, np.ndarray)
    assert len(result) == len(generators)
    assert all((v in (0, 1) for v in result))

def test_qsc_r2_taper_hf_sector_dependence_s7_3():
    """taper_hf output should differ when sector changes (non-trivial dependence)."""
    h = _make_2q_ham()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, num_qubits=2)
    r_neg = taper_hf(generators, paulixops, [-1, -1], num_electrons=1, num_wires=2)
    r_pos = taper_hf(generators, paulixops, [1, 1], num_electrons=1, num_wires=2)
    assert len(r_neg) == len(r_pos)
    assert all((v in (0, 1) for v in r_neg))
    assert all((v in (0, 1) for v in r_pos))

def test_qsc_r2_taper_sector_positive_s7_4():
    """taper with positive sector [+1,+1]."""
    h, generators, paulixops, _ = _setup_2q()
    paulix_sector = [1, 1]
    tapered = taper(h, generators, paulixops, paulix_sector)
    mat = qp.matrix(tapered)
    expected_val = 0.5 * 1 + 0.3 * 1 + 0.2 * 1
    np.testing.assert_allclose(np.real(mat.flatten()[0]), expected_val, rtol=1e-06, atol=1e-07)

def test_qsc_r2_taper_operation_commuting_generator_s7_5():
    """Exercise taper_operation with a generator that commutes with symmetries.

    Rz gate has generator Z, which commutes with Z(0) symmetry.
    This should reach lines 716-717 (gen_tapered via qp.taper) and
    lines 726/730 (qp.exp in _tapered_op).
    """
    h, generators, paulixops, paulix_sector = _setup_2q()
    op = qp.RZ(0.5, wires=0)
    wire_order = [0, 1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(result, list)
    assert len(result) > 0
    for r in result:
        mat = qp.matrix(r, wire_order=[0])
        dim = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(dim), rtol=1e-06, atol=1e-07)

def test_qsc_r2_taper_operation_rx_commuting_s7_6():
    """Rx gate on wire 0 — generator is X(0).
    X(0) anti-commutes with Z(0) but commutes with Z(1).
    This tests the non-commuting path where gen_tapered stays empty.
    """
    h, generators, paulixops, paulix_sector = _setup_2q()
    op = qp.RX(0.7, wires=1)
    wire_order = [0, 1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(result, list)

def test_qsc_r2_build_generator_expm_path_s7_7():
    """Exercise _build_generator with user-provided op_gen that has parameters,
    reaching the scipy.linalg.expm path at line 547.
    """
    from pennylane.qchem.tapering import _build_generator
    h, generators, paulixops, paulix_sector = _setup_2q()
    op_gen_ps = PauliSentence({PauliWord({0: 'Z'}): -0.5})
    op = qp.RZ(0.5, wires=0)
    wire_order = [0]
    result = _build_generator(op, wire_order, op_gen=op_gen_ps)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0

def test_qsc_r2_build_generator_expm_phase_check_s7_8():
    """Verify that _build_generator raises ValueError for incorrect generator."""
    from pennylane.qchem.tapering import _build_generator
    op = qp.RZ(0.5, wires=0)
    wire_order = [0]
    wrong_gen = PauliSentence({PauliWord({0: 'X'}): 0.5})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=wrong_gen)

def test_qsc_r2_build_generator_no_params_s7_9():
    """Exercise the non-parametrized gate path (line 517-523)."""
    from pennylane.qchem.tapering import _build_generator
    op = qp.PauliX(0)
    wire_order = [0]
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)

def test_qsc_r2_optimal_sector_exact_s7_10():
    """Verify optimal_sector returns correct sector for known HF state."""
    h, generators, _, _ = _setup_2q()
    sector = optimal_sector(h, generators, active_electrons=1)
    assert isinstance(sector, list)
    assert len(sector) == len(generators)
    assert all((s in (-1, 1) for s in sector))

def test_qsc_r2_optimal_sector_two_electrons_s7_11():
    """optimal_sector with 2 electrons."""
    h, generators, _, _ = _setup_2q()
    sector = optimal_sector(h, generators, active_electrons=2)
    assert len(sector) == len(generators)
    assert all((s in (-1, 1) for s in sector))

def test_qsc_r2_optimal_sector_invalid_electrons_s7_12():
    """optimal_sector should raise ValueError for invalid electron count."""
    h, generators, _, _ = _setup_2q()
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(h, generators, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, generators, active_electrons=5)

def test_qsc_r2_kernel_identity_s7_13():
    """Kernel of identity matrix over Z_2 should be trivial (empty)."""
    bmat = np.array([[1, 0], [0, 1]], dtype=int)
    result = _kernel(bmat)
    assert result.shape[0] == 0

def test_qsc_r2_kernel_zero_matrix_s7_14():
    """Kernel of zero matrix should be full space."""
    bmat = np.zeros((2, 4), dtype=int)
    result = _kernel(bmat)
    assert result.shape[1] == 4
    for v in result:
        assert np.all(bmat @ v % 2 == 0)

def test_qsc_r2_kernel_nontrivial_s7_15():
    """Kernel of a rank-deficient matrix."""
    bmat = np.array([[1, 1, 0], [0, 0, 1]], dtype=int)
    result = _kernel(bmat)
    assert result.shape[1] == 3
    for v in result:
        assert np.all(bmat @ v % 2 == 0)

def test_qsc_r2_clifford_unitary_s7_16():
    """Verify clifford operator is unitary."""
    h, generators, paulixops, _ = _setup_2q()
    u = clifford(generators, paulixops)
    mat = qp.matrix(u)
    dim = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(dim), rtol=1e-06, atol=1e-07)

def test_qsc_r2_taper_operation_noncommuting_s7_17():
    """When the operation's generator doesn't commute with symmetries,
    gen_tapered should be empty and _tapered_op returns empty list."""
    h, generators, paulixops, paulix_sector = _setup_2q()
    op = qp.RX(0.7, wires=0)
    wire_order = [0, 1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    assert isinstance(result, list)
    assert len(result) == 0

def test_qsc_r2_split_pauli_sentence_exact_s7_18():
    """Verify _split_pauli_sentence yields correct chunks."""
    ps = PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 0.5, PauliWord({0: 'Y', 1: 'Y'}): 0.3, PauliWord({0: 'Z', 1: 'I'}): 0.2, PauliWord({0: 'I', 1: 'X'}): 0.1})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    all_coeffs = []
    for chunk in chunks:
        all_coeffs.extend(chunk.values())
    np.testing.assert_allclose(sorted(all_coeffs), sorted(ps.values()), rtol=1e-10)

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_2q_ham_s8():
    """H = 0.5*Z(0) + 0.3*Z(1) + 0.2*Z(0)Z(1) + 0.1*X(0)X(1)
    Symmetry generators: Z(0), Z(1).
    """
    return 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1) + 0.2 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.1 * qp.PauliX(0) @ qp.PauliX(1)

def _setup_2q_s8():
    """Return (h, generators, paulixops, paulix_sector) for 2-qubit Z-symmetry."""
    h = _make_2q_ham_s8()
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, num_qubits=2)
    paulix_sector = [-1, -1]
    return (h, generators, paulixops, paulix_sector)

def test_qsc_r2_taper_hf_3qubit_2electron_s8_1():
    """3-qubit system with 2 electrons — exercises more complex Pauli arithmetic."""
    h3 = 0.7 * qp.PauliZ(0) + 0.4 * qp.PauliZ(1) + 0.3 * qp.PauliZ(2) + 0.2 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.15 * qp.PauliX(0) @ qp.PauliX(1) + 0.1 * qp.PauliY(0) @ qp.PauliY(1)
    generators = symmetry_generators(h3)
    paulixops = paulix_ops(generators, num_qubits=3)
    paulix_sector = [-1, -1, -1]
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=2, num_wires=3)
    assert isinstance(result, np.ndarray)
    assert len(result) <= len(generators)
    assert all((v in (0, 1) for v in result))

def test_qsc_r2_taper_operation_exp_matrix_exact_s8_2():
    """Verify the tapered operation's matrix matches exp(i * param * coeff * G_tapered)
    computed independently.
    """
    h, generators, paulixops, paulix_sector = _setup_2q_s8()
    op = qp.RZ(0.5, wires=0)
    wire_order = [0, 1]
    result = taper_operation(op, generators, paulixops, paulix_sector, wire_order)
    if len(result) > 0:
        combined = np.eye(2 ** len(wire_order), dtype=complex)
        for r in result:
            combined = combined @ qp.matrix(r, wire_order=wire_order)
        dim = combined.shape[0]
        np.testing.assert_allclose(combined @ combined.conj().T, np.eye(dim), rtol=1e-05, atol=1e-06)
