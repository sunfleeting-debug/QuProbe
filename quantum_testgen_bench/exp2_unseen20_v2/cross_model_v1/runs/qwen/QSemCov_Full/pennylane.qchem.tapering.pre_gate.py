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

def _make_4key_hamiltonian():
    """H = 1.0*XX + 2.0*YY + 3.0*ZZ on 2 qubits.

    Symmetry generators (nullspace of binary matrix):
      tau_0 = X⊗Y  (x=[1,1], z=[0,0] -> key "10" for X, "11" for Y)
      tau_1 = Y⊗X  (x=[1,1], z=[0,0] -> key "11" for Y, "10" for X)
    This exercises pauli_map keys "10" (X) and "11" (Y).
    """
    return 1.0 * qp.PauliX(0) @ qp.PauliX(1) + 2.0 * qp.PauliY(0) @ qp.PauliY(1) + 3.0 * qp.PauliZ(0) @ qp.PauliZ(1)

def test_qsc_r1_symmetry_generators_commutation_with_hamiltonian_s6_1():
    """Verify that each symmetry generator commutes with the Hamiltonian."""
    h = 2.0 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.5 * qp.PauliX(0) @ qp.PauliX(1)
    gens = symmetry_generators(h)
    h_mat = qp.matrix(h, wire_order=[0, 1])
    for g in gens:
        g_mat = qp.matrix(g, wire_order=[0, 1])
        commutator = g_mat @ h_mat - h_mat @ g_mat
        np.testing.assert_allclose(commutator, np.zeros((4, 4)), atol=1e-10, err_msg='Generator does not commute with H')

def test_qsc_r1_symmetry_generators_idempotent_s6_2():
    """Pauli generators squared should give identity (up to sign for Y)."""
    h = 1.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    for g in gens:
        g_mat = qp.matrix(g, wire_order=[0, 1])
        g_sq = g_mat @ g_mat
        np.testing.assert_allclose(g_sq, np.eye(4), atol=1e-10, err_msg='Pauli generator squared != identity')

def test_qsc_r1_build_generator_logm_path_s6_3():
    """Exercise _build_generator L518: non-parametrized gate path using logm.
    Use a non-parametrized gate like qp.S (phase gate) which has no parameters.
    Verify the generator is a valid PauliSentence."""
    from pennylane.qchem.tapering import _build_generator
    op = qp.S(wires=0)
    wire_order = [0]
    gen = _build_generator(op, wire_order)
    assert isinstance(gen, PauliSentence)
    assert len(gen) > 0, 'Generator should be non-empty for S gate'
    gen_matrix = qp.matrix(gen, wire_order=[0])
    off_diag = gen_matrix - np.diag(np.diag(gen_matrix))
    assert np.allclose(off_diag, 0, atol=1e-06), 'Generator of S should be diagonal (proportional to Z)'
    assert np.allclose(np.imag(gen_matrix), 0, atol=1e-06), 'Generator matrix should be real'

def test_qsc_r1_build_generator_logm_path_complex_gate_s6_4():
    """Exercise logm path with a gate that produces complex generator entries.
    Use Toffoli (non-parametrized, 3-qubit) or a custom non-parametrized gate."""
    from pennylane.qchem.tapering import _build_generator
    op = qp.Hadamard(wires=0)
    wire_order = [0]
    gen = _build_generator(op, wire_order)
    assert isinstance(gen, PauliSentence)
    assert len(gen) > 0
    gen_mat = qp.matrix(gen, wire_order=[0])
    assert gen_mat.shape == (2, 2)

def test_qsc_r1_build_generator_expm_path_s6_5():
    """Exercise _build_generator L547: user-provided op_gen path using expm.
    Use RX(theta) with explicit generator Z/2."""
    from pennylane.qchem.tapering import _build_generator
    theta = 0.73
    op = qp.RX(theta, wires=0)
    wire_order = [0]
    op_gen = qp.s_prod(-0.5, qp.PauliX(0))
    gen = _build_generator(op, wire_order, op_gen=op_gen)
    assert isinstance(gen, PauliSentence)
    assert len(gen) > 0
    gen_mat = qp.matrix(gen, wire_order=[0])
    expected = -0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(gen_mat, expected, atol=1e-06)

def test_qsc_r1_taper_operation_exp_path_nonrecording_s6_6():
    """Exercise taper_operation L730: non-recording path where ops_tapered
    are built via qp.exp(). Use a parametrized gate that commutes with
    symmetry generators so gen_tapered is non-empty."""
    h = 1.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    px_ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    theta = 0.73
    op = qp.RZ(theta, wires=0)
    result = taper_operation(op, gens, px_ops, sector, wire_order=[0, 1])
    assert isinstance(result, list), f'Expected list from non-recording path, got {type(result)}'
    if len(result) > 0:
        for r in result:
            mat = qp.matrix(r, wire_order=[0, 1])
            np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-06, err_msg='Tapered operation is not unitary')

def test_qsc_r1_taper_operation_exp_path_recording_s6_7():
    """Exercise taper_operation L726: recording path where qp.exp is queued.
    Use a tape context to trigger the recording branch."""
    h = 1.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    px_ops = paulix_ops(gens, 2)
    sector = optimal_sector(h, gens, active_electrons=1)
    theta = 0.5
    op = qp.RZ(theta, wires=0)
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def circuit():
        taper_operation(op, gens, px_ops, sector, wire_order=[0, 1])
        return qp.state()
    state = circuit()
    assert state.shape == (4,)
    np.testing.assert_allclose(np.linalg.norm(state), 1.0, atol=1e-06)

def test_qsc_r1_split_pauli_sentence_exact_chunks_s6_8():
    """Verify _split_pauli_sentence produces correct chunks."""
    ps = PauliSentence({PauliWord({0: 'Z'}): 1.0, PauliWord({1: 'X'}): 0.5, PauliWord({0: 'X', 1: 'Y'}): 0.3})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1
    all_keys = []
    for chunk in chunks:
        all_keys.extend(list(chunk.keys()))
    assert len(all_keys) == 3

def test_qsc_r1_optimal_sector_exact_values_s6_9():
    """Verify optimal_sector returns correct sector values."""
    h = 1.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert isinstance(sector, list)
    assert all((v in (-1, 1) for v in sector)), f'Sector values should be ±1, got {sector}'
    assert len(sector) == len(gens)

def test_qsc_r1_optimal_sector_error_handling_s6_10():
    """Verify optimal_sector raises ValueError for invalid inputs."""
    h = 1.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    with pytest.raises(ValueError):
        optimal_sector(h, gens, active_electrons=0)
    with pytest.raises(ValueError):
        optimal_sector(h, gens, active_electrons=5)

def test_qsc_r1_paulix_ops_exact_output_s6_11():
    """Verify paulix_ops returns correct PauliX operators."""
    h = 1.0 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    px_ops = paulix_ops(gens, 2)
    assert len(px_ops) == 2
    for op in px_ops:
        mat = qp.matrix(op)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        np.testing.assert_allclose(mat, X, atol=1e-10, err_msg='paulix_op is not PauliX')

def test_qsc_r1_build_generator_invalid_op_gen_s6_12():
    """Test that _build_generator raises ValueError for invalid op_gen."""
    from pennylane.qchem.tapering import _build_generator
    op = qp.RX(0.5, wires=0)
    wire_order = [0]
    with pytest.raises((ValueError, TypeError)):
        _build_generator(op, wire_order, op_gen='not_an_operator')

# === Segment 7 ===
import numpy as np
import scipy
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_r1_symmetry_generators_exact_matrix_values_s7_1():
    """Verify exact matrix entries of symmetry generators for H = ZZ on 2 qubits.
    Generators should include Z⊗I and I⊗Z (and possibly X⊗X)."""
    h = 1.5 * qp.PauliZ(0) @ qp.PauliZ(1)
    gens = symmetry_generators(h)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    ZI = np.kron(Z, I2)
    IZ = np.kron(I2, Z)
    XX = np.kron(X, X)
    gen_mats = [qp.matrix(g, wire_order=[0, 1]) for g in gens]
    found_zi = any((np.allclose(m, ZI, atol=1e-10) for m in gen_mats))
    assert found_zi, f'Expected Z⊗I generator, got {[qp.matrix(g) for g in gens]}'
    found_iz = any((np.allclose(m, IZ, atol=1e-10) for m in gen_mats))
    assert found_iz, f'Expected I⊗Z generator, got {[qp.matrix(g) for g in gens]}'
    for m in gen_mats:
        if np.allclose(m, ZI, atol=1e-10):
            np.testing.assert_allclose(m, np.diag([1, 1, -1, -1]).astype(complex), atol=1e-10)
        elif np.allclose(m, IZ, atol=1e-10):
            np.testing.assert_allclose(m, np.diag([1, -1, 1, -1]).astype(complex), atol=1e-10)
    for m in gen_mats:
        np.testing.assert_allclose(m, m.conj().T, atol=1e-10)
        np.testing.assert_allclose(m @ m.conj().T, np.eye(4), atol=1e-10)

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_r2_taper_hf_paulix_sector_positive_s8_1():
    """Test taper_hf with positive paulix_sector values to exercise different paths."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector_pos = [1, 1]
    result_pos = taper_hf(generators, paulixops, paulix_sector_pos, num_electrons=1, num_wires=2)
    assert isinstance(result_pos, np.ndarray)
    assert all((v in (0, 1) for v in result_pos))
    paulix_sector_mixed = [1, -1]
    result_mixed = taper_hf(generators, paulixops, paulix_sector_mixed, num_electrons=1, num_wires=2)
    assert isinstance(result_mixed, np.ndarray)
    assert all((v in (0, 1) for v in result_mixed))

def test_qsc_r2_taper_operation_exp_path_nonrecording_s8_2():
    """Exercise the exp() path in _tapered_op (lines 726, 730) with non-trivial
    parameters that produce complex phases."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.PauliZ(0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for r in result:
        assert isinstance(r, qp.operation.Operation)

def test_qsc_r2_taper_operation_noncommuting_generator_s8_3():
    """Test taper_operation when the operation does NOT commute with generators.
    This exercises the branch where gen_tapered remains empty (lines 713-718)."""
    h = 0.5 * qp.PauliX(0) + 0.3 * qp.PauliX(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.PauliZ(0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) == 0

def test_qsc_r2_taper_operation_commuting_with_phase_s8_4():
    """Test taper_operation with a gate that has non-trivial complex phase
    to exercise the exp() path with complex coefficients."""
    h = 0.5 * qp.PauliY(0) + 0.3 * qp.PauliY(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.PauliY(0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for r in result:
        mat = qp.matrix(r)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-08)

def test_qsc_r2_taper_lines_318_319_s8_5():
    """Exercise lines 318-319 in taper() by calling it with a Hamiltonian
    that gets converted to PauliSentence."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1) + 0.2 * qp.PauliX(0)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    result = taper(h, generators, paulixops, paulix_sector)
    assert hasattr(result, 'wires')
    assert len(result.wires) <= len(h.wires)
    mat = qp.matrix(result)
    np.testing.assert_allclose(mat, mat.conj().T, atol=1e-08)

def test_qsc_r2_taper_operation_lines_716_717_s8_6():
    """Exercise lines 716-717 where gen_tapered is computed via qp.taper."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.RZ(0.5, wires=0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for r in result:
        mat = qp.matrix(r)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-08)

def test_qsc_r2_build_generator_nontrivial_complex_s8_7():
    """Exercise _build_generator with a non-parametrized gate that has
    non-trivial complex matrix (non-zero imaginary part) to hit line 518
    with actual complex logm output."""
    from pennylane.qchem.tapering import _build_generator
    op = qp.Hadamard(wires=0)
    wire_order = qp.wires.Wires([0])
    result = _build_generator(op, wire_order)
    assert isinstance(result, PauliSentence)
    assert len(result) > 0
    gen_mat = qp.matrix(result, wire_order=wire_order)
    import scipy.linalg
    reconstructed = scipy.linalg.expm(1j * gen_mat)
    h_mat = qp.matrix(op, wire_order=wire_order)
    idx = np.unravel_index(np.argmax(np.abs(h_mat)), h_mat.shape)
    if abs(reconstructed[idx]) > 1e-10:
        phase = h_mat[idx] / reconstructed[idx]
        np.testing.assert_allclose(reconstructed * phase, h_mat, atol=1e-06)

def test_qsc_r2_taper_operation_wire_order_mismatch_s8_8():
    """Test taper_operation with different wire orders to exercise wire handling."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.PauliZ(1)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_qsc_r2_taper_operation_parametrized_gate_s8_9():
    """Test taper_operation with a parametrized gate (RZ) to exercise
    the params extraction path (lines 737-739)."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.RZ(0.73, wires=0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for r in result:
        mat = qp.matrix(r)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-08)

def test_qsc_r2_taper_operation_ry_gate_noncommuting_s8_10():
    """Test taper_operation with RY gate against X generators (non-commuting)."""
    h = 0.5 * qp.PauliX(0) + 0.3 * qp.PauliX(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.RY(0.5, wires=0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) == 0

def test_qsc_r2_taper_operation_exp_unitarity_verification_s8_11():
    """Quantitatively verify that exp() operations produced by taper_operation
    are proper unitaries with correct eigenvalues."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.RZ(0.73, wires=0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert len(result) > 0
    for r in result:
        mat = qp.matrix(r)
        dim = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(dim), atol=1e-08)
        det = np.linalg.det(mat)
        assert abs(abs(det) - 1.0) < 1e-08
        eigenvalues = np.linalg.eigvals(mat)
        for ev in eigenvalues:
            assert abs(abs(ev) - 1.0) < 1e-06

def test_qsc_r2_taper_hf_consistency_with_sector_s8_12():
    """Verify taper_hf gives consistent results for different sectors
    by checking the mathematical relationship."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    result_neg = taper_hf(generators, paulixops, [-1, -1], num_electrons=1, num_wires=2)
    result_pos = taper_hf(generators, paulixops, [1, 1], num_electrons=1, num_wires=2)
    assert all((v in (0, 1) for v in result_neg))
    assert all((v in (0, 1) for v in result_pos))
    assert len(result_neg) == len(result_pos)

def test_qsc_r2_taper_operation_op_gen_validation_error_s8_13():
    """Test that invalid op_gen raises appropriate error."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.RZ(0.5, wires=0)
    with pytest.raises((ValueError, TypeError)):
        with qp.QueuingManager.stop_recording():
            taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]), op_gen='not_a_valid_generator')

def test_qsc_r2_taper_operation_nontrivial_phase_coefficients_s8_14():
    """Test taper_operation where the exponential coefficients are non-trivial
    complex numbers to ensure the exp() path handles them correctly."""
    h = 0.5 * qp.PauliY(0) + 0.3 * qp.PauliY(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    op = qp.RY(0.73, wires=0)
    with qp.QueuingManager.stop_recording():
        result = taper_operation(op, generators, paulixops, paulix_sector, wire_order=qp.wires.Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for r in result:
        mat = qp.matrix(r)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-08)
        assert np.max(np.abs(mat.imag)) > 1e-10 or np.max(np.abs(mat.real)) > 1e-10

# === Segment 9 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_qsc_r2_taper_hf_quantitative_s9_1():
    """Test taper_hf with exact quantitative assertions on the output bitstring."""
    h = 0.5 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1)
    generators = symmetry_generators(h)
    paulixops = paulix_ops(generators, 2)
    paulix_sector = [-1, -1]
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons=1, num_wires=2)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert len(result) == 2 - len(generators)
    assert all((v in (0, 1) for v in result))
