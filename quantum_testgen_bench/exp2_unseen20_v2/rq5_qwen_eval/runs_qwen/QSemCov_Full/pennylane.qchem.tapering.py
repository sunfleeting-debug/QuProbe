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
import scipy.linalg
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, _build_generator, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _make_hamiltonian_all_pauli_keys():
    """H = 2*XX + 3*YY + 5*ZZ on 2 qubits.

    Binary matrix (x|z):  XX=[1,0,1,0], YY=[1,1,1,1], ZZ=[0,1,0,1]
    RREF -> identity -> trivial kernel -> 1 generator = I(x)I.
    """
    return (2.0 * qp.PauliWord({0: 'X', 1: 'X'}) + 3.0 * qp.PauliWord({0: 'Y', 1: 'Y'}) + 5.0 * qp.PauliWord({0: 'Z', 1: 'Z'})).operation()

def test_qsc_r1_build_generator_nontrivial_logm_s6_1():
    """Phase gate with non-trivial phase theta=0.73.
    U = diag(1, e^{i*theta}).  logm(U) = diag(0, i*theta).
    gen_mat = 1j * logm(U) = diag(0, -theta) -> real diagonal, nonzero.
    The generator should be -theta/2 * Z (up to identity).
    Verify the generator matrix has nonzero entries.
    """
    theta = 0.73
    op = qp.PhaseShift(theta, wires=0)
    wire_order = [0]
    gen = _build_generator(op, wire_order)
    if hasattr(gen, 'values'):
        vals = list(gen.values())
        assert not all((abs(v) < 1e-10 for v in vals)), 'Generator should be non-trivial'
    elif hasattr(gen, 'data'):
        assert np.max(np.abs(gen.data)) > 1e-10

def test_qsc_r1_build_generator_logm_complex_phase_s6_2():
    """Use a non-parametrized gate with complex matrix entries.
    S gate = diag(1, i).  logm(S) = diag(0, i*pi/2).
    gen_mat = 1j * logm(S) = diag(0, -pi/2).
    Verify the generator produces a non-trivial result.
    """
    op = qp.S(wires=0)
    wire_order = [0]
    gen = _build_generator(op, wire_order)
    if hasattr(gen, 'values'):
        vals = list(gen.values())
        assert any((abs(v) > 1e-10 for v in vals)), 'Generator should be non-trivial'

def test_qsc_r1_split_pauli_sentence_s6_3():
    """Test splitting a PauliSentence into chunks.
    Create a PauliSentence with 5 terms and split into chunks of size 2.
    """
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({1: 'X'}): 4.0, PauliWord({1: 'Y'}): 5.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 2
    assert len(chunks[2]) == 1
    all_terms = []
    for chunk in chunks:
        all_terms.extend(list(chunk.keys()))
    assert len(all_terms) == 5

def test_qsc_r1_build_generator_invalid_op_gen_s6_4():
    """Test _build_generator raises ValueError for invalid generator.
    """
    op = qp.PhaseShift(0.5, wires=0)
    wire_order = [0]
    invalid_gen = 'not an operator'
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order, op_gen=invalid_gen)

# === Segment 7 ===
import numpy as np
import scipy.linalg
import pennylane as qp
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation, _build_generator

def _make_hamiltonian_exercising_all_pauli_keys():
    """
    H = 1.0*XX + 2.0*YY + 3.0*ZZ + 0.5*XI + 0.7*IX
    Symmetry generators (commute with H):
      tau1 = XY  -> pauli_map "11" (Y on qubit 0), "10" (X on qubit 1)
      tau2 = YX  -> pauli_map "11" (Y on qubit 0), "10" (X on qubit 1)
    Actually let me think more carefully.

    For 2 qubits, binary matrix has 4 columns: [x0, x1, z0, z1].
    We need nullspace vectors that produce all 4 pauli_map keys.

    Let's use a Hamiltonian with known symmetries.
    H = ZZ on 2 qubits.
    Symmetries: XI and IX (both commute with ZZ).
    XI: x=(1,0), z=(0,0) -> "10"->X, "00"->I => XI
    IX: x=(0,1), z=(0,0) -> "00"->I, "10"->X => IX

    To get Y we need a generator with x=1, z=1 on some qubit.
    H = YZ on 2 qubits.
    Symmetries: YI and IY.
    YI: x=(1,0), z=(1,0) -> "11"->Y, "00"->I => YI
    IY: x=(0,1), z=(0,1) -> "00"->I, "11"->Y => IY

    To get Z we need x=0, z=1.
    H = XI on 2 qubits.
    Symmetries: ZI and IX.
    ZI: x=(0,0), z=(1,0) -> "01"->Z, "00"->I => ZI
    IX: x=(0,1), z=(0,0) -> "00"->I, "10"->X => IX

    To get all 4 keys in one call, we need generators that produce I, X, Y, Z.
    Let's try 3 qubits with H = Z0 + Z1 + Z2.
    Symmetries: X0Z1Z2, Z0X1Z2, Z0Z1X2 (each flips one X while keeping Z's).
    Actually the nullspace of the binary matrix for Z0+Z1+Z2...

    Let me think about this differently. The binary matrix encodes
    [x_0,...,x_{n-1}, z_0,...,z_{n-1}] for each Pauli term.
    For H = Z0 + Z1 (2 qubits):
      Z0: x=(0,0), z=(1,0) -> row [0,0,1,0]
      Z1: x=(0,0), z=(0,1) -> row [0,0,0,1]
    RREF: [[0,0,1,0],[0,0,0,1]]
    Kernel: vectors v with v0*row0 + v1*row1 = 0 mod 2
    Free variables: x0, x1 (columns 0,1)
    Kernel basis: [1,0,-0,0]=[1,0,0,0] and [0,1,0,0]=[0,1,0,0]
    Wait, kernel of [[0,0,1,0],[0,0,0,1]]:
    We need M @ v = 0 mod 2 where M is 2x4.
    Actually _kernel computes nullspace of the matrix, meaning M @ v = 0.
    v = [a,b,c,d], M@v = [c, d] = [0,0] mod 2 => c=0, d=0, a,b free.
    So kernel basis: [1,0,0,0] and [0,1,0,0].
    [1,0,0,0]: x=(1,0), z=(0,0) -> "10"->X, "00"->I => XI
    [0,1,0,0]: x=(0,1), z=(0,0) -> "00"->I, "10"->X => IX
    Both give X and I. No Y or Z.

    For H = Y0 + Y1 (2 qubits):
      Y0: x=(1,0), z=(1,0) -> row [1,0,1,0]
      Y1: x=(0,1), z=(0,1) -> row [0,1,0,1]
    RREF: [[1,0,1,0],[0,1,0,1]]
    Kernel: v=[a,b,c,d], M@v=[a+c, b+d]=[0,0] => a=c, b=d.
    Basis: [1,0,1,0] and [0,1,0,1].
    [1,0,1,0]: x=(1,0), z=(1,0) -> "11"->Y, "00"->I => YI
    [0,1,0,1]: x=(0,1), z=(0,1) -> "00"->I, "11"->Y => IY
    Both give Y and I.

    For H = X0 + X1 (2 qubits):
      X0: x=(1,0), z=(0,0) -> row [1,0,0,0]
      X1: x=(0,1), z=(0,0) -> row [0,1,0,0]
    Kernel: v=[a,b,c,d], M@v=[a,b]=[0,0] => a=0,b=0, c,d free.
    Basis: [0,0,1,0] and [0,0,0,1].
    [0,0,1,0]: x=(0,0), z=(1,0) -> "01"->Z, "00"->I => ZI
    [0,0,0,1]: x=(0,0), z=(0,1) -> "00"->I, "01"->Z => IZ
    Both give Z and I.

    To get all 4 keys in a single call, I need a Hamiltonian whose symmetry
    generators include at least one with Y and one with Z.
    Let's try 3 qubits: H = Z0 + Y1.
      Z0: x=(0,0,0), z=(1,0,0) -> row [0,0,0,1,0,0]
      Y1: x=(0,1,0), z=(0,1,0) -> row [0,1,0,0,1,0]
    RREF: [[0,1,0,0,1,0],[0,0,0,1,0,0]]
    Kernel: v=[a,b,c,d,e,f], M@v=[b+e, d]=[0,0] => b=e, d=0. a,c,f free.
    Basis: [1,0,0,0,0,0], [0,0,1,0,0,0], [0,0,0,0,0,1]
    [1,0,0,0,0,0]: x=(1,0,0), z=(0,0,0) -> "10"->X, "00"->I, "00"->I => XI I
    [0,0,1,0,0,0]: x=(0,0,1), z=(0,0,0) -> "00"->I, "00"->I, "10"->X => I IX
    [0,0,0,0,0,1]: x=(0,0,0), z=(0,0,1) -> "00"->I, "00"->I, "01"->Z => I IZ

    Still no Y. Let me try H = Y0 + Z1 on 2 qubits.
      Y0: x=(1,0), z=(1,0) -> row [1,0,1,0]
      Z1: x=(0,0), z=(0,1) -> row [0,0,0,1]
    RREF: [[1,0,1,0],[0,0,0,1]]
    Kernel: v=[a,b,c,d], M@v=[a+c, d]=[0,0] => a=c, d=0. b free.
    Basis: [1,0,1,0] and [0,1,0,0].
    [1,0,1,0]: x=(1,0), z=(1,0) -> "11"->Y, "00"->I => YI
    [0,1,0,0]: x=(0,1), z=(0,0) -> "00"->I, "10"->X => IX

    So we get Y and X and I. Still no Z.

    Let me try H = Y0 + X1 on 2 qubits.
      Y0: x=(1,0), z=(1,0) -> row [1,0,1,0]
      X1: x=(0,1), z=(0,0) -> row [0,1,0,0]
    RREF: [[1,0,1,0],[0,1,0,0]]
    Kernel: v=[a,b,c,d], M@v=[a+c, b]=[0,0] => a=c, b=0. d free.
    Basis: [1,0,1,0] and [0,0,0,1].
    [1,0,1,0]: x=(1,0), z=(1,0) -> "11"->Y, "00"->I => YI
    [0,0,0,1]: x=(0,0), z=(0,1) -> "00"->I, "01"->Z => IZ

    Now we have Y, I, Z, X! Wait: YI gives Y and I. IZ gives I and Z.
    So keys hit: "11"->Y, "00"->I, "01"->Z. Missing "10"->X.

    Let me try 3 qubits: H = Y0 + X1 + Z2.
      Y0: x=(1,0,0), z=(1,0,0) -> row [1,0,0,1,0,0]
      X1: x=(0,1,0), z=(0,0,0) -> row [0,1,0,0,0,0]
      Z2: x=(0,0,0), z=(0,0,1) -> row [0,0,0,0,0,1]
    RREF: [[1,0,0,1,0,0],[0,1,0,0,0,0],[0,0,0,0,0,1]]
    Kernel: v=[a,b,c,d,e,f], M@v=[a+d, b, f]=[0,0,0] => a=d, b=0, f=0. c,e free.
    Basis: [1,0,0,1,0,0], [0,0,1,0,0,0], [0,0,0,0,1,0]
    [1,0,0,1,0,0]: x=(1,0,0), z=(1,0,0) -> "11"->Y, "00"->I, "00"->I => YII
    [0,0,1,0,0,0]: x=(0,0,1), z=(0,0,0) -> "00"->I, "00"->I, "10"->X => IIX
    [0,0,0,0,1,0]: x=(0,0,0), z=(0,0,0) -> "00"->I, "01"->Z, "00"->I => IZI

    Keys: "11"->Y, "00"->I, "10"->X, "01"->Z. ALL FOUR KEYS!

    So H = Y0 + X1 + Z2 on 3 qubits exercises all 4 pauli_map keys.
    """
    h = 1.0 * qp.PauliSentence({PauliWord({0: 'Y'}): 1.0, PauliWord({1: 'X'}): 1.0, PauliWord({2: 'Z'}): 1.0})
    return h

def test_qsc_r2_build_generator_user_provided_op_gen_s7_1():
    """
    Exercise _build_generator L547 path where user provides op_gen.
    This path computes expm(1j * matrix(op_gen) * coeffs) and compares
    with the operation matrix to verify the generator.

    Use RX(theta) with op_gen = PauliX. RX(theta) = exp(-i*theta/2 * X).
    But the code uses expm(1j * gen_mat * coeffs), so we need:
    expm(1j * X * coeffs) = RX(coeffs) where RX has parameter theta.
    RX(theta) = exp(-i*theta/2 * X) = cos(theta/2)*I - i*sin(theta/2)*X
    expm(1j * X * c) = cos(c)*I + i*sin(c)*X
    For these to match up to global phase: c = -theta/2
    But the code checks phase consistency, so let's use a gate where
    the relationship is direct.

    Actually, let's use a simple case: operation = qp.PauliX(wires=[0])
    with parameter... PauliX has no parameters. Let's use qp.RX(0.73).

    RX(theta) = exp(-i*theta/2 * X). The code computes:
    mat1 = expm(1j * matrix(op_gen) * coeffs)
    where coeffs = product of operation.parameters = theta.
    So mat1 = expm(1j * X * theta) = cos(theta)*I + i*sin(theta)*X
    mat2 = RX(theta) = cos(theta/2)*I - i*sin(theta/2)*X

    These differ! The code checks if mat1/mat2 is a global phase.
    cos(theta)*I + i*sin(theta)*X vs cos(theta/2)*I - i*sin(theta/2)*X
    These are NOT proportional in general.

    Let me use a gate where the generator relationship is exact.
    Consider: operation = exp(1j * theta * G) where G is the generator.
    If we set op_gen such that expm(1j * G * theta) = operation, it works.

    Let's use: operation = qp.PauliY(wires=[0]) with no params...
    No, we need parameters for L542-547.

    Let's try: operation = qp.RZ(theta) with op_gen = qp.PauliZ(wires=[0]).
    RZ(theta) = exp(-i*theta/2 * Z) = diag(exp(-i*theta/2), exp(i*theta/2))
    expm(1j * Z * theta) = expm(1j*theta*[[1,0],[0,-1]]) = diag(exp(i*theta), exp(-i*theta))
    These are NOT the same. RZ uses -theta/2, but code uses +theta.

    Hmm, let me look at the code more carefully. The code at L547:
    mat1 = scipy.linalg.expm(1j * qp.matrix(op_gen, wire_order=wire_order) * coeffs)
    mat2 = qp.matrix(operation, wire_order=wire_order)
    phase = mat1 / mat2 (element-wise where mat1 != 0)
    Then checks if phase/phase[0] is all ones (global phase check).

    So it checks if expm(1j * G * theta) = e^{i*alpha} * U(theta) for some global phase alpha.

    For RX(theta): U = cos(theta/2)*I - i*sin(theta/2)*X
    expm(1j * X * theta) = cos(theta)*I + i*sin(theta)*X

    Let's check if these are proportional:
    cos(theta)*I + i*sin(theta)*X = e^{i*alpha} * (cos(theta/2)*I - i*sin(theta/2)*X)
    Comparing I component: cos(theta) = e^{i*alpha} * cos(theta/2)
    Comparing X component: i*sin(theta) = e^{i*alpha} * (-i*sin(theta/2))
    From I: e^{i*alpha} = cos(theta)/cos(theta/2)
    From X: e^{i*alpha} = -i*sin(theta)/(-i*sin(theta/2)) = sin(theta)/sin(theta/2) = 2*cos(theta/2)

    So we need cos(theta)/cos(theta/2) = 2*cos(theta/2)
    cos(theta) = 2*cos^2(theta/2) = 1 + cos(theta)
    0 = 1. Contradiction! So RX with op_gen=X doesn't work.

    Let me try a different approach. Use a gate that IS exp(1j*theta*G).
    For example, if operation = expm(1j * theta * Z), then op_gen = Z works.
    expm(1j * theta * Z) = diag(exp(i*theta), exp(-i*theta))

    In PennyLane, what gate is this? It's like RZ but with +theta instead of -theta/2.
    Actually, let's just construct a custom operation.

    Better: use op_gen = -0.5 * PauliZ, and operation = RZ(theta).
    Then expm(1j * (-0.5*Z) * theta) = expm(-1j*theta/2 * Z) = RZ(theta). Exact match!

    But op_gen needs to be a valid operator type. Let's use:
    op_gen = qp.s_prod(-0.5, qp.PauliZ(wires=[0]))
    """
    wire_order = [0]
    theta = 0.73
    operation = qp.RZ(theta, wires=[0])
    op_gen = qp.s_prod(-0.5, qp.PauliZ(wires=[0]))
    result = _build_generator(operation, wire_order, op_gen=op_gen)
    assert result is not None
    G_mat = qp.matrix(op_gen, wire_order=wire_order)
    reconstructed = scipy.linalg.expm(1j * G_mat * theta)
    rz_mat = qp.matrix(operation, wire_order=wire_order)
    np.testing.assert_allclose(reconstructed, rz_mat, rtol=1e-06, atol=1e-07)
    if hasattr(result, 'keys'):
        for pw, coeff in result.items():
            word_dict = dict(pw)
            assert word_dict.get(0, 'I') == 'Z'
            np.testing.assert_allclose(coeff, -0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_build_generator_invalid_op_gen_s7_2():
    """
    Verify that _build_generator raises ValueError when op_gen is not a valid
    operator type (L537-538 exception path).
    """
    wire_order = [0]
    operation = qp.RZ(0.5, wires=[0])
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(operation, wire_order, op_gen='not_an_operator')

def test_qsc_r2_build_generator_wrong_generator_s7_3():
    """
    Verify that _build_generator raises ValueError when the provided op_gen
    is not the correct generator for the operation (L552-553 path).
    """
    wire_order = [0]
    operation = qp.RZ(0.5, wires=[0])
    wrong_gen = qp.PauliX(wires=[0])
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(operation, wire_order, op_gen=wrong_gen)
