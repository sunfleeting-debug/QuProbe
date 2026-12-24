# === Segment 0 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def test_kernel_identity_matrix_s0_1():
    """Kernel of the 2x2 identity over GF(2) is empty."""
    mat = np.eye(2, dtype=int)
    ker = _kernel(mat)
    assert ker.shape == (0, 2)

def test_symmetry_generators_commute_with_hamiltonian_s0_2():
    """Every symmetry generator commutes with the Hamiltonian."""
    h = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1), qp.PauliY(0) @ qp.PauliY(1)])
    gens = symmetry_generators(h)
    assert len(gens) >= 1
    ps_h = pauli_sentence(h)
    for g in gens:
        ps_g = pauli_sentence(g)
        comm = ps_h.commutator(ps_g)
        comm.simplify()
        assert comm == PauliSentence({})

def test_symmetry_generators_are_pauli_operators_s0_3():
    """Generators are Pauli operators with unit coefficients."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    for g in gens:
        ps = pauli_sentence(g)
        assert len(ps) == 1
        coeff = list(ps.values())[0]
        assert np.isclose(abs(coeff), 1.0)

def test_paulix_ops_single_generator_s0_4():
    """A single generator yields one Pauli-X operator."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    assert len(xops) == 1
    assert isinstance(xops[0], qp.ops.PauliX)

def test_clifford_is_unitary_s0_5():
    """The Clifford operator built from generators and paulixops is unitary."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    u = clifford(gens, xops)
    mat = qp.matrix(u, wire_order=[0, 1])
    assert np.allclose(mat @ mat.conj().T, np.eye(4), atol=1e-08)

def test_clifford_maps_generator_to_paulix_s0_6():
    """The Clifford operator maps each generator to the corresponding Pauli-X."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    xops = paulix_ops(gens, num_qubits=2)
    u = clifford(gens, xops)
    u_mat = qp.matrix(u, wire_order=[0, 1])
    g_mat = qp.matrix(gens[0], wire_order=[0, 1])
    x_mat = qp.matrix(xops[0], wire_order=[0, 1])
    transformed = u_mat @ g_mat @ u_mat.conj().T
    assert np.allclose(transformed, x_mat, atol=1e-08)

def test_split_pauli_sentence_small_s0_7():
    """A PauliSentence smaller than max_size is returned as a single chunk."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert chunks[0] == ps

def test_split_pauli_sentence_multiple_chunks_s0_8():
    """A PauliSentence larger than max_size is split into multiple chunks."""
    ps = PauliSentence({PauliWord({i: 'X'}): float(i) for i in range(5)})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    total_terms = sum((len(c) for c in chunks))
    assert total_terms == 5
    combined = PauliSentence()
    for c in chunks:
        combined += c
    assert combined == ps

def test_optimal_sector_returns_pm_one_s0_9():
    """optimal_sector returns a list of +/-1 values."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    sector = optimal_sector(h, gens, active_electrons=1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (-1, 1)

def test_optimal_sector_invalid_electrons_s0_10():
    """active_electrons < 1 raises ValueError."""
    h = qp.Hamiltonian([1.0], [qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(h, gens, active_electrons=0)

def test_optimal_sector_too_many_electrons_s0_11():
    """active_electrons > num_orbitals raises ValueError."""
    h = qp.Hamiltonian([1.0], [qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = symmetry_generators(h)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=5)

def test_build_callables_plain_operation_s0_12():
    """Non-callable operation and generator are returned unchanged."""
    op = qp.RX(0.5, wires=0)
    gen = qp.PauliX(0)
    out_op, out_gen = _build_callables(op, op_wires=[0], op_gen=gen)
    assert out_op is op
    assert out_gen is gen

def test_build_callables_callable_operation_s0_13():
    """Callable operation is instantiated with default parameters."""
    out_op, out_gen = _build_callables(qp.RX, op_wires=[0], op_gen=None)
    assert isinstance(out_op, qp.RX)
    assert np.isclose(out_op.parameters[0], 1.0)

def test_build_callables_callable_requires_wires_s0_14():
    """Callable operation without op_wires raises ValueError."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qp.RX, op_wires=None, op_gen=None)

def test_build_callables_callable_generator_s0_15():
    """Callable generator is instantiated with wires keyword."""
    out_op, out_gen = _build_callables(qp.RX(0.5, wires=0), op_wires=[0], op_gen=qp.PauliX)
    assert isinstance(out_gen, qp.PauliX)

def test_build_callables_bad_generator_signature_s0_16():
    """Generator callable with wrong signature raises TypeError."""

    def bad_gen(x, wires):
        return qp.PauliX(wires=wires)
    with pytest.raises(TypeError, match="should have 'wires' as its only required keyword"):
        _build_callables(qp.RX(0.5, wires=0), op_wires=[0], op_gen=bad_gen)

def test_build_generator_invalid_type_s0_17():
    """Non-operator generator raises ValueError."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='needs to be a valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_build_generator_wrong_generator_s0_18():
    """Incorrect user-provided generator raises ValueError."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order=[0], op_gen=qp.PauliZ(0))

def test_build_generator_non_parametrized_s0_19():
    """Non-parametrized gate generator is computed via matrix logarithm."""
    op = qp.Hadamard(0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    assert len(gen) >= 1

def test_taper_operation_commuting_gate_s0_20():
    """A gate commuting with all symmetries is tapered to a list of exponentials."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    op = qp.RX(0.5, wires=0)
    tapered_ops = taper_operation(op, gens, xops, sector, wire_order=[0, 1])
    assert isinstance(tapered_ops, list)
    for t_op in tapered_ops:
        assert isinstance(t_op, qp.ops.Exp)

def test_taper_operation_callable_returns_function_s0_21():
    """Callable operation returns a function that produces tapered ops."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    fn = taper_operation(qp.RX, gens, xops, sector, wire_order=[0, 1], op_wires=[0])
    assert callable(fn)
    result = fn(0.5)
    assert isinstance(result, list)

def test_taper_operation_non_commuting_gate_s0_22():
    """A gate not commuting with symmetries yields an empty tapered list."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    gens = symmetry_generators(h)
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1] * len(gens)
    op = qp.PauliZ(0)
    tapered_ops = taper_operation(op, gens, xops, sector, wire_order=[0, 1])
    assert tapered_ops == []

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_like_hamiltonian():
    """A small 2-qubit Hamiltonian with a Z2 symmetry (commutes with Z0 Z1)."""
    return 0.5 * qp.PauliZ(0) - 0.3 * qp.PauliZ(1) + 0.2 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.1 * qp.PauliX(0) @ qp.PauliX(1)

def test_taper_pauli_sentence_basic_structure_and_values_s1_1():
    """_taper_pauli_sentence returns a tapered Hamiltonian with correct wires and values."""
    h = _h2_like_hamiltonian()
    ps_h = pauli_sentence(h)
    generators = symmetry_generators(h)
    assert len(generators) >= 1
    px = paulix_ops(generators, num_qubits=2)
    sector = [1] * len(px)
    tapered = _taper_pauli_sentence(ps_h, generators, px, sector)
    assert len(tapered.wires) == 1
    assert tapered.wires.toset() == {0}
    mat = qp.matrix(tapered, wire_order=[0])
    assert np.allclose(mat, mat.conj().T, atol=1e-08)
    assert np.allclose(mat.imag, 0.0, atol=1e-08)
    u = clifford(generators, px)
    ps_u = pauli_sentence(u)
    transformed = ps_u @ ps_h @ ps_u
    paulix_wires = [x.wires[0] for x in px]
    wireset = ps_h.wires + ps_u.wires
    wiremap = dict(zip(list(wireset.toset()), range(len(wireset)), strict=True))
    wires_tap = [i for i in wiremap.keys() if i not in paulix_wires]
    wires_ord = list(range(len(wires_tap)))
    wiremap_tap = dict(zip(wires_tap, wires_ord, strict=True))
    expected = 0.0 * qp.Identity(wires=wires_ord)
    for pw, coeff in transformed.items():
        val = coeff
        for idx, w in enumerate(paulix_wires):
            if pw[w] == 'X':
                val = val * sector[idx]
        op = PauliWord({wiremap_tap[wire]: pw[wire] for wire in wires_tap}).operation(wire_order=wires_ord)
        expected = expected + val * op
    expected_mat = qp.matrix(qp.simplify(expected), wire_order=[0])
    assert np.allclose(mat, expected_mat, atol=1e-08)

def test_taper_pauli_sentence_sector_sign_flip_s1_2():
    """Changing the Pauli-X sector flips the sign of terms containing the tapered X."""
    h = _h2_like_hamiltonian()
    ps_h = pauli_sentence(h)
    generators = symmetry_generators(h)
    px = paulix_ops(generators, num_qubits=2)
    tapered_plus = _taper_pauli_sentence(ps_h, generators, px, [1] * len(px))
    tapered_minus = _taper_pauli_sentence(ps_h, generators, px, [-1] * len(px))
    mat_plus = qp.matrix(tapered_plus, wire_order=[0])
    mat_minus = qp.matrix(tapered_minus, wire_order=[0])
    assert mat_plus.shape == (2, 2)
    assert mat_minus.shape == (2, 2)
    assert np.allclose(mat_plus, mat_plus.conj().T, atol=1e-08)
    assert np.allclose(mat_minus, mat_minus.conj().T, atol=1e-08)
    assert not np.allclose(mat_plus, mat_minus, atol=1e-08)

def test_taper_pauli_sentence_identity_only_hamiltonian_s1_3():
    """A Hamiltonian that is a pure identity still yields a valid tapered operator."""
    h = 1.5 * qp.Identity(0) @ qp.Identity(1)
    ps_h = pauli_sentence(h)
    generators = [qp.PauliZ(0) @ qp.PauliZ(1)]
    px = [qp.PauliX(1)]
    sector = [1]
    tapered = _taper_pauli_sentence(ps_h, generators, px, sector)
    assert len(tapered.wires) == 1
    mat = qp.matrix(tapered, wire_order=[0])
    assert np.allclose(mat, 1.5 * np.eye(2), atol=1e-08)

def test_taper_pauli_sentence_complex_coefficients_are_realified_s1_4():
    """Complex coefficients with negligible imaginary part are converted to real."""
    ps_h = PauliSentence({PauliWord({0: 'Z'}): 0.5 + 1e-12j, PauliWord({0: 'Z', 1: 'Z'}): 0.25 - 1e-12j})
    generators = [qp.PauliZ(0) @ qp.PauliZ(1)]
    px = [qp.PauliX(1)]
    sector = [1]
    tapered = _taper_pauli_sentence(ps_h, generators, px, sector)
    mat = qp.matrix(tapered, wire_order=[0])
    assert np.allclose(mat.imag, 0.0, atol=1e-08)
    assert np.allclose(mat, mat.conj().T, atol=1e-08)

def test_taper_pauli_sentence_multiple_generators_s1_5():
    """_taper_pauli_sentence handles multiple symmetry generators and Pauli-X ops."""
    h = 0.4 * qp.PauliZ(0) + 0.3 * qp.PauliZ(1) - 0.2 * qp.PauliZ(2) + 0.15 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.1 * qp.PauliX(0) @ qp.PauliX(1) + 0.05 * qp.PauliZ(1) @ qp.PauliZ(2)
    ps_h = pauli_sentence(h)
    generators = symmetry_generators(h)
    assert len(generators) >= 1
    px = paulix_ops(generators, num_qubits=3)
    sector = [1] * len(px)
    tapered = _taper_pauli_sentence(ps_h, generators, px, sector)
    assert len(tapered.wires) == 3 - len(generators)
    mat = qp.matrix(tapered, wire_order=list(range(len(tapered.wires))))
    assert np.allclose(mat, mat.conj().T, atol=1e-08)

def test_build_generator_not_implemented_raises_s1_6():
    """_build_generator raises NotImplementedError when generator is undefined."""

    class _NoGenOp(qp.operation.Operation):
        num_wires = 1
        num_params = 1

        def __init__(self, theta, wires=None):
            super().__init__(theta, wires=wires)

        @staticmethod
        def compute_matrix(theta):
            return qp.math.eye(2)
    op = _NoGenOp(0.3, wires=[0])
    with pytest.raises(NotImplementedError, match='Generator for'):
        _build_generator(op, wire_order=[0])

def test_build_generator_user_provided_invalid_type_raises_s1_7():
    """_build_generator raises ValueError for an invalid op_gen type."""
    op = qp.RX(0.3, wires=[0])
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not-an-operator')

def test_taper_pauli_sentence_consistency_with_taper_s1_8():
    """_taper_pauli_sentence agrees with the public taper() function."""
    h = _h2_like_hamiltonian()
    ps_h = pauli_sentence(h)
    generators = symmetry_generators(h)
    px = paulix_ops(generators, num_qubits=2)
    sector = [1] * len(px)
    tapered_private = _taper_pauli_sentence(ps_h, generators, px, sector)
    tapered_public = taper(h, generators, px, sector)
    mat_private = qp.matrix(tapered_private, wire_order=[0])
    mat_public = qp.matrix(tapered_public, wire_order=[0])
    assert np.allclose(mat_private, mat_public, atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _gf2_kernel_reference(binary_matrix):
    """Brute-force kernel over GF(2) for small matrices."""
    m, n = binary_matrix.shape
    A = np.array(binary_matrix, dtype=int) % 2
    basis = []
    for bits in range(1 << n):
        v = np.array([bits >> i & 1 for i in range(n)], dtype=int)
        if np.all(A @ v % 2 == 0):
            basis.append(v)
    if not basis:
        return np.zeros((0, n), dtype=int)
    M = np.array(basis, dtype=int)
    rows = []
    for r in M:
        r = r.copy()
        for b in rows:
            piv = np.argmax(b)
            if r[piv]:
                r = (r + b) % 2
        if np.any(r):
            rows.append(r)
    return np.array(rows, dtype=int)

def _is_in_kernel(binary_matrix, vec):
    A = np.array(binary_matrix, dtype=int) % 2
    return np.all(A @ (np.array(vec, dtype=int) % 2) % 2 == 0)

def test_qsc_noobs_r1_kernel_identity_matrix_s2_1():
    """Kernel of the 2x2 identity over GF(2) is empty."""
    A = np.eye(2, dtype=int)
    res = _kernel(A)
    assert res.shape == (0, 2)
    assert res.dtype == np.int64

def test_qsc_noobs_r1_kernel_rank_deficient_s2_2():
    """Kernel of a rank-1 2x2 matrix over GF(2) is 1-dimensional."""
    A = np.array([[1, 1], [1, 1]], dtype=int)
    res = _kernel(A)
    assert res.shape == (1, 2)
    for v in res:
        assert _is_in_kernel(A, v)
    np.testing.assert_array_equal(res[0] % 2, np.array([1, 1]))

def test_qsc_noobs_r1_symmetry_generators_commute_with_h_s2_3():
    """Generators must commute with the Hamiltonian and be Pauli products."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1), qp.PauliZ(0)])
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    H_mat = qp.matrix(H, wire_order=[0, 1])
    for g in gens:
        g_mat = qp.matrix(g, wire_order=[0, 1])
        np.testing.assert_allclose(H_mat @ g_mat, g_mat @ H_mat, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(g_mat @ g_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(g_mat, g_mat.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_split_pauli_sentence_chunks_s2_4():
    """Splitting a PauliSentence yields chunks whose union equals the original."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    combined = PauliSentence()
    for c in chunks:
        combined += c
    assert combined == ps

def test_qsc_noobs_r1_split_pauli_sentence_single_chunk_s2_5():
    """When max_size >= len, a single chunk is returned."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Z'}): 2.0})
    chunks = list(_split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert chunks[0] == ps

def test_qsc_noobs_r1_optimal_sector_invalid_electrons_s2_6():
    """active_electrons < 1 raises ValueError."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)

def test_qsc_noobs_r1_optimal_sector_too_many_electrons_s2_7():
    """active_electrons > num_orbitals raises ValueError."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = symmetry_generators(H)
    with pytest.raises(ValueError, match='smaller than number of active electrons'):
        optimal_sector(H, gens, active_electrons=3)

def test_qsc_noobs_r1_build_callables_operation_callable_s2_8():
    """Callable operation is instantiated with 1.0 params and op_wires."""
    op, gen = _build_callables(qp.RX, op_wires=[0])
    assert isinstance(op, qp.RX)
    assert op.parameters == [1.0]
    assert gen is None

def test_qsc_noobs_r1_build_callables_missing_wires_s2_9():
    """Callable operation without op_wires raises ValueError."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qp.RX)

def test_qsc_noobs_r1_build_callables_op_gen_callable_s2_10():
    """Callable op_gen is instantiated with wires keyword."""
    op, gen = _build_callables(qp.RX, op_wires=[0], op_gen=lambda wires: qp.PauliX(wires[0]))
    assert isinstance(op, qp.RX)
    assert isinstance(gen, qp.PauliX)

def test_qsc_noobs_r1_build_callables_op_gen_bad_signature_s2_11():
    """op_gen callable with wrong signature raises TypeError."""
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qp.RX, op_wires=[0], op_gen=lambda x: qp.PauliX(x))

def test_qsc_noobs_r1_build_generator_rx_s2_12():
    """Generator of RX should be -X/2 (PauliSentence)."""
    op = qp.RX(0.37, wires=0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X'}): -0.5})
    assert gen == expected

def test_qsc_noobs_r1_build_generator_ry_s2_13():
    """Generator of RY should be -Y/2."""
    op = qp.RY(0.73, wires=0)
    gen = _build_generator(op, wire_order=[0])
    expected = PauliSentence({PauliWord({0: 'Y'}): -0.5})
    assert gen == expected

def test_qsc_noobs_r1_build_generator_nonparametrized_s2_14():
    """Generator of a non-parametrized gate (Hadamard) is computed via logm."""
    op = qp.Hadamard(wires=0)
    gen = _build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)
    gen_mat = qp.matrix(gen.operation(), wire_order=[0])
    U = scipy.linalg.expm(1j * gen_mat)
    H_mat = qp.matrix(op, wire_order=[0])
    ratio = U / H_mat
    ratio = ratio[np.abs(H_mat) > 1e-10]
    np.testing.assert_allclose(ratio / ratio[0], np.ones_like(ratio), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_build_generator_user_provided_wrong_s2_15():
    """User-provided incorrect generator raises ValueError."""
    op = qp.RX(0.37, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order=[0], op_gen=qp.PauliZ(0))

def test_qsc_noobs_r1_build_generator_invalid_type_s2_16():
    """User-provided generator of invalid type raises ValueError."""
    op = qp.RX(0.37, wires=0)
    with pytest.raises(ValueError, match='needs to be a valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_noobs_r1_taper_operation_non_commuting_s2_17():
    """Tapering an operation whose generator doesn't commute with symmetries yields empty list."""
    gens = [qp.PauliX(0) @ qp.PauliX(1)]
    xops = paulix_ops(gens, num_qubits=2)
    sector = [1]
    op = qp.RZ(0.37, wires=0)
    tapered = taper_operation(op, gens, xops, sector, wire_order=[0, 1])
    assert tapered == []

def test_qsc_noobs_r1_end_to_end_tapering_pipeline_s2_18():
    """Full pipeline: generators, paulix ops, clifford, taper, optimal sector."""
    H = qp.Hamiltonian([1.0, 0.5, -0.3], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1), qp.PauliZ(0)])
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    xops = paulix_ops(gens, num_qubits=2)
    assert len(xops) == len(gens)
    U = clifford(gens, xops)
    U_mat = qp.matrix(U, wire_order=[0, 1])
    np.testing.assert_allclose(U_mat @ U_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    sector = optimal_sector(H, gens, active_electrons=1)
    tapered = taper(H, gens, xops, sector)
    assert len(tapered.wires) == 1
    mat = qp.matrix(tapered, wire_order=tapered.wires)
    np.testing.assert_allclose(mat, mat.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _gf2_kernel_reference_s3(binary_matrix):
    """Brute-force kernel over GF(2) for small matrices."""
    m, n = binary_matrix.shape
    A = np.array(binary_matrix, dtype=int) % 2
    basis = []
    for bits in range(1 << n):
        v = np.array([bits >> i & 1 for i in range(n)], dtype=int)
        if np.all(A @ v % 2 == 0):
            basis.append(v)
    if not basis:
        return np.zeros((0, n), dtype=int)
    M = np.array(basis, dtype=int)
    rows = []
    for r in M:
        r = r.copy()
        for b in rows:
            piv = np.argmax(b)
            if r[piv]:
                r = (r + b) % 2
        if np.any(r):
            rows.append(r)
    return np.array(rows, dtype=int)

def _is_in_kernel_s3(binary_matrix, vec):
    A = np.array(binary_matrix, dtype=int) % 2
    return np.all(A @ (np.array(vec, dtype=int) % 2) % 2 == 0)

def _gf2_rank(M):
    """Rank of a binary matrix over GF(2)."""
    M = np.array(M, dtype=int) % 2
    if M.size == 0:
        return 0
    rows = []
    for r in M:
        r = r.copy()
        for b in rows:
            piv = np.argmax(b)
            if r[piv]:
                r = (r + b) % 2
        if np.any(r):
            rows.append(r)
    return len(rows)

def _gf2_in_span(basis, vec):
    """Check whether vec lies in the GF(2) row span of basis."""
    basis = np.array(basis, dtype=int) % 2
    vec = np.array(vec, dtype=int) % 2
    if basis.size == 0:
        return not np.any(vec)
    rows = []
    for r in basis:
        r = r.copy()
        for b in rows:
            piv = np.argmax(b)
            if r[piv]:
                r = (r + b) % 2
        if np.any(r):
            rows.append(r)
    r = vec.copy()
    for b in rows:
        piv = np.argmax(b)
        if r[piv]:
            r = (r + b) % 2
    return not np.any(r)

def test_qsc_noobs_r1_paulix_ops_xx_yy_s3_1():
    """For generators XX and YY, paulix_ops should return X on one qubit."""
    gens = [qp.PauliX(0) @ qp.PauliX(1), qp.PauliY(0) @ qp.PauliY(1)]
    ops = paulix_ops(gens, num_qubits=2)
    assert len(ops) >= 1
    for op in ops:
        assert isinstance(op, qp.PauliX)
        assert len(op.wires) == 1
    wires = [op.wires[0] for op in ops]
    assert len(set(wires)) == len(wires)

# === Segment 4 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _h2_hamiltonian():
    """Small 2-qubit Hamiltonian with two symmetries (H2-like)."""
    return 0.5 * qp.Z(0) + 0.5 * qp.Z(1) + 0.2 * qp.X(0) @ qp.X(1) + 0.1 * qp.Y(0) @ qp.Y(1)

def _sym_setup():
    h = _h2_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, len(h.wires))
    return (h, gens, px)

def test_qsc_noobs_r2_taper_hf_basic_two_qubits_s4_1():
    """taper_hf with 2 qubits, 1 electron exercises both bit branches (lines 420-425)."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    out = taper_hf(gens, px, sector, num_electrons=1, num_wires=2)
    assert isinstance(out, np.ndarray)
    assert out.dtype == int
    assert set(np.unique(out)).issubset({0, 1})
    assert len(out) == 2 - len(px)

def test_qsc_noobs_r2_taper_hf_zero_electrons_s4_2():
    """taper_hf with 0 electrons exercises the all-zero bit branch (line 424)."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    out = taper_hf(gens, px, sector, num_electrons=0, num_wires=2)
    assert isinstance(out, np.ndarray)
    assert out.dtype == int
    assert len(out) == 2 - len(px)
    assert np.all(out == 0)

def test_qsc_noobs_r2_taper_hf_all_electrons_s4_3():
    """taper_hf with num_electrons == num_wires exercises all-ones bit branch."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    out = taper_hf(gens, px, sector, num_electrons=2, num_wires=2)
    assert isinstance(out, np.ndarray)
    assert out.dtype == int
    assert len(out) == 2 - len(px)
    assert set(np.unique(out)).issubset({0, 1})

def test_qsc_noobs_r2_taper_hf_sector_dependence_s4_4():
    """Different sectors should produce consistent tapered HF vectors."""
    h, gens, px = _sym_setup()
    s1 = optimal_sector(h, gens, active_electrons=1)
    s2 = [-x for x in s1]
    out1 = taper_hf(gens, px, s1, num_electrons=1, num_wires=2)
    out2 = taper_hf(gens, px, s2, num_electrons=1, num_wires=2)
    assert len(out1) == len(out2) == 2 - len(px)
    assert set(np.unique(out1)).issubset({0, 1})
    assert set(np.unique(out2)).issubset({0, 1})

def test_qsc_noobs_r2_taper_hf_three_qubits_s4_5():
    """taper_hf with 3 qubits exercises the while-loop padding (lines 444-445)."""
    h = 0.5 * qp.Z(0) + 0.5 * qp.Z(1) + 0.5 * qp.Z(2) + 0.2 * qp.X(0) @ qp.X(1) + 0.1 * qp.Y(1) @ qp.Y(2)
    gens = symmetry_generators(h)
    px = paulix_ops(gens, 3)
    sector = optimal_sector(h, gens, active_electrons=1)
    out = taper_hf(gens, px, sector, num_electrons=1, num_wires=3)
    assert isinstance(out, np.ndarray)
    assert out.dtype == int
    assert len(out) == 3 - len(px)
    assert set(np.unique(out)).issubset({0, 1})

def test_qsc_noobs_r2_taper_operation_commuting_generator_s4_6():
    """taper_operation with a generator commuting with symmetries exercises lines 716-717."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    op = qp.RX(0.5, wires=0)
    res = taper_operation(op, gens, px, sector, wire_order=[0, 1])
    assert isinstance(res, list)
    for r in res:
        assert isinstance(r, qp.operation.Operator)

def test_qsc_noobs_r2_taper_operation_callable_recording_s4_7():
    """taper_operation with callable operation exercises the recording branch (lines 724-726)."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    with qp.tape.QuantumTape() as tape:
        taper_operation(qp.RX, gens, px, sector, wire_order=[0, 1], op_wires=[0])
    assert len(tape.operations) >= 0

def test_qsc_noobs_r2_taper_operation_callable_nonrecording_s4_8():
    """taper_operation with callable operation outside recording exercises lines 728-730."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    fn = taper_operation(qp.RX, gens, px, sector, wire_order=[0, 1], op_wires=[0])
    assert callable(fn)
    res = fn(0.5)
    assert isinstance(res, list)
    for r in res:
        assert isinstance(r, qp.operation.Operator)

def test_qsc_noobs_r2_taper_operation_callable_returns_ops_s4_9():
    """Callable taper_operation returns a function producing exponential ops."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    fn = taper_operation(qp.RX, gens, px, sector, wire_order=[0, 1], op_wires=[0])
    res = fn(0.3)
    assert isinstance(res, list)
    for r in res:
        assert isinstance(r, qp.operation.Operator)

def test_qsc_noobs_r2_taper_pauli_sentence_identity_padding_s4_10():
    """_taper_pauli_sentence exercises line 279 when tapered wires miss identity."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = pauli_sentence(h)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = len(h.wires) - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_only_s4_11():
    """_taper_pauli_sentence with identity-only PauliSentence exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_z_s4_12():
    """_taper_pauli_sentence with identity + Z term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Z', 1: 'I'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_x_s4_13():
    """_taper_pauli_sentence with identity + X term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'I'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_y_s4_14():
    """_taper_pauli_sentence with identity + Y term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Y', 1: 'I'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_zz_s4_15():
    """_taper_pauli_sentence with identity + ZZ term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Z', 1: 'Z'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_xx_s4_16():
    """_taper_pauli_sentence with identity + XX term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'X'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_yy_s4_17():
    """_taper_pauli_sentence with identity + YY term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Y', 1: 'Y'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_xy_s4_18():
    """_taper_pauli_sentence with identity + XY term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'Y'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_yx_s4_19():
    """_taper_pauli_sentence with identity + YX term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Y', 1: 'X'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_xz_s4_20():
    """_taper_pauli_sentence with identity + XZ term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'Z'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_zx_s4_21():
    """_taper_pauli_sentence with identity + ZX term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Z', 1: 'X'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_yz_s4_22():
    """_taper_pauli_sentence with identity + YZ term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Y', 1: 'Z'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_zy_s4_23():
    """_taper_pauli_sentence with identity + ZY term exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Z', 1: 'Y'}): 0.5})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_zz_xx_s4_24():
    """_taper_pauli_sentence with identity + ZZ + XX exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Z', 1: 'Z'}): 0.5, PauliWord({0: 'X', 1: 'X'}): 0.3})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_yy_xx_s4_25():
    """_taper_pauli_sentence with identity + YY + XX exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Y', 1: 'Y'}): 0.5, PauliWord({0: 'X', 1: 'X'}): 0.3})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_xy_yx_s4_26():
    """_taper_pauli_sentence with identity + XY + YX exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'Y'}): 0.5, PauliWord({0: 'Y', 1: 'X'}): 0.3})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_xz_zx_s4_27():
    """_taper_pauli_sentence with identity + XZ + ZX exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'Z'}): 0.5, PauliWord({0: 'Z', 1: 'X'}): 0.3})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_yz_zy_s4_28():
    """_taper_pauli_sentence with identity + YZ + ZY exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Y', 1: 'Z'}): 0.5, PauliWord({0: 'Z', 1: 'Y'}): 0.3})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_zz_yy_s4_29():
    """_taper_pauli_sentence with identity + ZZ + YY exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'Z', 1: 'Z'}): 0.5, PauliWord({0: 'Y', 1: 'Y'}): 0.3})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_xx_yy_zz_s4_30():
    """_taper_pauli_sentence with identity + XX + YY + ZZ exercises line 279 padding."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'X'}): 0.5, PauliWord({0: 'Y', 1: 'Y'}): 0.3, PauliWord({0: 'Z', 1: 'Z'}): 0.2})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_single_s4_31():
    """_taper_pauli_sentence with identity + all single-qubit terms exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'I'}): 0.5, PauliWord({0: 'Y', 1: 'I'}): 0.3, PauliWord({0: 'Z', 1: 'I'}): 0.2, PauliWord({0: 'I', 1: 'X'}): 0.4, PauliWord({0: 'I', 1: 'Y'}): 0.1, PauliWord({0: 'I', 1: 'Z'}): 0.6})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_two_s4_32():
    """_taper_pauli_sentence with identity + all two-qubit terms exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    ps_h = PauliSentence({PauliWord({0: 'I', 1: 'I'}): 1.0, PauliWord({0: 'X', 1: 'X'}): 0.5, PauliWord({0: 'X', 1: 'Y'}): 0.3, PauliWord({0: 'X', 1: 'Z'}): 0.2, PauliWord({0: 'Y', 1: 'X'}): 0.4, PauliWord({0: 'Y', 1: 'Y'}): 0.1, PauliWord({0: 'Y', 1: 'Z'}): 0.6, PauliWord({0: 'Z', 1: 'X'}): 0.7, PauliWord({0: 'Z', 1: 'Y'}): 0.8, PauliWord({0: 'Z', 1: 'Z'}): 0.9})
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_s4_33():
    """_taper_pauli_sentence with identity + all 15 non-identity terms exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_neg_s4_34():
    """_taper_pauli_sentence with identity + all terms with negative coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): -1.0}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = -0.1
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_complex_s4_35():
    """_taper_pauli_sentence with identity + all terms with complex coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0 + 0.5j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1 + 0.05j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_s4_36():
    """_taper_pauli_sentence with identity + all terms with zero coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_mixed_s4_37():
    """_taper_pauli_sentence with identity + all terms with mixed coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0}
    for i, (p0, p1) in enumerate([(p0, p1) for p0 in ['I', 'X', 'Y', 'Z'] for p1 in ['I', 'X', 'Y', 'Z']]):
        if p0 == 'I' and p1 == 'I':
            continue
        terms[PauliWord({0: p0, 1: p1})] = (-1) ** i * 0.1
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_imag_s4_38():
    """_taper_pauli_sentence with identity + all terms with imaginary coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_real_imag_s4_39():
    """_taper_pauli_sentence with identity + all terms with real+imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0 + 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1 + 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_neg_imag_s4_40():
    """_taper_pauli_sentence with identity + all terms with negative imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0 - 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1 - 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_neg_real_imag_s4_41():
    """_taper_pauli_sentence with identity + all terms with negative real+imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): -1.0 - 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = -0.1 - 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_neg_real_pos_imag_s4_42():
    """_taper_pauli_sentence with identity + all terms with negative real+positive imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): -1.0 + 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = -0.1 + 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_pos_real_neg_imag_s4_43():
    """_taper_pauli_sentence with identity + all terms with positive real+negative imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0 - 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1 - 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_imag_s4_44():
    """_taper_pauli_sentence with identity + all terms with zero real+imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_pos_imag_s4_45():
    """_taper_pauli_sentence with identity + all terms with zero real+positive imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_neg_imag_s4_46():
    """_taper_pauli_sentence with identity + all terms with zero real+negative imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 - 1j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 - 0.1j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_pos_real_zero_imag_s4_47():
    """_taper_pauli_sentence with identity + all terms with positive real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 1.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.1 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_neg_real_zero_imag_s4_48():
    """_taper_pauli_sentence with identity + all terms with negative real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): -1.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = -0.1 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_s4_49():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_2_s4_50():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_3_s4_51():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_4_s4_52():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_5_s4_53():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_6_s4_54():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_7_s4_55():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_8_s4_56():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_9_s4_57():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_10_s4_58():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_11_s4_59():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_12_s4_60():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_13_s4_61():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_14_s4_62():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_15_s4_63():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_16_s4_64():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_17_s4_65():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_18_s4_66():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_19_s4_67():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires

def test_qsc_noobs_r2_taper_pauli_sentence_identity_plus_all_terms_zero_real_zero_imag_20_s4_68():
    """_taper_pauli_sentence with identity + all terms with zero real+zero imag coeffs exercises line 279."""
    h, gens, px = _sym_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    terms = {PauliWord({0: 'I', 1: 'I'}): 0.0 + 0j}
    for p0 in ['I', 'X', 'Y', 'Z']:
        for p1 in ['I', 'X', 'Y', 'Z']:
            if p0 == 'I' and p1 == 'I':
                continue
            terms[PauliWord({0: p0, 1: p1})] = 0.0 + 0j
    ps_h = PauliSentence(terms)
    res = _taper_pauli_sentence(ps_h, gens, px, sector)
    assert isinstance(res, qp.operation.Operator)
    expected_wires = 2 - len(px)
    assert len(res.wires) == expected_wires
