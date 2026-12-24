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

def _pauli_map():
    return {'00': 'I', '10': 'X', '11': 'Y', '01': 'Z'}

def _expected_generator_from_nullvec(null_vector, num_qubits):
    """First-principles reconstruction of the symmetry generator from a null vector."""
    pm = _pauli_map()
    tau = {}
    for idx, (x, z) in enumerate(zip(null_vector[:num_qubits], null_vector[num_qubits:])):
        tau[idx] = pm[f'{x}{z}']
    return PauliWord(tau)

def _simple_taper_setup():
    """A compact, deterministic tapering setup on 2 qubits."""
    H = qp.Z(0) @ qp.Z(1) + 0.5 * qp.X(0) @ qp.X(1)
    gens = symmetry_generators(H)
    px = paulix_ops(gens, num_qubits=2)
    sector = optimal_sector(H, gens, active_electrons=1)
    return (H, gens, px, sector)

def test_qsc_r1_kernel_exact_nullspace_s2_1():
    """_kernel returns the exact Z2 nullspace of a binary matrix."""
    bmat = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    null = _kernel(bmat)
    for v in null:
        np.testing.assert_array_equal(bmat @ v % 2, np.zeros(bmat.shape[0], dtype=int))
    assert null.shape[0] == bmat.shape[1] - 2

def test_qsc_r1_split_pauli_sentence_chunking_s2_2():
    """_split_pauli_sentence splits into chunks of at most max_size terms."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert all((len(c) <= 2 for c in chunks))
    merged = PauliSentence()
    for c in chunks:
        merged += c
    assert set(merged.keys()) == set(ps.keys())
    for pw in ps:
        np.testing.assert_allclose(merged[pw], ps[pw], rtol=1e-06, atol=1e-07)

def test_qsc_r1_optimal_sector_validation_errors_s2_3():
    """optimal_sector raises ValueError for invalid electron counts."""
    H = qp.Z(0) @ qp.Z(1)
    gens = symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(H, gens, active_electrons=5)

def test_qsc_r1_build_callables_errors_s2_4():
    """_build_callables raises for missing wires / bad generator signature."""

    def op_factory(theta, wires):
        return qp.RX(theta, wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(op_factory, op_wires=None)

    def bad_gen(not_wires):
        return qp.Z(0)
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qp.RX(0.5, wires=0), op_wires=Wires([0]), op_gen=bad_gen)

def test_qsc_r1_build_generator_invalid_user_gen_s2_5():
    """_build_generator rejects a user-provided generator that is not a valid operator."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order=Wires([0]), op_gen='not_an_operator')

def test_qsc_r1_build_generator_wrong_user_gen_s2_6():
    """_build_generator rejects a user-provided generator that does not match the operation."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order=Wires([0]), op_gen=qp.Z(0))

def test_qsc_r1_taper_operation_noncommuting_generator_s2_7():
    """When the generator does not commute with symmetries, the tapered op is empty."""
    H = qp.Z(0) @ qp.Z(1) + 0.5 * qp.X(0) @ qp.X(1)
    gens = symmetry_generators(H)
    px = paulix_ops(gens, num_qubits=2)
    sector = optimal_sector(H, gens, active_electrons=1)
    op = qp.RY(0.37, wires=0)
    tapered = taper_operation(op, gens, px, sector, wire_order=Wires([0, 1]))
    assert tapered == []

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _pauli_map_s3():
    return {'00': 'I', '10': 'X', '11': 'Y', '01': 'Z'}

def _expected_generator_from_nullvec_s3(null_vector, num_qubits):
    """First-principles reconstruction of the symmetry generator from a null vector."""
    pm = _pauli_map_s3()
    tau = {}
    for idx, (x, z) in enumerate(zip(null_vector[:num_qubits], null_vector[num_qubits:])):
        tau[idx] = pm[f'{x}{z}']
    return PauliWord(tau)

def _binary_matrix_from_ops(ops, num_qubits):
    """Build the (num_ops, 2*num_qubits) binary symplectic matrix for Pauli ops."""
    rows = []
    for op in ops:
        ps = pauli_sentence(op)
        assert len(ps) == 1
        (pw, _), = ps.items()
        x = [0] * num_qubits
        z = [0] * num_qubits
        for w, letter in pw.items():
            if letter in ('X', 'Y'):
                x[w] = 1
            if letter in ('Z', 'Y'):
                z[w] = 1
        rows.append(x + z)
    return np.array(rows, dtype=int)

def test_qsc_r1_build_generator_nonparam_complex_phase_s3_1():
    """Non-parametrized gate with a genuine complex phase -> nonzero Im(logm)."""
    op = qp.S(0)
    gen = _build_generator(op, wire_order=Wires([0]))
    mat = qp.matrix(op, wire_order=Wires([0]))
    logm = scipy.linalg.logm(mat)
    assert np.max(np.abs(np.imag(logm))) > 0.1
    gen_mat = 1j * logm
    ref_ps = qp.pauli_decompose(gen_mat, wire_order=Wires([0]), hide_identity=True, pauli=True)
    ref_ps.simplify()
    ref_ps.pop(PauliWord({}), 0.0)
    assert isinstance(gen, PauliSentence)
    assert set(gen.keys()) == set(ref_ps.keys())
    for pw in ref_ps:
        np.testing.assert_allclose(gen[pw], ref_ps[pw], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(gen[PauliWord({0: 'Z'})], np.pi / 4, rtol=1e-06, atol=1e-07)

def test_qsc_r1_build_generator_nonparam_T_gate_phase_s3_2():
    """T gate: diag(1, exp(i pi/4)) -> generator = (pi/8) Z."""
    op = qp.T(0)
    gen = _build_generator(op, wire_order=Wires([0]))
    mat = qp.matrix(op, wire_order=Wires([0]))
    logm = scipy.linalg.logm(mat)
    assert np.max(np.abs(np.imag(logm))) > 0.1
    np.testing.assert_allclose(gen[PauliWord({0: 'Z'})], np.pi / 8, rtol=1e-06, atol=1e-07)
    assert set(gen.keys()) == {PauliWord({0: 'Z'})}

# === Segment 4 ===
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.wires import Wires
from pennylane.qchem.tapering import _kernel, symmetry_generators, paulix_ops, clifford, _split_pauli_sentence, _taper_pauli_sentence, taper, optimal_sector, taper_hf, _build_callables, _build_generator, taper_operation

def _two_qubit_hamiltonian():
    """A 2-qubit Hamiltonian with two independent Z2 symmetries (X0X1 and Z0Z1)."""
    return 0.5 * qp.PauliX(0) @ qp.PauliX(1) + 0.3 * qp.PauliZ(0) @ qp.PauliZ(1) + 0.2 * qp.PauliZ(0) - 0.1 * qp.PauliZ(1)

def _symmetry_setup():
    h = _two_qubit_hamiltonian()
    gens = symmetry_generators(h)
    px = paulix_ops(gens, num_qubits=2)
    return (h, gens, px)

def test_qsc_r2_taper_hf_single_electron_s4_1():
    """taper_hf with num_electrons=1 exercises the bit==1 branch and the transpose loop."""
    h, gens, px = _symmetry_setup()
    sector = optimal_sector(h, gens, active_electrons=1)
    hf_tapered = taper_hf(gens, px, sector, num_electrons=1, num_wires=2)
    assert len(hf_tapered) == 0 or set(np.unique(hf_tapered)).issubset({0, 1})

def test_qsc_r2_taper_operation_noncommuting_generator_empty_s4_2():
    """A generator that does not commute with symmetries yields an empty tapered list."""
    h, gens, px = _symmetry_setup()
    sector = optimal_sector(h, gens, active_electrons=2)
    op = qp.RY(0.5, wires=0)
    tapered_ops = taper_operation(op, gens, px, sector, wire_order=[0, 1], op_wires=[0])
    assert tapered_ops == []

def test_qsc_r2_taper_pauli_sentence_identity_padding_s4_3():
    """Tapering a Hamiltonian whose tapered form misses a wire triggers L279 padding."""
    h, gens, px = _symmetry_setup()
    sector = optimal_sector(h, gens, active_electrons=2)
    ps = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0})
    tapered = _taper_pauli_sentence(ps, gens, px, sector)
    assert isinstance(tapered, qp.operation.Operator)
    mat = qp.matrix(tapered)
    assert mat.shape[0] == mat.shape[1]

def test_qsc_r2_taper_pauli_sentence_complex_coeffs_s4_4():
    """Tapering with complex coefficients preserves the imaginary part."""
    h, gens, px = _symmetry_setup()
    sector = optimal_sector(h, gens, active_electrons=2)
    ps = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0 + 0.5j})
    tapered = _taper_pauli_sentence(ps, gens, px, sector)
    mat = qp.matrix(tapered)
    assert np.max(np.abs(np.imag(mat))) > 1e-06

def test_qsc_r2_taper_preserves_spectrum_in_sector_s4_5():
    """The tapered Hamiltonian's spectrum must be a subset of the original spectrum."""
    h, gens, px = _symmetry_setup()
    sector = optimal_sector(h, gens, active_electrons=2)
    h_tapered = taper(h, gens, px, sector)
    h_mat = qp.matrix(h, wire_order=[0, 1])
    ht_mat = qp.matrix(h_tapered, wire_order=list(range(len(h_tapered.wires))))
    evals_full = np.sort(np.linalg.eigvalsh(h_mat))
    evals_tap = np.sort(np.linalg.eigvalsh(ht_mat))
    for ev in evals_tap:
        assert np.min(np.abs(evals_full - ev)) < 1e-06

def test_qsc_r2_clifford_is_unitary_s4_6():
    """The Clifford operator built from generators and paulixops must be unitary."""
    h, gens, px = _symmetry_setup()
    u = clifford(gens, px)
    u_mat = qp.matrix(u, wire_order=[0, 1])
    np.testing.assert_allclose(u_mat @ u_mat.conj().T, np.eye(4), rtol=1e-07, atol=1e-08)

def test_qsc_r2_kernel_binary_field_s4_7():
    """_kernel returns a basis of the nullspace over Z2."""
    bmat = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    ker = _kernel(bmat)
    for v in ker:
        assert np.all(bmat @ v % 2 == 0)
    assert ker.shape[0] == 2

def test_qsc_r2_split_pauli_sentence_chunks_s4_8():
    """_split_pauli_sentence splits into chunks of at most max_size terms."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({0: 'Y'}): 2.0, PauliWord({0: 'Z'}): 3.0, PauliWord({0: 'I'}): 4.0})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 2
    assert all((len(c) <= 2 for c in chunks))
    total = sum((len(c) for c in chunks))
    assert total == len(ps)

def test_qsc_r2_optimal_sector_validation_s4_9():
    """optimal_sector raises ValueError for invalid electron counts."""
    h, gens, px = _symmetry_setup()
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(h, gens, active_electrons=0)
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(h, gens, active_electrons=5)

def test_qsc_r2_build_callables_validation_s4_10():
    """_build_callables raises ValueError when callable lacks op_wires."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qp.RX, op_wires=None)

def test_qsc_r2_build_generator_invalid_op_gen_s4_11():
    """_build_generator raises ValueError for an invalid user-provided generator."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_qsc_r2_build_generator_wrong_op_gen_s4_12():
    """_build_generator raises ValueError when op_gen does not match the operation."""
    op = qp.RX(0.5, wires=0)
    wrong_gen = qp.PauliZ(0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order=[0], op_gen=wrong_gen)
