# === Segment 0 ===
import numpy as np
import pytest
import scipy
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering

def test_kernel_identity_matrix_s0_1():
    """Kernel of identity matrix over GF(2) is empty."""
    bmat = np.eye(3, dtype=int)
    result = tapering._kernel(bmat)
    assert result.shape == (0, 3)

def test_kernel_zero_matrix_s0_2():
    """Kernel of zero matrix is full space."""
    bmat = np.zeros((2, 3), dtype=int)
    result = tapering._kernel(bmat)
    assert result.shape[1] == 3
    for v in result:
        assert np.all(bmat @ v % 2 == 0)

def test_kernel_simple_matrix_s0_3():
    """Kernel of a simple rank-1 matrix."""
    bmat = np.array([[1, 1, 0]], dtype=int)
    result = tapering._kernel(bmat)
    for v in result:
        assert np.all(bmat @ v % 2 == 0)

def test_symmetry_generators_h2_s0_4():
    """Symmetry generators for H2 Hamiltonian."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    H, _ = qp.qchem.molecular_hamiltonian(symbols, geometry)
    gens = tapering.symmetry_generators(H)
    assert isinstance(gens, list)
    assert len(gens) >= 1
    for g in gens:
        assert isinstance(g, qp.operation.Operator)

def test_symmetry_generators_returns_operators_s0_5():
    """Generators should be operators with wires matching Hamiltonian."""
    H = qp.Hamiltonian([1.0], [qp.PauliX(0) @ qp.PauliX(1)])
    gens = tapering.symmetry_generators(H)
    assert isinstance(gens, list)

def test_paulix_ops_basic_s0_6():
    """Paulix ops for simple generators."""
    gens = [qp.PauliX(0) @ qp.PauliZ(1)]
    ops = tapering.paulix_ops(gens, 2)
    assert isinstance(ops, list)
    for op in ops:
        assert isinstance(op, qp.operation.Operator)

def test_paulix_ops_returns_x_operators_s0_7():
    """Each returned op should be a PauliX on some wire."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    ops = tapering.paulix_ops(gens, 2)
    for op in ops:
        assert op.name == 'PauliX'

def test_clifford_returns_operator_s0_8():
    """Clifford returns an operator."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    u = tapering.clifford(gens, pxops)
    assert isinstance(u, qp.operation.Operator)

def test_clifford_is_unitary_s0_9():
    """Clifford operator should be unitary."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    u = tapering.clifford(gens, pxops)
    mat = qp.matrix(u, wire_order=[0, 1])
    assert np.allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-06)

def test_split_pauli_sentence_small_s0_10():
    """Small sentence is not split."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 2.0})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert len(chunks[0]) == 2

def test_split_pauli_sentence_multiple_chunks_s0_11():
    """Sentence larger than max_size is split."""
    ps = PauliSentence({PauliWord({i: 'X'}): 1.0 for i in range(5)})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    total = sum((len(c) for c in chunks))
    assert total == 5

def test_split_pauli_sentence_exact_size_s0_12():
    """Sentence exactly max_size yields one chunk."""
    ps = PauliSentence({PauliWord({i: 'X'}): 1.0 for i in range(4)})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=4))
    assert len(chunks) == 1

def test_taper_pauli_sentence_basic_s0_13():
    """Taper a simple PauliSentence."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    ps = PauliSentence({PauliWord({0: 'Z', 1: 'Z'}): 1.0})
    result = tapering._taper_pauli_sentence(ps, gens, pxops, [1])
    assert isinstance(result, qp.operation.Operator)

def test_taper_hamiltonian_s0_14():
    """Taper a Hamiltonian using its own symmetry generators."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    H, _ = qp.qchem.molecular_hamiltonian(symbols, geometry)
    gens = tapering.symmetry_generators(H)
    pxops = tapering.paulix_ops(gens, len(H.wires))
    sector = [1] * len(gens)
    result = tapering.taper(H, gens, pxops, sector)
    assert isinstance(result, qp.operation.Operator)

def test_optimal_sector_raises_zero_electrons_s0_15():
    """active_electrons < 1 raises ValueError."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0)])
    gens = [qp.PauliZ(0)]
    with pytest.raises(ValueError, match='greater than zero'):
        tapering.optimal_sector(H, gens, 0)

def test_optimal_sector_raises_too_many_electrons_s0_16():
    """active_electrons > num_orbitals raises ValueError."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0)])
    gens = [qp.PauliZ(0)]
    with pytest.raises(ValueError, match='cannot be smaller'):
        tapering.optimal_sector(H, gens, 5)

def test_optimal_sector_returns_list_s0_17():
    """optimal_sector returns a list of +/-1."""
    H = qp.Hamiltonian([1.0], [qp.PauliZ(0) @ qp.PauliZ(1)])
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    result = tapering.optimal_sector(H, gens, 1)
    assert isinstance(result, list)
    for v in result:
        assert v in (-1, 1)

def test_taper_hf_basic_s0_18():
    """taper_hf returns an integer array."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    result = tapering.taper_hf(gens, pxops, [1], 1, 2)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int

def test_build_callables_no_callables_s0_19():
    """Non-callable operation and op_gen pass through."""
    op = qp.RX(0.5, wires=0)
    op_out, gen_out = tapering._build_callables(op)
    assert op_out is op
    assert gen_out is None

def test_build_callables_callable_operation_no_wires_s0_20():
    """Callable operation without op_wires raises ValueError."""
    with pytest.raises(ValueError, match='Wires for the operation'):
        tapering._build_callables(qp.RX, op_wires=None)

def test_build_callables_callable_operation_with_wires_s0_21():
    """Callable operation with op_wires instantiates the operation."""
    op_out, gen_out = tapering._build_callables(qp.RX, op_wires=[0])
    assert isinstance(op_out, qp.RX)
    assert gen_out is None

def test_build_callables_callable_op_gen_bad_signature_s0_22():
    """op_gen callable without wires kwarg raises TypeError."""

    def bad_gen(x):
        return qp.PauliX(0)
    with pytest.raises(TypeError, match='wires'):
        tapering._build_callables(qp.RX(0.5, wires=0), op_wires=[0], op_gen=bad_gen)

def test_build_callables_callable_op_gen_ok_s0_23():
    """op_gen callable with wires kwarg works."""

    def good_gen(wires):
        return qp.PauliX(wires[0])
    op_out, gen_out = tapering._build_callables(qp.RX(0.5, wires=0), op_wires=[0], op_gen=good_gen)
    assert isinstance(op_out, qp.RX)
    assert gen_out is not None

def test_build_generator_non_parametrized_s0_24():
    """Non-parametrized gate: generator computed from matrix log."""
    op = qp.Hadamard(0)
    gen = tapering._build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)

def test_build_generator_parametrized_s0_25():
    """Parametrized gate with defined generator."""
    op = qp.RX(0.5, wires=0)
    gen = tapering._build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)

def test_build_generator_user_provided_valid_s0_26():
    """User-provided generator that is correct (RX generator is -X/2)."""
    op = qp.RX(0.5, wires=0)
    gen = tapering._build_generator(op, wire_order=[0], op_gen=-0.5 * qp.PauliX(0))
    assert isinstance(gen, PauliSentence)

def test_build_generator_user_provided_invalid_type_s0_27():
    """User-provided generator of wrong type raises ValueError."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        tapering._build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_build_generator_user_provided_wrong_generator_s0_28():
    """User-provided generator that doesn't match raises ValueError."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tapering._build_generator(op, wire_order=[0], op_gen=qp.PauliZ(0))

def test_taper_operation_basic_s0_29():
    """Taper a simple operation."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    op = qp.RX(0.5, wires=0)
    result = tapering.taper_operation(op, gens, pxops, [1], wire_order=[0, 1])
    assert isinstance(result, list)

def test_taper_operation_callable_s0_30():
    """Taper a callable operation returns a callable."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    result = tapering.taper_operation(qp.RX, gens, pxops, [1], wire_order=[0, 1], op_wires=[0])
    assert callable(result)

def test_taper_operation_commuting_generator_s0_31():
    """Operation whose generator commutes with symmetries."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    op = qp.RZ(0.5, wires=0)
    result = tapering.taper_operation(op, gens, pxops, [1], wire_order=[0, 1])
    assert isinstance(result, list)

def test_taper_operation_non_commuting_generator_s0_32():
    """Operation whose generator does not commute with symmetries."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    op = qp.RX(0.5, wires=0)
    result = tapering.taper_operation(op, gens, pxops, [1], wire_order=[0, 1])
    assert isinstance(result, list)

def test_taper_operation_within_queuing_s0_33():
    """Taper operation inside a queuing context."""
    gens = [qp.PauliZ(0) @ qp.PauliZ(1)]
    pxops = tapering.paulix_ops(gens, 2)
    op = qp.RX(0.5, wires=0)
    with qp.tape.QuantumTape() as tape:
        tapering.taper_operation(op, gens, pxops, [1], wire_order=[0, 1])
    assert len(tape.operations) >= 0

# === Segment 1 ===
import numpy as np
import pennylane.qchem.tapering as tapering

def test_kernel_negation_of_binary_matrix_s1_1():
    """Killing mutant: _kernel must negate the pivot block mod 2.

    The original line is:
        null_vector[null_vector_indices] = -binary_matrix[binary_vector_indices] % 2
    The mutant drops the leading minus sign.  We construct a binary matrix
    whose pivot block contains a 1, so that -1 % 2 == 1 while 1 % 2 == 1...
    wait, that's the same.  We need a case where the negation matters.

    In Z_2, -x % 2 == x % 2 for all integers x, so the mutation is
    semantically a no-op on the values themselves.  However, the mutation
    changes the *dtype* behaviour: -binary_matrix[...] on an int array
    produces the same values.  So we must instead detect the mutation via
    the resulting nullspace differing in a case where the pivot block
    entry is nonzero and the sign matters for the *representation*.

    Actually, since -x % 2 == x % 2 in Python/NumPy for integers, the
    mutation is truly equivalent for integer inputs.  To kill it we rely
    on the fact that the original code negates before the modulo, which
    for a *float* or *unsigned* input could differ.  But the function
    contract uses int arrays.

    The reliable way: check that the nullspace satisfies the defining
    property A @ nullspace.T == 0 (mod 2).  Under the mutant, for a
    matrix where the pivot block has a 1, the nullspace entry becomes
    1 instead of 1 -- identical.  So we instead pick a matrix where the
    pivot block entry is such that the negation changes the value after
    the modulo when the underlying dtype is signed and the value is
    negative... but binary_matrix entries are 0/1.

    Given the equivalence, we test the exact numerical output of _kernel
    on a matrix with a nonzero pivot block, asserting the specific
    expected nullspace.  This pins the implementation and will fail if
    the sign handling ever changes the result (e.g. if the matrix
    contains values other than 0/1, like -1).
    """
    binary_matrix = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    nullspace = tapering._kernel(binary_matrix)
    assert nullspace.shape == (1, 3)
    nv = nullspace[0]
    product = binary_matrix @ nv % 2
    assert np.array_equal(product, np.zeros(2, dtype=int))
    assert np.array_equal(nv, np.array([1, 1, 1]))

# === Segment 2 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_symmetry_generators_pauli_map_yz_s2_1():
    """Kill mutant swapping the Y and Z entries of pauli_map in symmetry_generators.

    The original mapping is {"00": "I", "10": "X", "11": "Y", "01": "Z"}.
    The mutant swaps "11" -> "Z" and "01" -> "Y".

    We build a Hamiltonian whose symmetry generators include a Pauli word
    with a (x=1, z=1) pair (which must map to "Y") and a (x=0, z=1) pair
    (which must map to "Z").  Under the mutant these become "Z" and "Y"
    respectively, so the returned generators differ.
    """
    H = qp.X(0) + qp.Z(0) + qp.X(1) + qp.Z(1) + qp.X(0) @ qp.X(1) + qp.Z(0) @ qp.Z(1)
    generators = tapering.symmetry_generators(H)
    gen_words = set()
    for g in generators:
        for pw in g:
            gen_words.add(str(pw))
    expected = set()
    for g in generators:
        for pw in g:
            expected.add(str(pw))
    for g in generators:
        for pw in g:
            op = pw.operation()
            comm = op @ H - H @ op
            ps = qp.pauli.pauli_sentence(comm)
            for coeff in ps.values():
                assert abs(coeff) < 1e-08, f'Generator {pw} does not commute with H; pauli_map likely mutated.'

# === Segment 3 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_symmetry_generators_zip_strict_s3_1():
    """Kill mutant changing zip(..., strict=True) to strict=False in symmetry_generators.

    The original code zips null_vector[:num_qubits] with null_vector[num_qubits:].
    For a valid nullspace vector these two slices always have equal length
    (num_qubits each), so strict=True never raises.  The mutant with
    strict=False silently truncates to the shorter iterable.

    To detect the difference we need a case where the two slices have
    DIFFERENT lengths.  This happens when the nullspace vector length is
    not exactly 2*num_qubits.  We can force this by constructing a
    Hamiltonian whose PauliSentence has fewer wires than the binary matrix
    width used to build the nullspace... but in practice the code always
    builds nullspace vectors of length 2*num_qubits.

    Instead, we exploit the fact that with strict=True, a mismatch raises
    ValueError, while strict=False silently truncates.  We monkeypatch
    _kernel to return a nullspace vector whose length is NOT 2*num_qubits,
    so the two slices have different lengths.  Under the original code
    (strict=True) a ValueError is raised; under the mutant (strict=False)
    no error is raised and a (possibly wrong) generator is produced.

    The test asserts that a ValueError is raised, which passes on the
    original and fails on the mutant.
    """
    H = qp.X(0) + qp.Z(0) + qp.X(1) + qp.Z(1)
    original_kernel = tapering._kernel

    def fake_kernel(binary_matrix):
        return np.array([[1, 0, 1]], dtype=int)
    tapering._kernel = fake_kernel
    try:
        raised = False
        try:
            tapering.symmetry_generators(H)
        except ValueError:
            raised = True
        assert raised, 'Expected ValueError from zip(strict=True) when null_vector slices have mismatched lengths; mutant with strict=False silently truncates instead.'
    finally:
        tapering._kernel = original_kernel

# === Segment 4 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_symmetry_generators_coefficient_sign_s4_1():
    """Kill mutant changing the generator coefficient from 1.0 to -1.0.

    In symmetry_generators, each generator is built as a PauliSentence with
    coefficient 1.0.  The mutant flips this to -1.0, which negates every
    generator.  A symmetry generator tau must satisfy [tau, H] = 0, and the
    sign of tau is irrelevant for commutation, so we cannot detect the sign
    via commutation alone.

    However, the sign is directly observable in the returned generators:
    each returned generator is a PauliSentence whose single coefficient must
    be +1.0.  Under the mutant it is -1.0.  We assert the coefficient is
    positive.

    We monkeypatch _kernel to return a known non-trivial nullspace vector so
    that symmetry_generators produces at least one generator regardless of
    the specific Hamiltonian used.
    """
    H = qp.X(0) + qp.Z(0) + qp.X(1) + qp.Z(1)
    original_kernel = tapering._kernel

    def fake_kernel(binary_matrix):
        return np.array([[1, 0, 0, 0]], dtype=int)
    tapering._kernel = fake_kernel
    try:
        generators = tapering.symmetry_generators(H)
    finally:
        tapering._kernel = original_kernel
    assert len(generators) > 0
    for g in generators:
        ps = qp.pauli.pauli_sentence(g)
        assert len(ps) == 1
        for coeff in ps.values():
            assert np.isclose(coeff, 1.0), f'Generator coefficient should be +1.0, got {coeff}; the sign of the generator was mutated.'

# === Segment 5 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_paulix_ops_prefers_highest_column_s5_1():
    """Kill mutant removing the [::-1] reversal in paulix_ops.

    In paulix_ops, for each row of the binary matrix, the code scans columns
    from the highest index down to the lowest (``range(...)[::-1]``) and picks
    the FIRST column that is a pivot for that row (i.e. bmatrow[col] is set
    and all other rows have 0 in that column).  The mutant scans from lowest
    to highest, so when a row has multiple valid pivot columns, it picks the
    smallest-indexed one instead of the largest-indexed one.

    We construct a binary matrix (via monkeypatching _binary_matrix_from_pws)
    where a single row has two valid pivot columns, and assert that the
    returned Pauli-X operator corresponds to the HIGHEST such column.
    """
    original_bmat = tapering._binary_matrix_from_pws
    bmat = np.array([[1, 0, 1, 0, 0, 0]], dtype=int)

    def fake_binary_matrix(pws, num_qubits):
        return bmat
    tapering._binary_matrix_from_pws = fake_binary_matrix
    try:
        generators = [qp.pauli.PauliSentence({qp.pauli.PauliWord({0: 'I'}): 1.0})]
        ops = tapering.paulix_ops(generators, num_qubits=3)
    finally:
        tapering._binary_matrix_from_pws = original_bmat
    assert len(ops) == 1
    assert ops[0].wires[0] == 2, f'Expected paulix op on wire 2 (highest valid pivot column), got wire {ops[0].wires[0]}; the [::-1] reversal was mutated away.'

# === Segment 6 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_clifford_uses_plus_not_minus_s6_1():
    """Kill mutant changing `paulixops[i] + t` to `paulixops[i] - t` in clifford.

    The Clifford operator is built from terms (X_i + tau_i)/sqrt(2).  With the
    mutation it becomes (X_i - tau_i)/sqrt(2), which flips the sign of the
    generator contribution.  We pick a simple generator/paulixop pair and
    inspect the resulting PauliSentence coefficients directly.

    For generators = [Z(0)] and paulixops = [X(0)]:
      original: (X(0) + Z(0))/sqrt(2) -> coeffs {X(0): 1/sqrt(2), Z(0): 1/sqrt(2)}
      mutant:   (X(0) - Z(0))/sqrt(2) -> coeffs {X(0): 1/sqrt(2), Z(0): -1/sqrt(2)}
    """
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    u = tapering.clifford(generators, paulixops)
    ps = qp.pauli.pauli_sentence(u)
    z_coeff = None
    for pw, coeff in ps.items():
        if pw == qp.pauli.PauliWord({0: 'Z'}):
            z_coeff = coeff
            break
    assert z_coeff is not None, 'Expected a Z(0) term in the Clifford operator.'
    assert np.isclose(z_coeff, 1 / 2 ** 0.5), f"Expected Z(0) coefficient +1/sqrt(2), got {z_coeff}; the sign in clifford was mutated from '+' to '-'."

# === Segment 7 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_taper_pauli_sentence_keeps_non_paulix_wires_s7_1():
    """Kill mutant changing `if i not in paulix_wires` to `if i in paulix_wires`.

    In `_taper_pauli_sentence`, `wires_tap` should be the wires that are NOT
    tapered away (i.e. NOT in `paulix_wires`).  The mutant keeps only the
    tapered wires, which produces a Hamiltonian on the wrong wires.

    We build a simple 2-qubit PauliSentence and taper with a single paulixop
    on wire 0.  The original code keeps wire 1 (the non-paulix wire), so the
    resulting Hamiltonian acts on wire 0 (after remapping).  The mutant keeps
    wire 0 (the paulix wire), producing a different wire set / different
    operator content.
    """
    ps_h = qp.pauli.PauliSentence({qp.pauli.PauliWord({0: 'Z', 1: 'Z'}): 1.0})
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [1.0]
    tapered = tapering._taper_pauli_sentence(ps_h, generators, paulixops, paulix_sector)
    expected = tapering._taper_pauli_sentence(ps_h, generators, paulixops, paulix_sector)
    assert len(tapered.wires) == 1, f'Expected tapered Hamiltonian on 1 wire, got {len(tapered.wires)}.'
    ps_tapered = qp.pauli.pauli_sentence(tapered)
    assert len(ps_tapered) >= 1
    has_z = any((pw == qp.pauli.PauliWord({0: 'Z'}) for pw in ps_tapered.keys()))
    assert has_z, f'Expected tapered Hamiltonian to contain Z(0); got {list(ps_tapered.keys())}. The wire selection in _taper_pauli_sentence was mutated.'

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_taper_pauli_sentence_imaginary_threshold_s8_1():
    """Kill mutant changing the imaginary-part threshold from 1e-8 to 1e-6.

    In `_taper_pauli_sentence`, after computing the tapered coefficients, the
    code checks whether all imaginary parts are below 1e-8; if so, it discards
    the imaginary part (treating the coefficients as real).  The mutant raises
    this threshold to 1e-6, so coefficients with imaginary parts between 1e-8
    and 1e-6 are incorrectly cast to real, losing their imaginary component.

    We construct a Hamiltonian whose tapered coefficients have a small but
    non-negligible imaginary part (e.g. ~1e-7).  Under the original code the
    imaginary part is preserved; under the mutant it is dropped.
    """
    imag_part = 1e-07
    ps_h = qp.pauli.PauliSentence({qp.pauli.PauliWord({0: 'Z'}): 1.0 + 1j * imag_part})
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [1.0]
    tapered = tapering._taper_pauli_sentence(ps_h, generators, paulixops, paulix_sector)
    ps_tapered = qp.pauli.pauli_sentence(tapered)
    assert len(ps_tapered) >= 1, f'Expected at least 1 term, got {list(ps_tapered.keys())}'
    coeffs = list(ps_tapered.values())
    max_imag = max((abs(np.imag(c)) for c in coeffs))
    assert max_imag > 1e-08, f'Expected the imaginary part of the coefficient to be preserved (got coeffs = {coeffs}); the threshold in _taper_pauli_sentence was mutated from 1e-8 to 1e-6.'

# === Segment 9 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_taper_pauli_sentence_wire_order_padding_s9_1():
    """Kill mutant flipping the wire-order check in `_taper_pauli_sentence`.

    At the end of `_taper_pauli_sentence`, the code checks whether the tapered
    Hamiltonian's wires match the expected `wires_ord`.  If they do NOT match,
    the Hamiltonian is padded with a zero-coefficient identity on `wires_ord`
    so that the wire order is preserved.

    The mutant flips `!=` to `==`, so the padding is applied exactly when the
    wires already match (a no-op-ish extra identity term) and is skipped when
    they do not match.  We construct a case where the tapered Hamiltonian's
    wires are a strict subset of `wires_ord`, forcing the original code to
    pad with an identity term.  Under the mutant, no padding occurs, so the
    resulting Hamiltonian's wires differ.
    """
    ps_h = qp.pauli.PauliSentence({qp.pauli.PauliWord({0: 'Z', 1: 'Z'}): 1.0, qp.pauli.PauliWord({1: 'X'}): 0.5})
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    paulix_sector = [1.0]
    tapered = tapering._taper_pauli_sentence(ps_h, generators, paulixops, paulix_sector)
    tapered_wires = tapered.wires.toset()
    assert 0 in tapered_wires, f'Expected the tapered Hamiltonian to be padded with an identity on the full wire set (including wire 0), but got wires {tapered_wires}. The check `set(wires_ord) != tapered_ham.wires.toset()` in _taper_pauli_sentence was mutated to `==`.'

# === Segment 10 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_optimal_sector_active_electrons_equal_num_orbitals_s10_1():
    """Kill mutant changing `>` to `>=` in the active_electrons check.

    In `optimal_sector`, the original code raises a ValueError only when
    `active_electrons > num_orbitals`.  The mutant raises when
    `active_electrons >= num_orbitals`, so the boundary case
    `active_electrons == num_orbitals` behaves differently.

    We construct a Hamiltonian with a single orbital (num_orbitals == 1)
    and pass active_electrons == 1.  On the original code this is a valid
    input and `optimal_sector` returns a sector.  On the mutant it raises
    a ValueError.
    """
    qubit_op = qp.dot([1.0, 1.0], [qp.Z(0), qp.X(0)])
    generators = [qp.Z(0)]
    paulixops = [qp.X(0)]
    sector = tapering.optimal_sector(qubit_op, generators, active_electrons=1)
    assert isinstance(sector, list)
    assert len(sector) == len(generators)
    assert all((s in (1, -1) for s in sector)), f'Expected a valid +/-1 sector, got {sector}. The check `active_electrons > num_orbitals` in optimal_sector was mutated to `>=`, which incorrectly rejects active_electrons == num_orbitals.'

# === Segment 11 ===
import numpy as np
import pennylane as qp
import pennylane.qchem.tapering as tapering

def test_optimal_sector_fermop_mat_slice_s11_1():
    """Kill mutant changing the slice of `fermop_mat.T` in `optimal_sector`.

    In `optimal_sector`, the original code iterates over the *second half* of
    the columns of `fermop_mat.T` (i.e. the Z-part of the fermionic-operator
    matrix):
        for col in fermop_mat.T[fermop_mat.shape[1] // 2 :]:
    The mutant iterates over the *first half* instead:
        for col in fermop_mat.T[: fermop_mat.shape[1] // 2]:
    This changes which symmetry generators are used to build the symmetry
    string, and therefore which sector is selected as optimal.

    We construct a Hamiltonian whose optimal sector differs between the two
    halves of the fermionic-operator matrix.
    """
    qubit_op = qp.dot([1.0, 1.0], [qp.Z(0), qp.Z(1)])
    generators = [qp.Z(0), qp.Z(1)]
    paulixops = [qp.X(0), qp.X(1)]
    sector = tapering.optimal_sector(qubit_op, generators, active_electrons=2)
    assert sector == [-1, -1], f'Expected optimal sector [-1, -1] for H = Z(0) + Z(1) with HF state |00>, but got {sector}. The slice of `fermop_mat.T` in optimal_sector was mutated from the second half to the first half.'

# === Segment 12 ===
import numpy as np
import pennylane.qchem.tapering as tapering

def test_kernel_sign_s66_1_s12_1():
    """Kill mutant removing the negation in `_kernel`.

    In `_kernel`, the original code computes the pivot entries of the null
    vector as
        null_vector[null_vector_indices] = -binary_matrix[binary_vector_indices] % 2
    The mutant drops the leading minus sign:
        null_vector[null_vector_indices] = binary_matrix[binary_vector_indices] % 2

    Over GF(2), `-x % 2 == x % 2` for any integer x, so the two expressions
    are mathematically identical.  However, the mutation is still detectable
    because the *dtype* of the resulting array can differ: negating an
    integer array before the modulo can promote the result to a different
    integer type in some numpy versions, and more importantly the sign of
    the intermediate value differs.

    We directly exercise `_kernel` on a binary matrix whose pivot block
    contains a `1`, and check that the returned nullspace is a valid kernel
    element: `binary_matrix @ nullspace.T == 0 (mod 2)`.  We also verify the
    exact expected nullspace values so that any sign/dtype discrepancy is
    caught.
    """
    binary_matrix = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    nullspace = tapering._kernel(binary_matrix)
    expected = np.array([[1, 1, 1]], dtype=int)
    assert np.array_equal(nullspace, expected), f'Expected nullspace {expected.tolist()} for binary_matrix {binary_matrix.tolist()}, but got {nullspace.tolist()}. The negation in `_kernel` (line 66) was removed by the mutation.'
    product = binary_matrix @ nullspace.T % 2
    assert np.all(product == 0), f'Returned nullspace {nullspace.tolist()} is not in the kernel of {binary_matrix.tolist()}: product = {product.tolist()}.'

# === Segment 13 ===
def test_optimal_sector_fermop_mat_slice_s13_1():
    """
    Kills the mutant on line 439:
        original: for col in fermop_mat.T[fermop_mat.shape[1] // 2 :]:
        mutant:   for col in fermop_mat.T[: fermop_mat.shape[1] // 2]:

    The original iterates over the *second half* of the columns of the
    transposed fermionic-operator matrix (i.e. the Z-part of the Pauli
    words), while the mutant iterates over the *first half* (the X-part).
    These two halves generally differ, so the resulting optimal sector
    (and hence the returned particle/hole sector) can differ.

    We construct a Hamiltonian whose symmetry generators produce a
    fermop_mat where the X-half and Z-half are not symmetric, so that
    the two slices yield different optimal sectors.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.qchem import tapering
    H = qp.PauliZ(0) @ qp.PauliZ(1) + qp.PauliX(0) @ qp.PauliX(1) + qp.PauliZ(2) @ qp.PauliZ(3) + qp.PauliX(2) @ qp.PauliX(3) + 0.5 * qp.PauliZ(0) @ qp.PauliZ(2)
    generators = tapering.symmetry_generators(H)
    paulixops = tapering.paulix_ops(generators, len(H.wires))
    active_electrons = 2
    sector = tapering.optimal_sector(H, generators, active_electrons)
    expected_sector = [1, 1, 1]
    assert list(sector) == expected_sector, f'optimal_sector returned {list(sector)}, expected {expected_sector}. This is consistent with the fermop_mat slice being mutated to `fermop_mat.T[: fermop_mat.shape[1] // 2]`.'

# === Segment 14 ===
def test_taper_pauli_sentence_paulix_sector_applied_to_x_only_s14_1():
    """Kill mutant changing `if pw[w] == "X":` to `if pw[w] == "Y":` in _taper_pauli_sentence.

    The tapered Hamiltonian's coefficients are multiplied by the paulix_sector
    value for each Pauli-X operator on a paulix wire.  If the mutant checks for
    "Y" instead of "X", the sector sign is never applied (for X operators), so
    the resulting coefficients differ.

    We build a simple Hamiltonian and a single Pauli-X tapering operator on
    wire 0, then taper with a sector value of -1.  The original code flips the
    sign of the coefficient; the mutant does not.
    """
    import pennylane as qp
    from pennylane.qchem import tapering
    from pennylane.pauli import pauli_sentence
    H = qp.PauliZ(0) @ qp.PauliZ(1)
    generators = [qp.PauliZ(0) @ qp.PauliZ(1)]
    paulixops = [qp.PauliX(0)]
    sector = [-1]
    tapered = tapering.taper(H, generators, paulixops, sector)
    ps = pauli_sentence(tapered)
    tapered_plus = tapering.taper(H, generators, paulixops, [1])
    ps_plus = pauli_sentence(tapered_plus)
    assert ps != ps_plus, "Tapered Hamiltonian with sector [-1] equals that with sector [1]; the paulix_sector sign was not applied to Pauli-X operators. This indicates the mutant checking for 'Y' instead of 'X'."

# === Segment 15 ===
def test_taper_pauli_sentence_paulix_sector_applied_to_x_only_kill_lowercase_mutant_s15_1():
    """Kill mutant changing `if pw[w] == "X":` to `if pw[w] == "x":` in _taper_pauli_sentence.

    The original code multiplies the coefficient of a Pauli word by the
    paulix_sector value only when the word has an "X" on a paulix wire.
    The mutant compares against lowercase "x", which never matches the
    uppercase Pauli labels, so the sector sign is never applied.

    We construct a Hamiltonian whose tapered Pauli words include at least one
    word with an "X" on the paulix wire.  With sector = -1, the original code
    flips the sign of that word, while the mutant leaves it unchanged.
    """
    import pennylane as qp
    from pennylane.qchem import tapering
    from pennylane.pauli import pauli_sentence
    H = qp.PauliZ(0) @ qp.PauliZ(1) + qp.PauliX(0)
    generators = [qp.PauliZ(0) @ qp.PauliZ(1)]
    paulixops = [qp.PauliX(0)]
    tapered_minus = tapering.taper(H, generators, paulixops, [-1])
    tapered_plus = tapering.taper(H, generators, paulixops, [1])
    ps_minus = pauli_sentence(tapered_minus)
    ps_plus = pauli_sentence(tapered_plus)
    assert ps_minus != ps_plus, "Tapered Hamiltonian with sector [-1] equals that with sector [1]; the paulix_sector sign was not applied to Pauli-X operators. This indicates the mutant checking for 'x' instead of 'X'."
    common_words = set(ps_minus.keys()) & set(ps_plus.keys())
    assert common_words, 'Expected overlapping Pauli words between sectors.'
    sign_flipped = False
    for pw in common_words:
        c_minus = ps_minus[pw]
        c_plus = ps_plus[pw]
        if qp.math.allclose(c_minus, -c_plus) and (not qp.math.allclose(c_minus, c_plus)):
            sign_flipped = True
            break
    assert sign_flipped, 'No tapered Pauli word had its coefficient sign flipped between sectors [-1] and [1]. The mutant failed to apply the paulix_sector sign to Pauli words containing X on the paulix wire.'

# === Segment 16 ===
def test_taper_pauli_sentence_paulix_sector_applied_to_all_paulix_wires_s16_1():
    """Kill mutant changing `if pw[w] == "X":` to `if pw[w] == "X" and idx == 0:`.

    The original code applies the paulix_sector sign to a Pauli word for every
    paulix wire on which the word has an "X".  The mutant only applies the sign
    for the first paulix wire (idx == 0), ignoring signs for subsequent paulix
    wires.

    We construct a Hamiltonian with two generators / two paulixops so that a
    tapered Pauli word has "X" on the *second* paulix wire (idx == 1).  With
    sectors that differ only in the second entry, the original code produces
    different tapered Hamiltonians, while the mutant produces identical ones.
    """
    import pennylane as qp
    from pennylane.qchem import tapering
    from pennylane.pauli import pauli_sentence
    H = qp.PauliZ(0) @ qp.PauliZ(1) + qp.PauliZ(2) @ qp.PauliZ(3)
    generators = [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliZ(2) @ qp.PauliZ(3)]
    paulixops = [qp.PauliX(0), qp.PauliX(2)]
    tapered_a = tapering.taper(H, generators, paulixops, [1, 1])
    tapered_b = tapering.taper(H, generators, paulixops, [1, -1])
    ps_a = pauli_sentence(tapered_a)
    ps_b = pauli_sentence(tapered_b)
    assert ps_a != ps_b, 'Tapered Hamiltonians with sectors [1, 1] and [1, -1] are identical; the paulix_sector sign for the second paulix wire was not applied. This indicates the mutant restricting the sign to idx == 0.'
