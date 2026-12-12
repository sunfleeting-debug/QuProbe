# === Segment 0 ===
import numpy as np
import pytest
import scipy
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering

class TestKernel:
    """Tests for the _kernel helper."""

    def test_kernel_identity(self):
        """Kernel of identity matrix is empty."""
        mat = np.eye(3, dtype=int)
        ker = tapering._kernel(mat)
        assert ker.shape[0] == 0

class TestSymmetryGenerators:
    """Tests for symmetry_generators."""

    def test_generators_are_pauli_words(self):
        """Generators should be single Pauli words."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        for g in gens:
            ps = pauli_sentence(g)
            assert len(ps) == 1

class TestPaulixOps:
    """Tests for paulix_ops."""

    def test_paulix_ops_h2(self):
        """Paulix ops for H2."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        assert len(paulixops) == len(gens)
        for op in paulixops:
            assert op.name == 'PauliX'
    'Tests for paulix_ops.'

    def test_paulix_ops_returns_ops(self):
        """Returned objects are operators."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        for op in paulixops:
            assert isinstance(op, qp.operation.Operator)

class TestClifford:
    """Tests for clifford."""

    def test_clifford_is_unitary(self):
        """Clifford operator should be unitary."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        u = tapering.clifford(gens, paulixops)
        mat = qp.matrix(u)
        assert np.allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-06)

class TestOptimalSector:
    """Tests for optimal_sector."""

    def test_optimal_sector_h2(self):
        """Optimal sector for H2 with 2 electrons."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        sector = tapering.optimal_sector(H, gens, 2)
        assert len(sector) == len(gens)
        for s in sector:
            assert s in (-1, 1)
    'Tests for optimal_sector.'

    def test_optimal_sector_invalid_electrons(self):
        """Raises for zero electrons."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        with pytest.raises(ValueError, match='greater than zero'):
            tapering.optimal_sector(H, gens, 0)
    'Tests for optimal_sector.'

    def test_optimal_sector_too_many_electrons(self):
        """Raises when electrons exceed orbitals."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        with pytest.raises(ValueError, match='cannot be smaller'):
            tapering.optimal_sector(H, gens, qubits + 1)

class TestTaperHF:
    """Tests for taper_hf."""

    def test_taper_hf_h2(self):
        """Tapered HF state has correct length."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        sector = tapering.optimal_sector(H, gens, 2)
        hf = tapering.taper_hf(gens, paulixops, sector, 2, qubits)
        assert len(hf) == qubits - len(gens)
        assert all((b in (0, 1) for b in hf))

class TestSplitPauliSentence:
    """Tests for _split_pauli_sentence."""

    def test_split_small(self):
        """Small sentence is not split."""
        ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 2.0})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=10))
        assert len(chunks) == 1
        assert chunks[0] == ps
    'Tests for _split_pauli_sentence.'

    def test_split_large(self):
        """Large sentence is split into chunks."""
        ps = PauliSentence({PauliWord({i: 'X'}): 1.0 for i in range(10)})
        chunks = list(tapering._split_pauli_sentence(ps, max_size=3))
        assert len(chunks) == 4
        total = sum((len(c) for c in chunks))
        assert total == 10

class TestTaperOperation:
    """Tests for taper_operation."""

    def test_taper_operation_identity(self):
        """Tapering an identity-like op returns something."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        sector = [1]
        op = qp.RX(0.5, wires=0)
        result = tapering.taper_operation(op, gens, paulixops, sector, wire_order=range(qubits))
        assert isinstance(result, list)
    'Tests for taper_operation.'

    def test_taper_operation_callable(self):
        """Callable operation returns a callable."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        sector = [1]
        result = tapering.taper_operation(qp.RX, gens, paulixops, sector, wire_order=range(qubits), op_wires=[0])
        assert callable(result)
    'Tests for taper_operation.'

    def test_taper_operation_missing_wires(self):
        """Raises when callable op given without op_wires."""
        symbols = ['H', 'H']
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
        gens = tapering.symmetry_generators(H)
        paulixops = tapering.paulix_ops(gens, qubits)
        sector = [1]
        with pytest.raises(ValueError, match='Wires for the operation'):
            tapering.taper_operation(qp.RX, gens, paulixops, sector, wire_order=range(qubits))

class TestBuildGenerator:
    """Tests for _build_generator."""

    def test_build_generator_rx(self):
        """Generator for RX is X/2."""
        op = qp.RX(0.5, wires=0)
        gen = tapering._build_generator(op, wire_order=[0])
        assert isinstance(gen, PauliSentence)
        assert PauliWord({0: 'X'}) in gen
    'Tests for _build_generator.'

    def test_build_generator_invalid(self):
        """Raises for invalid op_gen."""
        op = qp.RX(0.5, wires=0)
        with pytest.raises(ValueError, match='valid operator'):
            tapering._build_generator(op, wire_order=[0], op_gen='not_an_op')

class TestBuildCallables:
    """Tests for _build_callables."""

    def test_build_callables_no_callable(self):
        """Non-callable operation is returned as-is."""
        op = qp.RX(0.5, wires=0)
        result_op, result_gen = tapering._build_callables(op)
        assert result_op is op
        assert result_gen is None
    'Tests for _build_callables.'

    def test_build_callables_callable(self):
        """Callable operation is instantiated."""
        result_op, result_gen = tapering._build_callables(qp.RX, op_wires=[0])
        assert isinstance(result_op, qp.RX)
    'Tests for _build_callables.'

    def test_build_callables_missing_wires(self):
        """Raises when callable without op_wires."""
        with pytest.raises(ValueError, match='Wires for the operation'):
            tapering._build_callables(qp.RX)
import numpy as np
import pytest
import scipy
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem import tapering

def _h2_hamiltonian():
    """Build a small H2-like Hamiltonian without requiring pyscf."""
    H = qp.Hamiltonian([0.5, -0.3, 0.2, 0.1], [qp.Identity(0) @ qp.Identity(1), qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1), qp.PauliY(0) @ qp.PauliY(1)])
    return H

def test_kernel_returns_expected_nullspace_s1_1_s0_1_s0_1_s0_1_s0_1():
    """_kernel should return a basis of the nullspace over Z2."""
    bmat = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=int)
    null = tapering._kernel(bmat)
    for row in null:
        assert np.all(bmat @ row % 2 == 0)

def test_kernel_identity_matrix_s1_2_s0_2_s0_2_s0_2_s0_2():
    """Kernel of identity is trivial (empty)."""
    bmat = np.eye(3, dtype=int)
    null = tapering._kernel(bmat)
    assert null.shape[0] == 0

def test_symmetry_generators_returns_operators_s1_3_s0_3_s0_3_s0_3_s0_3():
    """symmetry_generators should return operator objects."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    assert isinstance(gens, list)
    for g in gens:
        assert isinstance(g, (qp.operation.Operator, PauliSentence))

def test_symmetry_generators_commute_with_hamiltonian_s1_4_s0_4_s0_4_s0_4_s0_4():
    """Each generator should commute with the Hamiltonian."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    ps_h = pauli_sentence(H)
    for g in gens:
        ps_g = pauli_sentence(g) if not isinstance(g, PauliSentence) else g
        comm = ps_h.commutator(ps_g)
        comm.simplify()
        assert comm == PauliSentence({})

def test_paulix_ops_returns_x_operators_s1_5_s0_5_s0_5_s0_5_s0_5():
    """paulix_ops should return a list of PauliX operators."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    ops = tapering.paulix_ops(gens, n)
    assert isinstance(ops, list)
    for op in ops:
        assert op.name == 'PauliX'

def test_clifford_returns_operation_s1_6_s0_6_s0_6_s0_6_s0_6():
    """clifford should return a valid operation."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    u = tapering.clifford(gens, pxops)
    assert u is not None

def test_split_pauli_sentence_small_s1_7_s0_7_s0_7_s0_7_s0_7():
    """_split_pauli_sentence should yield a single chunk when small."""
    ps = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=10))
    assert len(chunks) == 1
    assert chunks[0] == ps

def test_split_pauli_sentence_multiple_chunks_s1_8_s0_8_s0_8_s0_8_s0_8():
    """_split_pauli_sentence should split into multiple chunks."""
    ps = PauliSentence({PauliWord({i: 'X'}): 1.0 for i in range(5)})
    chunks = list(tapering._split_pauli_sentence(ps, max_size=2))
    assert len(chunks) == 3
    total = sum((len(c) for c in chunks))
    assert total == 5

def test_taper_pauli_sentence_returns_hamiltonian_s1_9_s0_9_s0_9_s0_9_s0_9():
    """_taper_pauli_sentence should return a Hamiltonian-like object."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    sector = [1] * len(gens)
    ps_h = pauli_sentence(H)
    tapered = tapering._taper_pauli_sentence(ps_h, gens, pxops, sector)
    assert tapered is not None

def test_taper_returns_hamiltonian_s1_10_s0_10_s0_10_s0_10_s0_10():
    """taper should return a Hamiltonian with fewer wires."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    sector = [1] * len(gens)
    tapered = tapering.taper(H, gens, pxops, sector)
    assert len(tapered.wires) < n

def test_optimal_sector_raises_for_zero_electrons_s1_11_s0_11_s0_11_s0_11_s0_11():
    """optimal_sector should raise ValueError for active_electrons < 1."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    with pytest.raises(ValueError, match='greater than zero'):
        tapering.optimal_sector(H, gens, 0)

def test_optimal_sector_raises_for_too_many_electrons_s1_12_s0_12_s0_12_s0_12_s0_12():
    """optimal_sector should raise ValueError when electrons > orbitals."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    with pytest.raises(ValueError, match='cannot be smaller'):
        tapering.optimal_sector(H, gens, n + 1)

def test_optimal_sector_returns_list_s1_13_s0_13_s0_13_s0_13_s0_13():
    """optimal_sector should return a list of +/-1 values."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    sector = tapering.optimal_sector(H, gens, 1)
    assert isinstance(sector, list)
    for s in sector:
        assert s in (-1, 1)

def test_taper_hf_returns_array_s1_14_s0_14_s0_14_s0_14_s0_14():
    """taper_hf should return an integer array."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    sector = [1] * len(gens)
    hf = tapering.taper_hf(gens, pxops, sector, 1, n)
    assert isinstance(hf, np.ndarray)
    assert hf.dtype == int

def test_build_callables_raises_without_wires_s1_15_s0_15_s0_15_s0_15_s0_15():
    """_build_callables should raise if callable and op_wires is None."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        tapering._build_callables(qp.RX, op_wires=None)

def test_build_callables_with_callable_operation_s1_16_s0_16_s0_16_s0_16_s0_16():
    """_build_callables should instantiate a callable operation."""
    op, gen = tapering._build_callables(qp.RX, op_wires=[0])
    assert op.name == 'RX'

def test_build_callables_op_gen_type_error_s1_17_s0_17_s0_17_s0_17_s0_17():
    """_build_callables should raise TypeError if op_gen doesn't accept wires kwarg."""

    def bad_gen():
        return None
    with pytest.raises(TypeError, match='wires'):
        tapering._build_callables(qp.RX, op_wires=[0], op_gen=bad_gen)

def test_build_generator_non_parametrized_gate_s1_18_s0_18_s0_18_s0_18_s0_18():
    """_build_generator should compute generator for non-parametrized gate."""
    op = qp.Hadamard(0)
    gen = tapering._build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)

def test_build_generator_parametrized_gate_s1_19_s0_19_s0_19_s0_19_s0_19():
    """_build_generator should compute generator for parametrized gate."""
    op = qp.RX(0.5, wires=0)
    gen = tapering._build_generator(op, wire_order=[0])
    assert isinstance(gen, PauliSentence)

def test_build_generator_invalid_op_gen_type_s1_20_s0_20_s0_20_s0_20_s0_20():
    """_build_generator should raise ValueError for invalid op_gen type."""
    op = qp.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        tapering._build_generator(op, wire_order=[0], op_gen='not_an_operator')

def test_build_generator_incorrect_op_gen_s1_21_s0_21_s0_21_s0_21_s0_21():
    """_build_generator should raise ValueError for incorrect op_gen."""
    op = qp.RX(0.5, wires=0)
    wrong_gen = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tapering._build_generator(op, wire_order=[0], op_gen=wrong_gen)

def test_taper_operation_returns_ops_s1_22_s0_22_s0_22_s0_22_s0_22():
    """taper_operation should return a list of operations when not recording."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    sector = [1] * len(gens)
    op = qp.RX(0.5, wires=0)
    result = tapering.taper_operation(op, gens, pxops, sector, wire_order=H.wires)
    assert isinstance(result, list)

def test_taper_operation_callable_returns_function_s1_23_s0_23_s0_23_s0_23_s0_23():
    """taper_operation should return a callable when operation is callable."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    sector = [1] * len(gens)
    result = tapering.taper_operation(qp.RX, gens, pxops, sector, wire_order=H.wires, op_wires=[0])
    assert callable(result)

def test_taper_operation_with_op_gen_s1_24_s0_24_s0_24_s0_24_s0_24():
    """taper_operation should accept a user-provided generator."""
    H = _h2_hamiltonian()
    gens = tapering.symmetry_generators(H)
    n = len(H.wires)
    pxops = tapering.paulix_ops(gens, n)
    if len(pxops) == 0 or len(pxops) != len(gens):
        pytest.skip('Insufficient PauliX operators for this Hamiltonian.')
    sector = [1] * len(gens)
    op = qp.RX(0.5, wires=0)
    op_gen = PauliSentence({PauliWord({0: 'X'}): 1.0})
    result = tapering.taper_operation(op, gens, pxops, sector, wire_order=H.wires, op_gen=op_gen)
    assert isinstance(result, list)
import numpy as np
import pennylane as qp
from pennylane.qchem import tapering

def test_optimal_sector_logical_and_vs_or_s1_1_s0_25_s0_25_s0_25():
    """optimal_sector must use logical_and (not logical_or) when combining
    the generator support with the HF occupation string.

    We construct a Hamiltonian and a generator whose support overlaps the
    HF-occupied wires in a way that logical_and and logical_or give
    different eigenvalues, so the mutated version fails.
    """
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qp.qchem.symmetry_generators(H)
    active_electrons = 2
    result = tapering.optimal_sector(H, generators, active_electrons)
    num_orbitals = len(H.wires)
    hf_str = np.where(np.arange(num_orbitals) < active_electrons, 1, 0)
    expected = []
    for tau in generators:
        symmstr = np.array([1 if wire in tau.wires else 0 for wire in H.wires.toset()])
        coeff = -1 if np.logical_xor.reduce(np.logical_and(symmstr, hf_str)) else 1
        expected.append(coeff)
    assert result == expected
    from pennylane.operation import Operator
    from pennylane.wires import Wires

    class _FakeGen(Operator):
        num_wires = 1

        def __init__(self, wire):
            super().__init__(wire)
    fake_gen = _FakeGen(0)
    result_fake = tapering.optimal_sector(H, [fake_gen], active_electrons)
    assert result_fake == [-1], f'optimal_sector should use logical_and; got {result_fake} (mutant using logical_or would return [1]).'
import numpy as np
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.pauli import pauli_sentence

def test_clifford_operand_order_matters_s1_1_s0_26_s0_26():
    """clifford must build each factor as (paulixops[i] + t), not (t + paulixops[i]).

    The two orderings produce PauliSentence objects whose internal ordering of
    terms differs, which propagates through the product and changes the
    resulting operator's representation. We compare against the exact expected
    operator built with the correct ordering.
    """
    t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZZII')])
    t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIZI')])
    t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIIZ')])
    generators = [t1, t2, t3]
    paulixops = [qp.X(1), qp.X(2), qp.X(3)]
    u = tapering.clifford(generators, paulixops)
    import functools
    cliff = []
    for i, t in enumerate(generators):
        cliff.append(pauli_sentence(1 / 2 ** 0.5 * (paulixops[i] + t)))
    expected = functools.reduce(lambda p, q: p @ q, cliff).operation()
    got_ps = pauli_sentence(u)
    exp_ps = pauli_sentence(expected)
    assert set(got_ps.keys()) == set(exp_ps.keys()), f'clifford produced different Pauli words than expected.\ngot: {sorted((str(k) for k in got_ps.keys()))}\nexpected: {sorted((str(k) for k in exp_ps.keys()))}'
    for pw in exp_ps:
        assert np.isclose(got_ps[pw], exp_ps[pw]), f'Coefficient mismatch for {pw}: got {got_ps[pw]}, expected {exp_ps[pw]}'

def test_clifford_matches_manual_construction_s1_2_s0_27_s0_27():
    """Directly verify clifford equals the product built with (X + t) ordering."""
    import functools
    t1 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZZII')])
    t2 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIZI')])
    t3 = qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIIZ')])
    generators = [t1, t2, t3]
    paulixops = [qp.X(1), qp.X(2), qp.X(3)]
    u = tapering.clifford(generators, paulixops)
    factors = [pauli_sentence(1 / 2 ** 0.5 * (paulixops[i] + t)) for i, t in enumerate(generators)]
    expected_ps = functools.reduce(lambda p, q: p @ q, factors)
    got_ps = pauli_sentence(u)
    got_items = list(got_ps.items())
    exp_items = list(expected_ps.items())
    assert len(got_items) == len(exp_items)
    for (gw, gc), (ew, ec) in zip(got_items, exp_items):
        assert gw == ew, f'Pauli word order mismatch: got {gw}, expected {ew}'
        assert np.isclose(gc, ec), f'Coefficient mismatch for {gw}: got {gc}, expected {ec}'
import numpy as np
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.pauli import pauli_sentence

def test_taper_paulix_sector_order_matters_s1_1_s0_28():
    """taper must pass paulix_sector to _taper_pauli_sentence unchanged.

    Reversing the sector changes the element-wise pairing with paulixops,
    producing a different tapered Hamiltonian. We compare taper's output
    against a direct call to _taper_pauli_sentence with the original sector.
    """
    H = qp.Hamiltonian([1.0, 0.5, 0.25], [qp.pauli.string_to_pauli_word('ZZII'), qp.pauli.string_to_pauli_word('XXII'), qp.pauli.string_to_pauli_word('YYII')])
    generators = [qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZZII')]), qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIZI')])]
    paulixops = [qp.X(2), qp.X(3)]
    paulix_sector = [1, -1]
    got = tapering.taper(H, generators, paulixops, paulix_sector)
    ps_h = pauli_sentence(H)
    expected = tapering._taper_pauli_sentence(ps_h, generators, paulixops, paulix_sector)
    got_ps = pauli_sentence(got)
    exp_ps = pauli_sentence(expected)
    assert set(got_ps.keys()) == set(exp_ps.keys()), f'taper produced different Pauli words than expected.\ngot: {sorted((str(k) for k in got_ps.keys()))}\nexpected: {sorted((str(k) for k in exp_ps.keys()))}'
    for pw in exp_ps:
        assert np.isclose(got_ps[pw], exp_ps[pw]), f'Coefficient mismatch for {pw}: got {got_ps[pw]}, expected {exp_ps[pw]}'

def test_taper_reversed_sector_differs_s1_2_s0_29():
    """Sanity check: reversing a non-palindromic sector yields a different result.

    This ensures the previous test is meaningful (i.e., the mutation is
    observable for the chosen inputs).
    """
    H = qp.Hamiltonian([1.0, 0.5, 0.25], [qp.pauli.string_to_pauli_word('ZZII'), qp.pauli.string_to_pauli_word('XXII'), qp.pauli.string_to_pauli_word('YYII')])
    generators = [qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZZII')]), qp.Hamiltonian([1.0], [qp.pauli.string_to_pauli_word('ZIZI')])]
    paulixops = [qp.X(2), qp.X(3)]
    paulix_sector = [1, -1]
    ps_h = pauli_sentence(H)
    correct = tapering._taper_pauli_sentence(ps_h, generators, paulixops, paulix_sector)
    reversed_result = tapering._taper_pauli_sentence(ps_h, generators, paulixops, list(reversed(paulix_sector)))
    correct_ps = pauli_sentence(correct)
    reversed_ps = pauli_sentence(reversed_result)
    same = set(correct_ps.keys()) == set(reversed_ps.keys()) and all((np.isclose(correct_ps[k], reversed_ps[k]) for k in correct_ps))
    assert not same, 'Expected reversed paulix_sector to produce a different tapered Hamiltonian, but results matched. Test inputs are not discriminating.'

# === Segment 1 ===
import numpy as np
import pennylane as qp
from pennylane.qchem import tapering
from pennylane.pauli import PauliSentence, PauliWord

def test_build_generator_user_provided_sign_sensitive_s1_1():
    """A user-provided generator must satisfy U = exp(i G theta).

    The mutated version uses exp(-i G theta) when validating op_gen, so a
    correct generator will be rejected (or an incorrect one accepted).
    """
    op = qp.RX(0.3, wires=0)
    wire_order = [0]
    op_gen = qp.Hamiltonian([-0.5], [qp.PauliX(0)])
    result = tapering._build_generator(op, wire_order, op_gen=op_gen)
    assert isinstance(result, PauliSentence)
    assert np.isclose(result[PauliWord({0: 'X'})], -0.5)

def test_build_generator_rejects_wrong_sign_generator_s1_2():
    """A generator with the wrong sign must be rejected.

    On the original, op_gen = +0.5 * X is NOT a valid generator for RX(theta),
    so a ValueError is raised. On the mutated version, the sign flip makes
    +0.5 * X appear valid, so no error is raised.
    """
    op = qp.RX(0.3, wires=0)
    wire_order = [0]
    wrong_gen = qp.Hamiltonian([0.5], [qp.PauliX(0)])
    raised = False
    try:
        tapering._build_generator(op, wire_order, op_gen=wrong_gen)
    except ValueError:
        raised = True
    assert raised, 'Expected ValueError for an incorrect generator, but none was raised.'
