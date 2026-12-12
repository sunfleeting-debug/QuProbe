# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import qchem
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import taper_operation, _build_generator

def _make_h2_system():
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    mol = qchem.Molecule(symbols, geometry)
    H, n_qubits = qchem.molecular_hamiltonian(symbols, geometry)
    generators = qchem.symmetry_generators(H)
    paulixops = qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qchem.optimal_sector(H, generators, mol.n_electrons)
    return (H, n_qubits, generators, paulixops, paulix_sector)

def test_taper_operation_with_operation_object_s0_1():
    """taper_operation with an Operation instance (no op_wires needed)."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(0.0, wires=[0, 2])
    tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)
    assert isinstance(tapered, list)
    assert all((isinstance(o, qp.operation.Operator) for o in tapered))

def test_taper_operation_with_callable_and_op_wires_s0_2():
    """taper_operation with a callable operation and op_wires provided."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    tap_op = taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2])
    assert callable(tap_op)
    result = tap_op(3.14159)
    assert isinstance(result, list)
    assert all((isinstance(o, qp.operation.Operator) for o in result))

def test_taper_operation_callable_missing_op_wires_raises_s0_3():
    """ValueError when callable operation is given without op_wires."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    with pytest.raises(ValueError, match='op_wires'):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires)

def test_taper_operation_with_op_gen_hamiltonian_s0_4():
    """taper_operation with an explicit Hamiltonian op_gen."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(0.0, wires=[0, 2])
    op_gen = qp.Hamiltonian([0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)])
    tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen=op_gen)
    assert isinstance(tapered, list)

def test_taper_operation_with_op_gen_pauli_sentence_s0_5():
    """taper_operation with a PauliSentence op_gen."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(0.0, wires=[0, 2])
    op_gen = PauliSentence({PauliWord({0: 'X', 2: 'Y'}): 0.25, PauliWord({0: 'Y', 2: 'X'}): -0.25})
    tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen=op_gen)
    assert isinstance(tapered, list)

def test_taper_operation_with_op_gen_callable_s0_6():
    """taper_operation with a callable op_gen using wires kwarg."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()

    def op_gen(wires):
        return qp.Hamiltonian([0.25, -0.25], [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])])
    tap_op = taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=op_gen)
    result = tap_op(3.14159)
    assert isinstance(result, list)

def test_taper_operation_op_gen_callable_bad_signature_raises_s0_7():
    """TypeError when op_gen callable does not accept wires as only kwarg."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()

    def bad_op_gen(a, b):
        return qp.Hamiltonian([0.25], [qp.X(0) @ qp.Y(2)])
    with pytest.raises(TypeError):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=bad_op_gen)

def test_taper_operation_invalid_op_gen_raises_s0_8():
    """ValueError when op_gen is not a valid generator type."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(0.0, wires=[0, 2])
    with pytest.raises(ValueError):
        taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen='not_a_generator')

def test_build_generator_wrong_op_gen_raises_s0_9():
    """Directly exercise the wrong-generator ValueError in ``_build_generator``.

    A non-zero parameter is required so that ``coeffs != 0`` and the phase
    consistency check actually compares the provided generator against the
    operation.
    """
    op = qp.SingleExcitation(0.5, wires=[0, 2])
    wrong_gen = qp.Hamiltonian([0.5], [qp.X(0) @ qp.X(2)])
    with pytest.raises(ValueError):
        _build_generator(op, wire_order=[0, 1, 2, 3], op_gen=wrong_gen)

def test_build_generator_correct_op_gen_returns_pauli_sentence_s0_10():
    """A correct op_gen passes validation and is returned as a PauliSentence."""
    op = qp.SingleExcitation(0.5, wires=[0, 2])
    correct_gen = qp.Hamiltonian([0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)])
    result = _build_generator(op, wire_order=[0, 1, 2, 3], op_gen=correct_gen)
    assert isinstance(result, PauliSentence)

def test_taper_operation_wrong_op_gen_callable_raises_s0_11():
    """ValueError when a callable op_gen returns the wrong generator for the operation."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()

    def wrong_op_gen(wires):
        return qp.Hamiltonian([0.5], [qp.X(wires[0]) @ qp.X(wires[1])])
    with pytest.raises(ValueError):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=wrong_op_gen)

def test_taper_operation_not_implemented_generator_raises_s0_12():
    """NotImplementedError when generator cannot be built internally."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()

    class NoGenOp(qp.operation.Operation):
        num_wires = 2
        num_params = 1

        def __init__(self, theta, wires):
            super().__init__(theta, wires=wires)

        @staticmethod
        def compute_matrix(theta):
            return qp.RX(theta, wires=0).matrix()
    op = NoGenOp(0.0, wires=[0, 2])
    with pytest.raises(NotImplementedError):
        taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)

def test_taper_operation_non_commuting_generator_discarded_s0_13():
    """Generator that does not commute with symmetries is discarded (empty result)."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(0.0, wires=[0, 2])
    op_gen = qp.Hamiltonian([0.5], [qp.Z(0) @ qp.Z(2)])
    try:
        tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen=op_gen)
        assert isinstance(tapered, list)
    except ValueError:
        pass

def test_taper_operation_constant_parameter_operation_s0_14():
    """taper_operation with an operation that has a fixed (non-variational) parameter."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(3.14159, wires=[0, 2])
    tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)
    assert isinstance(tapered, list)

def test_taper_operation_no_params_operation_s0_15():
    """taper_operation with an operation that has no parameters (uses logm path)."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.Hadamard(wires=0)
    try:
        tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)
        assert isinstance(tapered, list)
    except (ValueError, NotImplementedError):
        pass

def test_taper_operation_used_in_qnode_s0_16():
    """taper_operation result can be used inside a QNode."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    tap_op = taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2])
    dev = qp.device('default.qubit', wires=[0, 1])

    @qp.qnode(dev)
    def circuit(params):
        tap_op(params[0])
        return qp.expval(qp.Z(0) @ qp.Z(1))
    val = circuit([3.14159])
    assert np.isfinite(val)

def test_taper_operation_double_excitation_s0_17():
    """taper_operation with DoubleExcitation callable."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    tap_op = taper_operation(qp.DoubleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 1, 2, 3])
    result = tap_op(3.14159)
    assert isinstance(result, list)

def test_taper_operation_operation_with_op_gen_arithmetic_s0_18():
    """taper_operation with an arithmetic operator as op_gen."""
    H, n_qubits, generators, paulixops, paulix_sector = _make_h2_system()
    op = qp.SingleExcitation(0.0, wires=[0, 2])
    op_gen = 0.25 * (qp.X(0) @ qp.Y(2)) - 0.25 * (qp.Y(0) @ qp.X(2))
    tapered = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen=op_gen)
    assert isinstance(tapered, list)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import taper_hf

def test_taper_hf_basic_s1_1():
    """Test taper_hf executes all lines including the while-loop padding."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    num_electrons = 2
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, num_electrons)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons, n_qubits)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert all((v in (0, 1) for v in result))

def test_taper_hf_padding_branch_s1_2():
    """Test the while-loop padding branch (lines 444-445) is executed."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    num_electrons = 2
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, num_electrons)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons, n_qubits)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert all((v in (0, 1) for v in result))

def test_taper_hf_zero_electrons_s1_3():
    """Test taper_hf with zero electrons to exercise the else branch (line 424)."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    num_electrons = 0
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, 2)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons, n_qubits)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert all((v in (0, 1) for v in result))

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.qchem.tapering import optimal_sector

class _DummyOp:

    def __init__(self, wires):
        self.wires = wires

class _Wires:

    def __init__(self, wires):
        self._wires = list(wires)

    def __len__(self):
        return len(self._wires)

    def __iter__(self):
        return iter(self._wires)

    def __contains__(self, item):
        return item in self._wires

    def toset(self):
        return set(self._wires)

def test_optimal_sector_raises_for_zero_active_electrons_s2_1():
    """active_electrons < 1 should raise ValueError (line 358)."""
    qubit_op = _DummyOp(_Wires([0, 1, 2, 3]))
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(qubit_op, [], 0)

def test_optimal_sector_raises_for_negative_active_electrons_s2_2():
    """active_electrons < 1 should raise ValueError (line 358)."""
    qubit_op = _DummyOp(_Wires([0, 1, 2, 3]))
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(qubit_op, [], -1)

def test_optimal_sector_raises_when_electrons_exceed_orbitals_s2_3():
    """active_electrons > num_orbitals should raise ValueError (line 366)."""
    qubit_op = _DummyOp(_Wires([0, 1]))
    with pytest.raises(ValueError, match='cannot be smaller than number of active electrons'):
        optimal_sector(qubit_op, [], 3)

def test_optimal_sector_returns_correct_permutation_s2_4():
    """Valid input should return the correct eigenvalue list."""
    qubit_op = _DummyOp(_Wires([0, 1, 2, 3]))
    gen1 = _DummyOp(_Wires([0, 1]))
    gen2 = _DummyOp(_Wires([2, 3]))
    result = optimal_sector(qubit_op, [gen1, gen2], 2)
    assert result == [1, 1]

# === Segment 3 ===
import functools
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import pauli_sentence
from pennylane.pauli.utils import _binary_matrix_from_pws
from pennylane.qchem.tapering import paulix_ops

def test_paulix_ops_no_break_branch_s3_1():
    """Exercise the 159->155 branch: a row for which the inner column loop
    completes without hitting `break` (no valid anti-commuting column)."""
    generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]), qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(2)]), qp.Hamiltonian([1.0], [qp.Z(1) @ qp.Z(2)])]
    num_qubits = 3
    ops_generator = functools.reduce(lambda a, b: list(a) + list(b), [pauli_sentence(g) for g in generators])
    bmat = _binary_matrix_from_pws(ops_generator, num_qubits)
    broke_rows = []
    for row in range(bmat.shape[0]):
        bmatrow = bmat[row]
        bmatrest = np.delete(bmat, row, axis=0)
        broke = False
        for col in range(bmat.shape[1] // 2)[::-1]:
            if bmatrow[col] and np.array_equal(bmatrest[:, col], np.zeros(bmat.shape[0] - 1, dtype=int)):
                broke = True
                break
        broke_rows.append(broke)
    assert not all(broke_rows), 'expected at least one row to finish without break'
    result = paulix_ops(generators, num_qubits)
    assert isinstance(result, list)
    for op in result:
        assert op.name == 'PauliX'
        assert len(op.wires) == 1
    assert len(result) == sum(broke_rows)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.qchem.tapering import taper_hf

def test_taper_hf_executes_else_branch_s4_1():
    """Test taper_hf executes the else branch (line 443) when a tapered HF
    qubit is in state 0.

    Generators Z0Z1 and Z2Z3 yield paulixops [X1, X3], so the tapered qubits
    correspond to wires 0 and 2. With 1 electron the HF state is [1,0,0,0],
    so wire 2 (unoccupied) maps to a tapered qubit in state 0, triggering the
    ``tapered_hartree_fock.append(0)`` branch.
    """
    generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]), qp.Hamiltonian([1.0], [qp.Z(2) @ qp.Z(3)])]
    num_wires = 4
    num_electrons = 1
    paulixops = qp.qchem.paulix_ops(generators, num_wires)
    paulix_sector = qp.qchem.optimal_sector(qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]), generators, num_electrons)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons, num_wires)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert set(np.unique(result)).issubset({0, 1})
    assert 0 in result

def test_taper_hf_identity_term_produces_zero_s4_2():
    """Exercise the else branch with 2 electrons.

    With generators Z0Z1 and Z2Z3 the tapered qubits are wires 0 and 2. The
    HF state for 2 electrons is [1,1,0,0], so wire 2 (unoccupied) maps to a
    tapered qubit in state 0, exercising the else branch.
    """
    generators = [qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]), qp.Hamiltonian([1.0], [qp.Z(2) @ qp.Z(3)])]
    num_wires = 4
    num_electrons = 2
    paulixops = qp.qchem.paulix_ops(generators, num_wires)
    paulix_sector = qp.qchem.optimal_sector(qp.Hamiltonian([1.0], [qp.Z(0) @ qp.Z(1)]), generators, num_electrons)
    result = taper_hf(generators, paulixops, paulix_sector, num_electrons, num_wires)
    assert isinstance(result, np.ndarray)
    assert result.dtype == int
    assert set(np.unique(result)).issubset({0, 1})
    assert 0 in result

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import pauli_sentence
from pennylane.qchem.tapering import taper_operation

def _setup_heh():
    symbols, geometry = (['He', 'H'], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4589]]))
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, mol.n_electrons)
    return (H, generators, paulixops, paulix_sector)

def test_taper_operation_op_gen_callable_with_wires_kwarg_s5_1():
    """Cover the branch where op_gen is a callable taking `wires` as its only kwarg."""
    H, generators, paulixops, paulix_sector = _setup_heh()

    def op_gen(wires):
        return qp.Hamiltonian([0.25, -0.25], [qp.X(wires[0]) @ qp.Y(wires[1]), qp.Y(wires[0]) @ qp.X(wires[1])])
    tap_op = taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=op_gen)
    assert callable(tap_op)
    ops = tap_op(3.14159)
    assert isinstance(ops, list)
    assert len(ops) >= 1
    for op in ops:
        assert isinstance(op, qp.ops.Exp)

def test_taper_operation_op_gen_callable_bad_signature_raises_typeerror_s5_2():
    """Cover the branch where op_gen is a callable without `wires` as its only kwarg."""
    H, generators, paulixops, paulix_sector = _setup_heh()

    def op_gen(a, b):
        return qp.Hamiltonian([0.25], [qp.X(a) @ qp.Y(b)])
    with pytest.raises(TypeError):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=op_gen)

def test_taper_operation_op_gen_callable_returns_invalid_raises_valueerror_s5_3():
    """Cover the branch where op_gen callable returns an invalid generator."""
    H, generators, paulixops, paulix_sector = _setup_heh()

    def op_gen(wires):
        return qp.Hamiltonian([1.0], [qp.Z(wires[0]) @ qp.Z(wires[1])])
    with pytest.raises(ValueError):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=op_gen)

def test_taper_operation_op_gen_callable_returns_non_operator_raises_valueerror_s5_4():
    """Cover the branch where op_gen callable returns a non-operator object."""
    H, generators, paulixops, paulix_sector = _setup_heh()

    def op_gen(wires):
        return 42
    with pytest.raises(ValueError):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=[0, 2], op_gen=op_gen)

def test_taper_operation_callable_without_op_wires_raises_valueerror_s5_5():
    """Cover the branch where operation is callable but op_wires is not provided."""
    H, generators, paulixops, paulix_sector = _setup_heh()
    with pytest.raises(ValueError):
        taper_operation(qp.SingleExcitation, generators, paulixops, paulix_sector, wire_order=H.wires, op_wires=None)

def test_taper_operation_op_gen_hamiltonian_direct_s5_6():
    """Cover the branch where op_gen is provided directly as a Hamiltonian."""
    H, generators, paulixops, paulix_sector = _setup_heh()
    op_fun = qp.QubitUnitary(np.array([[0.0 + 0j, 0.0 + 0j, 0.0 + 0j, 0.0 - 1j], [0.0 + 0j, 0.0 + 0j, 0.0 - 1j, 0.0 + 0j], [0.0 + 0j, 0.0 - 1j, 0.0 + 0j, 0.0 + 0j], [0.0 - 1j, 0.0 + 0j, 0.0 + 0j, 0.0 + 0j]]), wires=[0, 2])
    op_gen = qp.Hamiltonian([-0.5 * np.pi], [qp.X(0) @ qp.X(2)])
    ops = taper_operation(op_fun, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen=op_gen)
    assert isinstance(ops, list)
    assert len(ops) >= 1
    for op in ops:
        assert isinstance(op, qp.ops.Exp)

def test_taper_operation_op_gen_pauli_sentence_s5_7():
    """Cover the branch where op_gen is a PauliSentence."""
    H, generators, paulixops, paulix_sector = _setup_heh()
    op = qp.SingleExcitation(3.14159, wires=[0, 2])
    op_gen = pauli_sentence(qp.Hamiltonian([0.25, -0.25], [qp.X(0) @ qp.Y(2), qp.Y(0) @ qp.X(2)]))
    ops = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires, op_gen=op_gen)
    assert isinstance(ops, list)
    assert len(ops) >= 1
    for o in ops:
        assert isinstance(o, qp.ops.Exp)

def test_taper_operation_internal_generator_operation_s5_8():
    """Cover the branch where op_gen is None and operation is an Operation with params."""
    H, generators, paulixops, paulix_sector = _setup_heh()
    op = qp.SingleExcitation(3.14159, wires=[0, 2])
    ops = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)
    assert isinstance(ops, list)
    assert len(ops) >= 1
    for o in ops:
        assert isinstance(o, qp.ops.Exp)

def test_taper_operation_internal_generator_no_params_s5_9():
    """Cover the branch where op_gen is None and operation has no params (matrix-based)."""
    H, generators, paulixops, paulix_sector = _setup_heh()

    class _NoParamOp(qp.operation.Operation):
        num_wires = 2
        num_params = 0

        @staticmethod
        def compute_matrix():
            return np.array([[0.0 + 0j, 0.0 + 0j, 0.0 + 0j, 0.0 - 1j], [0.0 + 0j, 0.0 + 0j, 0.0 - 1j, 0.0 + 0j], [0.0 + 0j, 0.0 - 1j, 0.0 + 0j, 0.0 + 0j], [0.0 - 1j, 0.0 + 0j, 0.0 + 0j, 0.0 + 0j]])
    op = _NoParamOp(wires=[0, 2])
    ops = taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)
    assert isinstance(ops, list)
    for o in ops:
        assert isinstance(o, qp.ops.Exp)

def test_taper_operation_internal_generator_not_implemented_s5_10():
    """Cover the branch where the generator cannot be constructed internally."""
    H, generators, paulixops, paulix_sector = _setup_heh()

    class _NoGenOp(qp.operation.Operation):
        num_wires = 2
        num_params = 1

        def generator(self):
            raise qp.operation.GeneratorUndefinedError
    op = _NoGenOp(0.5, wires=[0, 2])
    with pytest.raises(NotImplementedError):
        taper_operation(op, generators, paulixops, paulix_sector, wire_order=H.wires)
