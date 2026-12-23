# === Segment 0 ===
import numpy as np
import pennylane as qp
from pennylane.qchem.tapering import taper_hf

def test_taper_hf_he_h_cation_s0_1():
    """Test taper_hf with He-H molecule (charge=1), matching the docstring example."""
    symbols = ['He', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4588684632]])
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert result.dtype in (np.int64, np.int32, int)
    assert len(result) == 2
    expected = np.array([1, 1])
    np.testing.assert_array_equal(result, expected)

def test_taper_hf_h2_s0_2():
    """Test taper_hf with H2 molecule at equilibrium."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert result.dtype in (np.int64, np.int32, int)
    assert len(result) <= n_qubits
    assert all((v in (0, 1) for v in result))

def test_taper_hf_h4_s0_3():
    """Test taper_hf with H4 chain molecule."""
    symbols = ['H'] * 4
    geometry = np.array([[0.0, 0.0, i * 0.74] for i in range(4)])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert result.dtype in (np.int64, np.int32, int)
    assert len(result) <= n_qubits
    assert all((v in (0, 1) for v in result))

def test_taper_hf_output_type_and_values_s0_4():
    """Test that taper_hf returns a numpy int array with binary values."""
    symbols = ['He', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4588684632]])
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert set(np.unique(result)).issubset({0, 1})
    assert len(result) <= n_qubits
    assert len(result) > 0

def test_taper_hf_lih_s0_5():
    """Test taper_hf with LiH molecule."""
    symbols = ['Li', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert all((v in (0, 1) for v in result))
    assert len(result) <= n_qubits

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.qchem.tapering import optimal_sector

def test_optimal_sector_h2_s1_1():
    """Test optimal_sector for H2 molecule as shown in the docstring example."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    result = optimal_sector(H, generators, 2)
    assert result == [1, -1, -1]

def test_optimal_sector_h2_sto3g_s1_2():
    """Test optimal_sector for H2 with a different basis/geometry."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    result = optimal_sector(H, generators, 2)
    assert isinstance(result, list)
    assert len(result) == len(generators)
    for val in result:
        assert val in (1, -1)

def test_optimal_sector_lih_s1_3():
    """Test optimal_sector for LiH molecule."""
    symbols = ['Li', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    result = optimal_sector(H, generators, 4)
    assert isinstance(result, list)
    assert len(result) == len(generators)
    for val in result:
        assert val in (1, -1)

def test_optimal_sector_active_electrons_less_than_zero_s1_4():
    """Test that ValueError is raised when active_electrons < 1."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    with pytest.raises(ValueError, match='The number of active electrons must be greater than zero'):
        optimal_sector(H, generators, 0)

def test_optimal_sector_active_electrons_negative_s1_5():
    """Test that ValueError is raised when active_electrons is negative."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    with pytest.raises(ValueError, match='The number of active electrons must be greater than zero'):
        optimal_sector(H, generators, -1)

def test_optimal_sector_electrons_exceed_orbitals_s1_6():
    """Test that ValueError is raised when active_electrons > num_orbitals."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    num_orbitals = len(H.wires)
    with pytest.raises(ValueError, match='Number of active orbitals cannot be smaller'):
        optimal_sector(H, generators, num_orbitals + 1)

def test_optimal_sector_electrons_equal_orbitals_s1_7():
    """Test that no error is raised when active_electrons equals num_orbitals."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    num_orbitals = len(H.wires)
    result = optimal_sector(H, generators, num_orbitals)
    assert isinstance(result, list)
    assert len(result) == len(generators)

def test_optimal_sector_single_active_electron_s1_8():
    """Test optimal_sector with active_electrons=1 (minimum valid value)."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    result = optimal_sector(H, generators, 1)
    assert isinstance(result, list)
    assert len(result) == len(generators)
    for val in result:
        assert val in (1, -1)

def test_optimal_sector_return_type_s1_9():
    """Test that the return value is a list of integers."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, -0.69440367], [0.0, 0.0, 0.69440367]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = qml.qchem.symmetry_generators(H)
    result = optimal_sector(H, generators, 2)
    assert isinstance(result, list)
    for val in result:
        assert isinstance(val, (int, np.integer))

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.qchem.tapering import _build_callables

def test_build_callables_non_callable_operation_and_gen_s2_1():
    """When neither operation nor op_gen is callable, they should be returned as-is."""
    op = qml.SingleExcitation(0.5, wires=[0, 1])
    gen = qml.Hamiltonian([0.25, -0.25], [qml.X(0) @ qml.Y(1), qml.Y(0) @ qml.X(1)])
    result_op, result_gen = _build_callables(op, op_gen=gen)
    assert result_op is op
    assert result_gen is gen

def test_build_callables_callable_operation_s2_2():
    """When operation is a callable class, it should be instantiated with 1.0 and op_wires."""
    result_op, result_gen = _build_callables(qml.SingleExcitation, op_wires=[0, 2])
    assert isinstance(result_op, qml.SingleExcitation)
    assert result_op.wires.tolist() == [0, 2]
    assert result_op.data[0] == 1.0
    assert result_gen is None

def test_build_callables_callable_op_gen_s2_3():
    """When op_gen is a callable, it should be called with wires keyword argument."""

    def gen_fn(wires):
        return qml.Hamiltonian([0.25, -0.25], [qml.X(wires[0]) @ qml.Y(wires[1]), qml.Y(wires[0]) @ qml.X(wires[1])])
    op = qml.SingleExcitation(1.0, wires=[0, 2])
    result_op, result_gen = _build_callables(op, op_wires=[0, 2], op_gen=gen_fn)
    assert result_op is op
    assert isinstance(result_gen, qml.Hamiltonian)
    assert result_gen.wires.tolist() == [0, 2]

def test_build_callables_both_callable_s2_4():
    """When both operation and op_gen are callables, both should be instantiated."""

    def gen_fn(wires):
        return qml.Hamiltonian([0.25, -0.25], [qml.X(wires[0]) @ qml.Y(wires[1]), qml.Y(wires[0]) @ qml.X(wires[1])])
    result_op, result_gen = _build_callables(qml.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
    assert isinstance(result_op, qml.SingleExcitation)
    assert result_op.wires.tolist() == [0, 2]
    assert result_op.data[0] == 1.0
    assert isinstance(result_gen, qml.Hamiltonian)
    assert result_gen.wires.tolist() == [0, 2]

def test_build_callables_callable_operation_no_wires_raises_valueerror_s2_5():
    """When operation is callable but op_wires is None, ValueError should be raised."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qml.SingleExcitation, op_wires=None)

def test_build_callables_callable_op_gen_no_wires_raises_valueerror_s2_6():
    """When op_gen is callable but op_wires is None, ValueError should be raised."""

    def gen_fn(wires):
        return qml.Hamiltonian([1.0], [qml.X(0)])
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qml.SingleExcitation(1.0, wires=[0, 1]), op_wires=None, op_gen=gen_fn)

def test_build_callables_op_gen_wrong_signature_raises_typeerror_s2_7():
    """When op_gen is callable but does not accept 'wires' as keyword arg, TypeError should be raised."""

    def bad_gen_fn():
        return qml.Hamiltonian([1.0], [qml.X(0)])
    op = qml.SingleExcitation(1.0, wires=[0, 1])
    with pytest.raises(TypeError, match="Generator function provided with 'op_gen' should have 'wires'"):
        _build_callables(op, op_wires=[0, 1], op_gen=bad_gen_fn)

# === Segment 3 ===
import pennylane as qp
from pennylane.qchem.tapering import _build_generator
from pennylane.pauli import PauliSentence
import pytest

def test_build_generator_reaches_type_validation_s3_1():
    """Test that _build_generator reaches the type validation at line 534
    when op_gen is None and the operation doesn't produce a valid type."""

    class SimpleOperation:
        """A simple operation class without pauli_rep."""

        def __init__(self):
            self.wires = qp.wires.Wires([0])

        def __repr__(self):
            return 'SimpleOperation()'
    operation = SimpleOperation()
    wire_order = qp.wires.Wires([0, 1, 2])
    with pytest.raises(Exception) as exc_info:
        _build_generator(operation, wire_order, op_gen=None)
    assert exc_info.value is not None

# === Segment 4 ===
import pennylane as qp
from pennylane.qchem.tapering import _build_generator
from pennylane.pauli import PauliSentence, PauliWord
import pytest

def test_build_generator_reaches_type_validation_s4_1():
    """Test that _build_generator reaches the type validation at line 534
    when op_gen is None and the derived op_gen is not a valid type."""
    operation = PauliWord({0: 'X', 1: 'Z'})
    wire_order = qp.wires.Wires([0, 1, 2])
    with pytest.raises(Exception) as exc_info:
        _build_generator(operation, wire_order, op_gen=None)
    assert exc_info.value is not None

# === Segment 5 ===
import pennylane as qp
from pennylane.qchem.tapering import _build_generator
from pennylane.wires import Wires
from pennylane.pauli import PauliSentence

def test_build_generator_non_parametrized_gate_s5_1():
    """Test that _build_generator reaches line 519 with a non-parametrized gate."""
    operation = qp.PauliX(0)
    wire_order = Wires([0, 1])
    result = _build_generator(operation, wire_order, op_gen=None)
    assert isinstance(result, PauliSentence), f'Expected PauliSentence, got {type(result)}'
    assert len(result) > 0, 'Expected non-empty PauliSentence'

# === Segment 6 ===
import pytest
import pennylane as qp
from pennylane.pauli import PauliWord
from pennylane.qchem.tapering import _build_generator
from pennylane.wires import Wires

def test_build_generator_invalid_op_gen_s6_1():
    """Test that _build_generator raises ValueError for invalid op_gen type."""
    operation = PauliWord({0: 'X', 1: 'Z'})
    wire_order = Wires([0, 1])
    invalid_op_gen = 'not_a_valid_operator'
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(operation, wire_order, op_gen=invalid_op_gen)

# === Segment 7 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.qchem.tapering import _build_generator

def test_build_generator_raises_value_error_wrong_generator_s7_1():
    """Test that _build_generator raises ValueError when op_gen is not the correct generator."""
    wire_order = [0]
    operation = qp.Hadamard(0)
    op_gen = qp.ops.LinearCombination([1.0], [qp.PauliZ(0)])
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(operation, wire_order, op_gen=op_gen)

# === Segment 8 ===
import pennylane as qp
from pennylane.qchem.tapering import _build_generator

def test_build_generator_reaches_pauli_rep_s8_1():
    op = qp.ops.PauliRot(1.0, 'X', wires=[0])
    wire_order = qp.wires.Wires([0])
    result = _build_generator(op, wire_order, op_gen=None)
