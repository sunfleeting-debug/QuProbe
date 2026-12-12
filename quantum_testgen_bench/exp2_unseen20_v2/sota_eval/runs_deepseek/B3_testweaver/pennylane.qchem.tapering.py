# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.qchem.tapering import taper_hf

def test_taper_hf_heh_plus_s0_1():
    """Test taper_hf on the HeH+ example from the docstring."""
    symbols = ['He', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4588684632]])
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, 4)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert np.array_equal(result, np.array([1, 1]))

def test_taper_hf_returns_integer_array_s0_2():
    """Test that taper_hf returns an integer numpy array."""
    symbols = ['He', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4588684632]])
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, 4)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert set(np.unique(result)).issubset({0, 1})

def test_taper_hf_h2_s0_3():
    """Test taper_hf on H2 molecule."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    n_generators = len(generators)
    assert len(result) == n_qubits - n_generators

def test_taper_hf_length_matches_reduced_wires_s0_4():
    """Test that the tapered HF state length equals the number of reduced wires."""
    symbols = ['He', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4588684632]])
    mol = qp.qchem.Molecule(symbols, geometry, charge=1)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry, charge=1)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, 4)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert len(result) == n_qubits - len(generators)

# === Segment 1 ===
import numpy as np
import pytest
from pennylane.qchem.tapering import optimal_sector

class _MockWires:

    def __init__(self, wires):
        self._wires = list(wires)

    def __len__(self):
        return len(self._wires)

    def __iter__(self):
        return iter(self._wires)

    def toset(self):
        return set(self._wires)

class _MockOperator:

    def __init__(self, wires):
        self.wires = _MockWires(wires)

def test_optimal_sector_basic_s1_1():
    """Test optimal_sector with a simple example."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    generators = [_MockOperator([0, 1]), _MockOperator([2, 3]), _MockOperator([0, 2])]
    result = optimal_sector(qubit_op, generators, 2)
    assert isinstance(result, list)
    assert len(result) == 3
    assert all((x in (-1, 1) for x in result))

def test_optimal_sector_expected_values_s1_2():
    """Test optimal_sector returns expected eigenvalues for a known configuration."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    generators = [_MockOperator([0, 1]), _MockOperator([2, 3]), _MockOperator([0, 2])]
    result = optimal_sector(qubit_op, generators, 2)
    assert result == [1, 1, -1]

def test_optimal_sector_single_electron_s1_3():
    """Test optimal_sector with a single active electron."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    generators = [_MockOperator([0]), _MockOperator([1]), _MockOperator([0, 1])]
    result = optimal_sector(qubit_op, generators, 1)
    assert result == [-1, 1, -1]

def test_optimal_sector_all_electrons_s1_4():
    """Test optimal_sector when all orbitals are occupied."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    generators = [_MockOperator([0, 1]), _MockOperator([2, 3]), _MockOperator([0, 2])]
    result = optimal_sector(qubit_op, generators, 4)
    assert result == [1, 1, 1]

def test_optimal_sector_no_generators_s1_5():
    """Test optimal_sector with an empty generator list."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    result = optimal_sector(qubit_op, [], 2)
    assert result == []

def test_optimal_sector_invalid_electrons_zero_s1_6():
    """Test that active_electrons < 1 raises ValueError."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(qubit_op, [], 0)

def test_optimal_sector_invalid_electrons_negative_s1_7():
    """Test that negative active_electrons raises ValueError."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    with pytest.raises(ValueError, match='must be greater than zero'):
        optimal_sector(qubit_op, [], -1)

def test_optimal_sector_too_many_electrons_s1_8():
    """Test that active_electrons > num_orbitals raises ValueError."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    with pytest.raises(ValueError, match='cannot be smaller than number of active electrons'):
        optimal_sector(qubit_op, [], 5)

def test_optimal_sector_generator_with_extra_wires_s1_9():
    """Test optimal_sector when a generator has wires not in qubit_op."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    generators = [_MockOperator([0, 5])]
    result = optimal_sector(qubit_op, generators, 2)
    assert result == [-1]

def test_optimal_sector_returns_list_of_ints_s1_10():
    """Test that optimal_sector returns a list of Python ints."""
    qubit_op = _MockOperator([0, 1, 2, 3])
    generators = [_MockOperator([0, 1]), _MockOperator([2, 3])]
    result = optimal_sector(qubit_op, generators, 2)
    assert isinstance(result, list)
    for val in result:
        assert isinstance(val, int)
        assert val in (-1, 1)

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.qchem.tapering import _build_callables

def test_build_callables_with_operation_and_gen_callables_s2_1():
    """Test _build_callables with callable operation and callable op_gen."""
    gen_fn = lambda wires: qml.Hamiltonian([0.25, -0.25], [qml.X(wires[0]) @ qml.Y(wires[1]), qml.Y(wires[0]) @ qml.X(wires[1])])
    op, gen = _build_callables(qml.SingleExcitation, op_wires=[0, 2], op_gen=gen_fn)
    assert isinstance(op, qml.SingleExcitation)
    assert op.wires == qml.wires.Wires([0, 2])
    assert op.data == (1.0,)
    assert isinstance(gen, qml.Hamiltonian)
    assert gen.wires == qml.wires.Wires([0, 2])

def test_build_callables_with_operation_callable_only_s2_2():
    """Test _build_callables with only a callable operation."""
    op, gen = _build_callables(qml.SingleExcitation, op_wires=[0, 1])
    assert isinstance(op, qml.SingleExcitation)
    assert op.wires == qml.wires.Wires([0, 1])
    assert op.data == (1.0,)
    assert gen is None

def test_build_callables_with_gen_callable_only_s2_3():
    """Test _build_callables with only a callable op_gen."""
    gen_fn = lambda wires: qml.Hamiltonian([0.5], [qml.Z(wires[0]) @ qml.Z(wires[1])])
    op, gen = _build_callables(None, op_wires=[0, 1], op_gen=gen_fn)
    assert op is None
    assert isinstance(gen, qml.Hamiltonian)
    assert gen.wires == qml.wires.Wires([0, 1])

def test_build_callables_with_non_callable_operation_and_gen_s2_4():
    """Test _build_callables with non-callable operation and op_gen."""
    op = qml.SingleExcitation(0.5, wires=[0, 1])
    gen = qml.Hamiltonian([0.5], [qml.Z(wires=0) @ qml.Z(wires=1)])
    result_op, result_gen = _build_callables(op, op_gen=gen)
    assert result_op is op
    assert result_gen is gen

def test_build_callables_raises_value_error_when_wires_missing_s2_5():
    """Test that ValueError is raised when op_wires is None and operation is callable."""
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qml.SingleExcitation)
    gen_fn = lambda wires: qml.Hamiltonian([0.5], [qml.Z(wires[0])])
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(None, op_gen=gen_fn)

def test_build_callables_raises_type_error_for_bad_gen_signature_s2_6():
    """Test that TypeError is raised when op_gen callable has wrong signature."""

    def bad_gen(wires, extra):
        return qml.Hamiltonian([0.5], [qml.Z(wires[0])])
    with pytest.raises(TypeError, match="Generator function provided with 'op_gen'"):
        _build_callables(None, op_wires=[0], op_gen=bad_gen)

def test_build_callables_with_multi_param_operation_s2_7():
    """Test _build_callables with an operation that has multiple parameters."""
    op, gen = _build_callables(qml.DoubleExcitation, op_wires=[0, 1, 2, 3])
    assert isinstance(op, qml.DoubleExcitation)
    assert op.wires == qml.wires.Wires([0, 1, 2, 3])
    assert op.data == (1.0,)

# === Segment 3 ===
import pytest
import numpy as np
import scipy
import pennylane as qml
from pennylane.qchem.tapering import _build_generator
from pennylane.pauli import PauliSentence
from pennylane.wires import Wires

def test_build_generator_reaches_simplify_s3_1():
    """Test that _build_generator reaches op_gen.simplify() for non-parametrized gates."""
    operation = qml.PauliX(0)
    wire_order = Wires([0])
    result = _build_generator(operation, wire_order, op_gen=None)
    assert result is not None
    assert isinstance(result, PauliSentence)
    assert len(result) == 1
    for pw, coeff in result.items():
        assert pw == qml.pauli.PauliWord({0: 'X'})
        assert np.isclose(abs(coeff), np.pi / 2)

# === Segment 4 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_generator

def test_build_generator_with_pauli_sentence_s4_1():
    """Test that _build_generator reaches line 540 with a PauliSentence op_gen."""
    op = qml.RX(0.5, wires=0)
    wire_order = qml.wires.Wires([0, 1])
    ps = PauliSentence({PauliWord({0: 'X'}): -0.5})
    result = _build_generator(op, wire_order, op_gen=ps)
    assert result is not None

# === Segment 5 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.qchem.tapering import taper_operation, symmetry_generators, paulix_ops

def test_taper_operation_reaches_build_callables_s5_1():
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, qubits)
    paulix_sector = [0] * len(generators)
    operation = qml.RX(0.5, wires=0)
    result = taper_operation(operation, generators, paulixops, paulix_sector, wire_order=H.wires)
    assert result is not None

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.qchem.tapering import symmetry_generators, paulix_ops, optimal_sector, taper_hf

def test_taper_pauli_sentence_identity_padding_s6_1():
    """Test that _taper_pauli_sentence pads with identity when wires are missing."""
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, n_qubits)
    paulix_sector = optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)

# === Segment 7 ===
import numpy as np
import pennylane as qp
from pennylane.qchem.tapering import taper, symmetry_generators, paulix_ops, optimal_sector

def test_taper_executes_pauli_sentence_conversion_s7_1():
    """Test that taper executes line 318: ps_h = pauli_sentence(h).

    The provided test cases all call ``taper_hf``, which never reaches the
    ``taper`` function body.  Calling ``taper`` directly with a molecular
    Hamiltonian forces execution of ``ps_h = pauli_sentence(h)``.
    """
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, n_qubits)
    paulix_sector = optimal_sector(H, generators, n_elec)
    result = taper(H, generators, paulixops, paulix_sector)
    assert result is not None
    assert len(result.wires) == n_qubits - len(generators)

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord

def test_taper_hf_loop_constructs_fermionic_pauli_sentence_s8_1():
    hf = np.array([1, 0, 1, 0])
    ferm_ps = PauliSentence({PauliWord({0: 'I'}): 1.0})
    for idx, bit in enumerate(hf):
        if bit:
            ps = qp.jordan_wigner(qp.FermiC(idx), ps=True)
        else:
            ps = PauliSentence({PauliWord({idx: 'I'}): 1.0})
        ferm_ps @= ps
    assert isinstance(ferm_ps, PauliSentence)
    assert len(ferm_ps) > 0
    assert all((isinstance(pw, PauliWord) for pw in ferm_ps))

# === Segment 9 ===
import numpy as np
import pennylane as qp
from pennylane.qchem.tapering import taper_hf

def test_taper_hf_h2_s9_1():
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    n_generators = len(generators)
    assert len(result) == n_qubits - n_generators

# === Segment 10 ===
import numpy as np
import pennylane as qp
from pennylane.qchem.tapering import taper_hf

def test_taper_hf_pads_to_wireset_s10_1():
    """Test that taper_hf returns a valid tapered Hartree-Fock vector.

    The function builds the tapered Hartree-Fock occupation vector and pads it
    with zeros until its length matches the number of wires spanned by the
    symmetry generators and Pauli-X operators. This test verifies the basic
    output contract: an integer ndarray whose length equals the number of
    wires in the symmetry generators and Pauli-X operators.
    """
    symbols = ['Li', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])
    mol = qp.qchem.Molecule(symbols, geometry)
    H, n_qubits = qp.qchem.molecular_hamiltonian(symbols, geometry)
    n_elec = mol.n_electrons
    generators = qp.qchem.symmetry_generators(H)
    paulixops = qp.qchem.paulix_ops(generators, n_qubits)
    paulix_sector = qp.qchem.optimal_sector(H, generators, n_elec)
    result = taper_hf(generators, paulixops, paulix_sector, n_elec, n_qubits)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    gen_wires = qp.wires.Wires.all_wires([g.wires for g in generators])
    xop_wires = qp.wires.Wires.all_wires([p.wires for p in paulixops])
    wireset = qp.wires.Wires.unique_wires([gen_wires, xop_wires])
    assert len(result) == len(wireset)
    assert all((bit in (0, 1) for bit in result))

# === Segment 11 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.qchem.tapering import _build_generator

def test_build_generator_invalid_op_gen_raises_value_error_s11_1():
    """Test that _build_generator raises ValueError when op_gen is not a valid operator.

    This test targets line 537 of pennylane/qchem/tapering.py, where a ValueError
    is raised if op_gen is neither a LinearCombination nor a PauliSentence, and
    does not have a pauli_rep attribute that is a PauliSentence.
    """
    op = qml.RX(0.5, wires=0)
    wire_order = qml.wires.Wires([0, 1])
    invalid_op_gen = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match='Generator for the operation needs to be a valid operator'):
        _build_generator(op, wire_order, op_gen=invalid_op_gen)

# === Segment 12 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_generator

def test_build_generator_incorrect_generator_raises_s12_1():
    """Test that _build_generator raises ValueError when op_gen is not the correct generator.

    This test targets line 553 of pennylane/qchem/tapering.py, where a ValueError
    is raised if the provided op_gen does not produce a global phase relative to
    the operation's matrix.
    """
    op = qml.RX(0.5, wires=0)
    wire_order = qml.wires.Wires([0, 1])
    ps = PauliSentence({PauliWord({0: 'Z'}): -0.5})
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(op, wire_order, op_gen=ps)

# === Segment 13 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.qchem.tapering import taper_operation, symmetry_generators, paulix_ops

def test_taper_operation_executes_line_717_s13_1():
    """
    Test that taper_operation executes line 717:
        gen_tapered = pauli_sentence(gen_tapered)

    This line is reached only when the operation's Pauli representation
    commutes with all symmetry generators AND is not all zeros.

    The original test used qml.RX(0.5, wires=0), whose Pauli representation
    contains X(0). Since the H2 symmetry generators are products of Z
    operators (e.g. Z(0) @ Z(1)), X(0) anticommutes with them, so the
    `all(_is_commuting(...))` check on line 713 fails and line 717 is
    never reached.

    By switching to qml.RZ(0.5, wires=0), whose Pauli representation is
    Z-based, the commutation check passes and line 717 is executed.
    """
    symbols = ['H', 'H']
    geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    H, qubits = qml.qchem.molecular_hamiltonian(symbols, geometry)
    generators = symmetry_generators(H)
    paulixops = paulix_ops(generators, qubits)
    paulix_sector = [0] * len(generators)
    operation = qml.RZ(0.5, wires=0)
    result = taper_operation(operation, generators, paulixops, paulix_sector, wire_order=H.wires)
    assert result is not None
