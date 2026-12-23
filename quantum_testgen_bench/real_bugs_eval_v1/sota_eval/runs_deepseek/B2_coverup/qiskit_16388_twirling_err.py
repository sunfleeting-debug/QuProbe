# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library import CXGate, CZGate, ECRGate, iSwapGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates
from qiskit.exceptions import QiskitError

def _make_circuit():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc

class _MatrixGate(Gate):

    def __init__(self):
        super().__init__('my_gate', 2, [])

    def to_matrix(self):
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

def test_pauli_twirl_2q_gates_default_single_s0_1():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out is not qc
    assert out.num_qubits == qc.num_qubits
    assert out.num_clbits == qc.num_clbits
    assert out.count_ops().get('measure', 0) == 2

def test_pauli_twirl_2q_gates_default_num_twirls_s0_2():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    assert isinstance(out, list)
    assert len(out) == 3
    for circ in out:
        assert isinstance(circ, QuantumCircuit)
        assert circ is not qc
        assert circ.num_qubits == qc.num_qubits
        assert circ.num_clbits == qc.num_clbits

def test_pauli_twirl_2q_gates_str_gate_s0_3():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=1)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_str_gate_invalid_s0_4():
    qc = _make_circuit()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate')

def test_pauli_twirl_2q_gates_list_of_str_s0_5():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'cz'], seed=2)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_of_str_invalid_s0_6():
    qc = _make_circuit()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'])

def test_pauli_twirl_2q_gates_list_of_std_gate_objects_s0_7():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()], seed=3)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_of_custom_gate_objects_s0_8():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[_MatrixGate()], seed=4)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_mixed_s0_9():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=['cx', _MatrixGate()], seed=5)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_std_gate_object_s0_10():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=CXGate(), seed=6)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_custom_gate_object_s0_11():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=_MatrixGate(), seed=7)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_std_gate_object_ecr_s0_12():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=ECRGate(), seed=8)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_std_gate_object_iswap_s0_13():
    qc = _make_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=iSwapGate(), seed=9)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_metadata_preserved_s0_14():
    qc = _make_circuit()
    qc.metadata = {'foo': 'bar'}
    out = pauli_twirl_2q_gates(qc, seed=10)
    assert out.metadata == {'foo': 'bar'}
    out_list = pauli_twirl_2q_gates(qc, seed=10, num_twirls=2)
    for circ in out_list:
        assert circ.metadata == {'foo': 'bar'}

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library import CXGate, CZGate, ECRGate, iSwapGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates
from qiskit.exceptions import QiskitError

def _make_circuit_s1():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc

class _MatrixGate_s1(Gate):

    def __init__(self):
        super().__init__('my_gate', 2, [])

    def to_matrix(self):
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

class _NonStandardGate(Gate):
    """Gate whose _standard_gate is set but is not in NAME_TO_CLASS.values()."""

    def __init__(self):
        super().__init__('non_standard', 2, [])
        self._standard_gate = 'not_a_standard_gate'

    def to_matrix(self):
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

def test_pauli_twirl_2q_gates_default_single_s1_1():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out is not qc
    assert out.num_qubits == qc.num_qubits
    assert out.num_clbits == qc.num_clbits
    assert out.count_ops().get('measure', 0) == 2

def test_pauli_twirl_2q_gates_default_num_twirls_s1_2():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    assert isinstance(out, list)
    assert len(out) == 3
    for circ in out:
        assert isinstance(circ, QuantumCircuit)
        assert circ is not qc
        assert circ.num_qubits == qc.num_qubits
        assert circ.num_clbits == qc.num_clbits

def test_pauli_twirl_2q_gates_str_gate_s1_3():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=1)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_str_gate_invalid_s1_4():
    qc = _make_circuit_s1()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate')

def test_pauli_twirl_2q_gates_list_of_str_s1_5():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'cz'], seed=2)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_of_str_invalid_s1_6():
    qc = _make_circuit_s1()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'])

def test_pauli_twirl_2q_gates_list_of_std_gate_objects_s1_7():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()], seed=3)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_of_custom_gate_objects_s1_8():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[_MatrixGate_s1()], seed=4)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_mixed_s1_9():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=['cx', _MatrixGate_s1()], seed=5)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_list_non_standard_standard_gate_s1_10():
    """Covers the list branch where _standard_gate is set but not a known standard gate."""
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[_NonStandardGate()], seed=11)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_std_gate_object_s1_11():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=CXGate(), seed=6)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_custom_gate_object_s1_12():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=_MatrixGate_s1(), seed=7)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_non_standard_standard_gate_s1_13():
    """Covers the single-gate branch where _standard_gate is set but not a known standard gate."""
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=_NonStandardGate(), seed=12)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_std_gate_object_ecr_s1_14():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=ECRGate(), seed=8)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_single_std_gate_object_iswap_s1_15():
    qc = _make_circuit_s1()
    out = pauli_twirl_2q_gates(qc, twirling_gate=iSwapGate(), seed=9)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_metadata_preserved_s1_16():
    qc = _make_circuit_s1()
    qc.metadata = {'foo': 'bar'}
    out = pauli_twirl_2q_gates(qc, seed=10)
    assert out.metadata == {'foo': 'bar'}
    out_list = pauli_twirl_2q_gates(qc, seed=10, num_twirls=2)
    for circ in out_list:
        assert circ.metadata == {'foo': 'bar'}

# === Segment 2 ===
"""Tests for the twirling module."""
import importlib
import sys
import typing
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.twirling import pauli_twirl_2q_gates

def test_type_checking_branch_executes_s2_1(monkeypatch):
    """Execute the ``if typing.TYPE_CHECKING:`` branch (line 25) and the
    ``24 -> 28`` branch by reloading the module with TYPE_CHECKING forced True.
    """
    import qiskit.circuit.twirling as twirling_mod
    monkeypatch.setattr(typing, 'TYPE_CHECKING', True)
    reloaded = importlib.reload(twirling_mod)
    assert hasattr(reloaded, 'pauli_twirl_2q_gates')
    assert hasattr(reloaded, 'NAME_TO_CLASS')
    assert set(reloaded.NAME_TO_CLASS) == {'cx', 'ecr', 'cz', 'iswap'}
    monkeypatch.setattr(typing, 'TYPE_CHECKING', False)
    importlib.reload(twirling_mod)

def test_type_checking_branch_executes_via_sys_modules_s2_2(monkeypatch):
    """Alternative execution of the TYPE_CHECKING branch using a fresh import
    with TYPE_CHECKING patched, ensuring line 25 and branch 24->28 are covered.
    """
    import qiskit.circuit.twirling as twirling_mod
    monkeypatch.setattr(typing, 'TYPE_CHECKING', True)
    monkeypatch.delitem(sys.modules, 'qiskit.circuit.twirling', raising=False)
    fresh = importlib.import_module('qiskit.circuit.twirling')
    assert fresh is not twirling_mod
    assert hasattr(fresh, 'pauli_twirl_2q_gates')
    assert hasattr(fresh, 'NAME_TO_CLASS')
    monkeypatch.setattr(typing, 'TYPE_CHECKING', False)
    monkeypatch.setitem(sys.modules, 'qiskit.circuit.twirling', twirling_mod)

def test_pauli_twirl_2q_gates_basic_s2_3():
    """Sanity check that the public function still works after module reloads."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    twirled = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(twirled, QuantumCircuit)
    assert twirled.num_qubits == 2
