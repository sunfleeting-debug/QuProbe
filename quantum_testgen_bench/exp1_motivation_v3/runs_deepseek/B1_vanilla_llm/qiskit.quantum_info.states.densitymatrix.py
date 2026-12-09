import numpy as np
import pytest

from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators.operator import Operator
from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.scalar_op import ScalarOp
from qiskit.circuit import QuantumCircuit, Instruction
from qiskit.circuit.library import HGate, XGate, CXGate, Reset
from qiskit.exceptions import QiskitError


def _x_instruction():
    """Return an Instruction that applies an X gate."""
    qc = QuantumCircuit(1, name="x_inst")
    qc.x(0)
    return qc.to_instruction()


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_init_from_ndarray():
    data = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(data)
    assert np.allclose(dm.data, data)
    assert dm.dims() == (2,)


def test_init_from_list():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_init_from_statevector_1d():
    sv = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(sv)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_init_from_column_vector():
    # A column vector is reshaped to 1D (not converted to outer product)
    col = np.array([[1], [0]], dtype=complex)
    dm = DensityMatrix(col)
    assert np.allclose(dm.data, np.array([1, 0], dtype=complex))


def test_init_from_statevector_object():
    sv = Statevector([1, 0])
    dm = DensityMatrix(sv)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_init_from_operator():
    op = Operator(np.eye(2))
    dm = DensityMatrix(op)
    assert np.allclose(dm.data, np.eye(2))


def test_init_from_quantum_circuit():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix(qc)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_init_from_instruction():
    inst = _x_instruction()
    dm = DensityMatrix(inst)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_init_invalid_raises():
    with pytest.raises(QiskitError):
        DensityMatrix("not a valid input")


def test_init_non_square_raises():
    with pytest.raises(QiskitError):
        DensityMatrix(np.array([[1, 0, 0], [0, 1, 0]], dtype=complex))


def test_init_with_dims():
    dm = DensityMatrix(np.eye(4) / 2, dims=(2, 2))
    assert dm.dims() == (2, 2)


# ---------------------------------------------------------------------------
# Basic properties
# ---------------------------------------------------------------------------

def test_data_property():
    data = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(data)
    assert dm.data is dm._data


def test_array():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm)
    assert np.allclose(arr, dm.data)


def test_array_dtype():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm, dtype=complex)
    assert arr.dtype == complex


def test_eq():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2


def test_eq_different():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert dm1 != dm2


def test_repr():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    r = repr(dm)
    assert r.startswith("DensityMatrix(")
    assert "dims=" in r


def test_settings():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    settings = dm.settings
    assert "data" in settings
    assert "dims" in settings
    assert settings["dims"] == (2,)


# ---------------------------------------------------------------------------
# is_valid
# ---------------------------------------------------------------------------

def test_is_valid_true():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid()


def test_is_valid_false_trace():
    dm = DensityMatrix(np.array([[2, 0], [0, 0]], dtype=complex))
    assert not dm.is_valid()


def test_is_valid_false_not_psd():
    dm = DensityMatrix(np.array([[1, 0], [0, -1]], dtype=complex))
    assert not dm.is_valid()


def test_is_valid_false_not_hermitian():
    dm = DensityMatrix(np.array([[1, 1j], [0, 0]], dtype=complex))
    assert not dm.is_valid()


# ---------------------------------------------------------------------------
# to_operator
# ---------------------------------------------------------------------------

def test_to_operator():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)


# ---------------------------------------------------------------------------
# conjugate
# ---------------------------------------------------------------------------

def test_conjugate():
    data = np.array([[1, 1j], [-1j, 0]], dtype=complex)
    dm = DensityMatrix(data)
    conj = dm.conjugate()
    assert np.allclose(conj.data, np.conj(data))


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------

def test_trace():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.trace(), 1)


def test_trace_2qubit():
    dm = DensityMatrix(np.eye(4) / 4)
    assert np.isclose(dm.trace(), 1)


# ---------------------------------------------------------------------------
# purity
# ---------------------------------------------------------------------------

def test_purity_pure():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.purity(), 1)


def test_purity_mixed():
    dm = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm.purity(), 0.5)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------

def test_tensor():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1.tensor(dm2)
    expected = np.kron(dm1.data, dm2.data)
    assert np.allclose(result.data, expected)
    assert result.dims() == (2, 2)


def test_tensor_with_non_densitymatrix():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm1.tensor(np.array([[0, 0], [0, 1]], dtype=complex))
    assert result.dims() == (2, 2)


def test_expand():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1.expand(dm2)
    expected = np.kron(dm2.data, dm1.data)
    assert np.allclose(result.data, expected)
    assert result.dims() == (2, 2)


def test_expand_with_non_densitymatrix():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm1.expand(np.array([[0, 0], [0, 1]], dtype=complex))
    assert result.dims() == (2, 2)


# ---------------------------------------------------------------------------
# _add / _multiply
# ---------------------------------------------------------------------------

def test_add():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1._add(dm2)
    assert np.allclose(result.data, np.eye(2))


def test_add_with_non_densitymatrix():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm1._add(np.array([[0, 0], [0, 1]], dtype=complex))
    assert np.allclose(result.data, np.eye(2))


def test_multiply():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm._multiply(2)
    assert np.allclose(result.data, 2 * dm.data)


def test_multiply_non_number_raises():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm._multiply("not a number")


# ---------------------------------------------------------------------------
# evolve
# ---------------------------------------------------------------------------

def test_evolve_operator():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(XGate())
    result = dm.evolve(op)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_evolve_operator_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    op = Operator(XGate())
    result = dm.evolve(op, qargs=[0])
    assert result.dims() == (2, 2)


def test_evolve_quantum_circuit():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    qc = QuantumCircuit(1)
    qc.x(0)
    result = dm.evolve(qc)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_evolve_instruction():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    inst = _x_instruction()
    result = dm.evolve(inst)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_evolve_quantum_channel():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    chan = SuperOp(ScalarOp(2, coeff=1))
    result = dm.evolve(chan)
    assert np.allclose(result.data, dm.data)


def test_evolve_non_operator():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.evolve(np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


# ---------------------------------------------------------------------------
# reverse_qargs
# ---------------------------------------------------------------------------

def test_reverse_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = dm.reverse_qargs()
    assert result.dims() == (2, 2)
    assert np.allclose(result.data, dm.data)


def test_reverse_qargs_non_symmetric():
    data = np.zeros((4, 4), dtype=complex)
    data[0, 0] = 1
    dm = DensityMatrix(data, dims=(2, 2))
    result = dm.reverse_qargs()
    assert result.dims() == (2, 2)


# ---------------------------------------------------------------------------
# expectation_value
# ---------------------------------------------------------------------------

def test_expectation_value_pauli():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("Z")
    assert np.isclose(dm.expectation_value(pauli), 1)


def test_expectation_value_pauli_x():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("X")
    assert np.isclose(dm.expectation_value(pauli), 0)


def test_expectation_value_pauli_identity():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("I")
    assert np.isclose(dm.expectation_value(pauli), 1)


def test_expectation_value_sparse_pauli_op():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    spo = SparsePauliOp(["Z", "X"], coeffs=[1.0, 0.0])
    assert np.isclose(dm.expectation_value(spo), 1)


def test_expectation_value_operator():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    assert np.isclose(dm.expectation_value(op), 1)


def test_expectation_value_non_operator():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.expectation_value(np.array([[1, 0], [0, -1]], dtype=complex))
    assert np.isclose(result, 1)


def test_expectation_value_pauli_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    pauli = Pauli("Z")
    result = dm.expectation_value(pauli, qargs=[0])
    assert np.isclose(result, 0)


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------

def test_probabilities():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    probs = dm.probabilities()
    assert np.allclose(probs, [1, 0])


def test_probabilities_superposition():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    probs = dm.probabilities()
    assert np.allclose(probs, [0.5, 0.5])


def test_probabilities_decimals():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    probs = dm.probabilities(decimals=1)
    assert np.allclose(probs, [0.5, 0.5])


def test_probabilities_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    probs = dm.probabilities(qargs=[0])
    assert len(probs) == 2


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------

def test_reset():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm.reset()
    assert np.allclose(result.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_reset_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = dm.reset(qargs=[0])
    assert result.dims() == (2, 2)


# ---------------------------------------------------------------------------
# from_label
# ---------------------------------------------------------------------------

def test_from_label_zero():
    dm = DensityMatrix.from_label("0")
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_from_label_one():
    dm = DensityMatrix.from_label("1")
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_from_label_plus():
    dm = DensityMatrix.from_label("+")
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert np.allclose(dm.data, expected)


def test_from_label_multi():
    dm = DensityMatrix.from_label("01")
    assert dm.dims() == (2, 2)


# ---------------------------------------------------------------------------
# from_int
# ---------------------------------------------------------------------------

def test_from_int():
    dm = DensityMatrix.from_int(0, 2)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_from_int_one():
    dm = DensityMatrix.from_int(1, 2)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_from_int_dims_tuple():
    dm = DensityMatrix.from_int(0, (2, 2))
    assert dm.dims() == (2, 2)
    assert np.allclose(dm.data[0, 0], 1)


# ---------------------------------------------------------------------------
# from_instruction
# ---------------------------------------------------------------------------

def test_from_instruction():
    inst = _x_instruction()
    dm = DensityMatrix.from_instruction(inst)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_from_instruction_quantum_circuit():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------

def test_to_dict():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    d = dm.to_dict()
    assert isinstance(d, dict)
    assert "0|0" in d


def test_to_dict_decimals():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    d = dm.to_dict(decimals=1)
    assert isinstance(d, dict)


# ---------------------------------------------------------------------------
# to_statevector
# ---------------------------------------------------------------------------

def test_to_statevector_pure():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(np.abs(sv.data), [1, 0])


def test_to_statevector_mixed_raises():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector()


def test_to_statevector_non_hermitian_raises():
    dm = DensityMatrix(np.array([[1, 1j], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm.to_statevector()


# ---------------------------------------------------------------------------
# partial_transpose
# ---------------------------------------------------------------------------

def test_partial_transpose():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = dm.partial_transpose([0])
    assert result.dims() == (2, 2)
    assert np.allclose(result.data, dm.data)


def test_partial_transpose_bell():
    bell = np.zeros((4, 4), dtype=complex)
    bell[0, 0] = 0.5
    bell[0, 3] = 0.5
    bell[3, 0] = 0.5
    bell[3, 3] = 0.5
    dm = DensityMatrix(bell, dims=(2, 2))
    result = dm.partial_transpose([0])
    assert result.dims() == (2, 2)


# ---------------------------------------------------------------------------
# _append_instruction
# ---------------------------------------------------------------------------

def test_append_instruction_reset():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    dm._append_instruction(Reset())
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_append_instruction_barrier():
    from qiskit.circuit.barrier import Barrier
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm._append_instruction(Barrier(1))
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_append_instruction_definition():
    inst = _x_instruction()
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm._append_instruction(inst)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))


# ---------------------------------------------------------------------------
# _evolve_instruction
# ---------------------------------------------------------------------------

def test_evolve_instruction():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    inst = _x_instruction()
    result = dm._evolve_instruction(inst)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_evolve_instruction_quantum_circuit():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    qc = QuantumCircuit(1)
    qc.x(0)
    result = dm._evolve_instruction(qc)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


# ---------------------------------------------------------------------------
# _evolve_operator
# ---------------------------------------------------------------------------

def test_evolve_operator_no_qargs():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(XGate())
    result = dm._evolve_operator(op)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))


def test_evolve_operator_with_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    op = Operator(XGate())
    result = dm._evolve_operator(op, qargs=[0])
    assert result.dims() == (2, 2)


# ---------------------------------------------------------------------------
# _expectation_value_pauli
# ---------------------------------------------------------------------------

def test_expectation_value_pauli_z():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("Z")
    assert np.isclose(dm._expectation_value_pauli(pauli), 1)


def test_expectation_value_pauli_x():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("X")
    assert np.isclose(dm._expectation_value_pauli(pauli), 0)


def test_expectation_value_pauli_y():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("Y")
    assert np.isclose(dm._expectation_value_pauli(pauli), 0)


def test_expectation_value_pauli_identity():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli("I")
    assert np.isclose(dm._expectation_value_pauli(pauli), 1)


def test_expectation_value_pauli_qargs():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    pauli = Pauli("Z")
    result = dm._expectation_value_pauli(pauli, qargs=[0])
    assert np.isclose(result, 0)


# ---------------------------------------------------------------------------
# draw
# ---------------------------------------------------------------------------

def test_draw_text():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = dm.draw("text")
    # The text drawer returns a list of strings
    assert isinstance(out, (str, list))


# ---------------------------------------------------------------------------
# __array__ with copy
# ---------------------------------------------------------------------------

def test_array_copy():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm, copy=True)
    assert np.allclose(arr, dm.data)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

def test_bell_state():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix(qc)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 0.5
    expected[0, 3] = 0.5
    expected[3, 0] = 0.5
    expected[3, 3] = 0.5
    assert np.allclose(dm.data, expected)
    assert dm.is_valid()
    assert np.isclose(dm.purity(), 1)


def test_evolve_hadamard():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(HGate())
    result = dm.evolve(op)
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert np.allclose(result.data, expected)


def test_tensor_then_evolve():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    combined = dm1.tensor(dm2)
    assert combined.dims() == (2, 2)
    op = Operator(CXGate())
    result = combined.evolve(op)
    assert result.dims() == (2, 2)


def test_partial_trace_via_probabilities():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    probs = dm.probabilities(qargs=[0])
    assert np.allclose(probs, [0.5, 0.5])


def test_from_int_to_dict():
    dm = DensityMatrix.from_int(0, 2)
    d = dm.to_dict()
    assert d["0|0"] == 1.0


def test_reset_full():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    result = dm.reset()
    assert np.allclose(result.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_conjugate_then_trace():
    data = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    dm = DensityMatrix(data)
    conj = dm.conjugate()
    assert np.isclose(conj.trace(), 1)


def test_multiply_then_trace():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm._multiply(0.5)
    assert np.isclose(result.trace(), 0.5)


def test_add_then_trace():
    dm1 = DensityMatrix(np.array([[0.5, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 0.5]], dtype=complex))
    result = dm1._add(dm2)
    assert np.isclose(result.trace(), 1)