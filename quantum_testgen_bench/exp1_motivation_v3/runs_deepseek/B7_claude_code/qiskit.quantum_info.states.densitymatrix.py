"""Tests for qiskit.quantum_info.states.densitymatrix."""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators.operator import Operator
from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
from qiskit.quantum_info.operators.channel import SuperOp


def test_init_from_list():
    rho = DensityMatrix([[1, 0], [0, 0]])
    assert np.allclose(rho.data, np.array([[1, 0], [0, 0]], dtype=complex))


def test_init_from_numpy():
    data = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    assert np.allclose(rho.data, data)


def test_init_from_vector():
    rho = DensityMatrix([1, 0])
    assert np.allclose(rho.data, [[1, 0], [0, 0]])


def test_init_from_statevector():
    sv = Statevector([1 / np.sqrt(2), 1 / np.sqrt(2)])
    rho = DensityMatrix(sv)
    assert np.allclose(rho.data, [[0.5, 0.5], [0.5, 0.5]])


def test_init_from_operator():
    op = Operator(np.array([[1, 0], [0, 0]]))
    rho = DensityMatrix(op)
    assert np.allclose(rho.data, op.data)


def test_init_invalid():
    with pytest.raises(QiskitError):
        DensityMatrix("not valid")


def test_init_not_square():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 3)))


def test_init_column_vector():
    # A (n, 1) matrix is reshaped into a 1-D array of length n.
    rho = DensityMatrix(np.array([[1], [0]]))
    assert rho.data.shape == (2,)
    assert np.allclose(rho.data, [1, 0])


def test_init_circuit():
    qc = QuantumCircuit(1)
    qc.x(0)
    rho = DensityMatrix(qc)
    assert np.allclose(rho.data, [[0, 0], [0, 1]])


def test_dims():
    rho = DensityMatrix(np.eye(4) / 2, dims=(2, 2))
    assert rho.dims() == (2, 2)


def test_array():
    rho = DensityMatrix([[1, 0], [0, 0]])
    assert np.allclose(np.array(rho), rho.data)


def test_eq():
    rho1 = DensityMatrix([[1, 0], [0, 0]])
    rho2 = DensityMatrix([[1, 0], [0, 0]])
    assert rho1 == rho2


def test_repr():
    rho = DensityMatrix([[1, 0], [0, 0]])
    assert "DensityMatrix(" in repr(rho)


def test_settings():
    rho = DensityMatrix([[1, 0], [0, 0]])
    assert "data" in rho.settings
    assert "dims" in rho.settings


def test_is_valid_true():
    rho = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
    assert rho.is_valid()


def test_is_valid_false():
    rho = DensityMatrix([[2, 0], [0, 0]])
    assert not rho.is_valid()


def test_to_operator():
    rho = DensityMatrix([[1, 0], [0, 0]])
    op = rho.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, rho.data)


def test_conjugate():
    rho = DensityMatrix([[0.5, 0.5j], [-0.5j, 0.5]])
    conj = rho.conjugate()
    assert np.allclose(conj.data, np.conj(rho.data))


def test_trace():
    rho = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
    assert np.isclose(rho.trace(), 1)


def test_purity_pure():
    rho = DensityMatrix.from_label("0")
    assert np.isclose(rho.purity(), 1)


def test_purity_mixed():
    rho = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(rho.purity(), 0.5)


def test_tensor():
    rho = DensityMatrix.from_label("0").tensor(DensityMatrix.from_label("1"))
    expected = DensityMatrix.from_label("01")
    assert np.allclose(rho.data, expected.data)


def test_expand():
    rho = DensityMatrix.from_label("0").expand(DensityMatrix.from_label("1"))
    expected = DensityMatrix.from_label("10")
    assert np.allclose(rho.data, expected.data)


def test_add():
    rho = DensityMatrix.from_label("0") + DensityMatrix.from_label("1")
    assert np.allclose(rho.data, np.eye(2))


def test_multiply():
    rho = DensityMatrix.from_label("0") * 2
    assert np.allclose(rho.data, [[2, 0], [0, 0]])


def test_multiply_error():
    rho = DensityMatrix.from_label("0")
    with pytest.raises(QiskitError):
        rho._multiply("a")


def test_evolve_operator():
    rho = DensityMatrix.from_label("0")
    rho = rho.evolve(Operator(Pauli("X")))
    assert np.allclose(rho.data, DensityMatrix.from_label("1").data)


def test_evolve_circuit():
    qc = QuantumCircuit(1)
    qc.x(0)
    rho = DensityMatrix.from_label("0").evolve(qc)
    assert np.allclose(rho.data, DensityMatrix.from_label("1").data)


def test_reverse_qargs():
    rho = DensityMatrix.from_label("01")
    rev = rho.reverse_qargs()
    assert rev.dims() == (2, 2)
    assert np.allclose(DensityMatrix(rev.data, dims=(2, 2)).data, DensityMatrix.from_label("10").data)


def test_expectation_value_pauli():
    rho = DensityMatrix.from_label("1")
    assert np.isclose(rho.expectation_value(Pauli("Z")), -1)


def test_expectation_value_sparse():
    rho = DensityMatrix.from_label("1")
    op = SparsePauliOp.from_list([("Z", 1), ("X", 2)])
    assert np.isclose(rho.expectation_value(op), -1)


def test_probabilities():
    rho = DensityMatrix.from_label("+0")
    probs = rho.probabilities()
    assert np.allclose(probs, [0.5, 0, 0.5, 0])


def test_probabilities_qargs():
    rho = DensityMatrix.from_label("+0")
    assert np.allclose(rho.probabilities([1]), [0.5, 0.5])


def test_probabilities_decimals():
    rho = DensityMatrix.from_label("+0")
    probs = rho.probabilities(decimals=2)
    assert probs.dtype.kind == "f"


def test_reset_all():
    rho = DensityMatrix.from_label("1")
    rho = rho.reset()
    assert np.allclose(rho.data, DensityMatrix.from_label("0").data)


def test_reset_subsystem():
    rho = DensityMatrix.from_label("11")
    rho = rho.reset([0])
    assert np.allclose(rho.data, DensityMatrix.from_label("10").data)


def test_from_label():
    for label in ["0", "1", "+", "-", "r", "l"]:
        rho = DensityMatrix.from_label(label)
        assert rho.is_valid()


def test_from_int():
    rho = DensityMatrix.from_int(1, 2)
    assert np.allclose(rho.data, DensityMatrix.from_label("1").data)


def test_from_instruction():
    qc = QuantumCircuit(1)
    qc.h(0)
    rho = DensityMatrix.from_instruction(qc)
    assert np.allclose(rho.data, [[0.5, 0.5], [0.5, 0.5]])


def test_to_dict():
    rho = DensityMatrix.from_label("0")
    d = rho.to_dict()
    assert d["0|0"] == pytest.approx(1)


def test_to_statevector():
    rho = DensityMatrix.from_label("+")
    sv = rho.to_statevector()
    assert isinstance(sv, Statevector)


def test_to_statevector_error():
    rho = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        rho.to_statevector()


def test_partial_transpose():
    rho = DensityMatrix.from_label("00")
    ppt = rho.partial_transpose([0])
    assert np.allclose(ppt.data, rho.data)


def test_draw_repr():
    rho = DensityMatrix.from_label("0")
    out = rho.draw("text")
    assert out is not None


def test_draw_invalid():
    rho = DensityMatrix.from_label("0")
    with pytest.raises(ValueError):
        rho.draw("invalid_output")


# --- Refinement pass: stronger invariants and more edge cases ---


def test_settings_roundtrip():
    rho = DensityMatrix(np.eye(4) / 2, dims=(2, 2))
    rebuilt = DensityMatrix(**rho.settings)
    assert rebuilt == rho


def test_init_from_dims_list():
    rho = DensityMatrix(np.eye(6) / 3, dims=[2, 3])
    assert rho.dims() == (2, 3)


def test_init_from_int_composite_dims():
    rho = DensityMatrix.from_int(3, dims=(3, 3))
    assert rho.data.shape == (9, 9)
    assert np.isclose(rho.data[3, 3], 1)


def test_ndim2_square_and_ndim3_error():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 2, 2)))


def test_operator_dims_preserved():
    rho = DensityMatrix([[1, 0], [0, 0]], dims=(2,))
    op = rho.to_operator()
    assert op.output_dims() == (2,)


def test_conjugate_dims_preserved():
    rho = DensityMatrix(np.eye(4) / 2, dims=(2, 2))
    assert rho.conjugate().dims() == (2, 2)


def test_multiply_returns_copy():
    rho = DensityMatrix.from_label("0")
    rho2 = rho * 3
    assert rho2 is not rho
    assert np.allclose(rho.data, [[1, 0], [0, 0]])


def test_add_returns_copy():
    rho = DensityMatrix.from_label("0")
    rho2 = rho + rho
    assert rho2 is not rho
    assert np.isclose(rho.data[0, 0], 1)


def test_add_incompatible_dims():
    with pytest.raises(QiskitError):
        DensityMatrix(np.eye(2)) + DensityMatrix(np.eye(4))


def test_tensor_shape():
    a = DensityMatrix(np.eye(2) / 2)
    b = DensityMatrix(np.eye(3) / 3, dims=(3,))
    c = a.tensor(b)
    assert c.data.shape == (6, 6)


def test_expand_shape_and_order():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_int(1, 2)
    c = a.expand(b)
    expected = np.kron(b.data, a.data)
    assert np.allclose(c.data, expected)


def test_evolve_operator_qargs():
    rho = DensityMatrix.from_label("00")
    out = rho.evolve(Pauli("X"), qargs=[1])
    assert np.isclose(np.real(out.data[2, 2]), 1)


def test_evolve_non_operator_accepted():
    rho = DensityMatrix.from_label("0")
    out = rho.evolve([[0, 1], [1, 0]])
    assert np.allclose(out.data, DensityMatrix.from_label("1").data)


def test_evolve_superop_reset():
    # Build a reset SuperOp for a single qubit and evolve the state through it.
    from qiskit.quantum_info.operators.scalar_op import ScalarOp

    dims = (2,)
    reset_superop = SuperOp(ScalarOp(dims, coeff=0))
    reset_superop.data[0] = Operator(ScalarOp(dims)).data.ravel()
    rho = DensityMatrix.from_label("11")
    out = rho.evolve(reset_superop, qargs=[0])
    assert np.allclose(out.data, DensityMatrix.from_label("10").data)


def test_expectation_value_identity():
    rho = DensityMatrix.from_label("+")
    assert np.isclose(np.real(rho.expectation_value(Pauli("I"))), 1)


def test_expectation_value_bell_correlations():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = DensityMatrix.from_instruction(qc)
    assert np.isclose(np.real(bell.expectation_value(Pauli("ZZ"))), 1)
    assert np.isclose(np.real(bell.expectation_value(Pauli("XX"))), 1)
    assert np.isclose(np.real(bell.expectation_value(Pauli("YY"))), -1)


def test_expectation_value_sparse_sum():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = DensityMatrix.from_instruction(qc)
    op = SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 1.0)])
    assert np.isclose(np.real(bell.expectation_value(op)), 2)


def test_expectation_value_operator_object():
    rho = DensityMatrix.from_label("1")
    assert np.isclose(np.real(rho.expectation_value(Operator(Pauli("Z")))), -1)


def test_probabilities_permuted():
    rho = DensityMatrix.from_label("+0")
    swapped = rho.probabilities([1, 0])
    assert np.allclose(swapped, [0.5, 0.5, 0, 0])


def test_probabilities_sum_to_one():
    rho = DensityMatrix.from_label("+-")
    assert np.isclose(rho.probabilities().sum(), 1)


def test_draw_latex_source():
    rho = DensityMatrix.from_label("0")
    out = rho.draw("latex_source")
    assert isinstance(out, str)


def test_from_label_invalid():
    with pytest.raises(QiskitError):
        DensityMatrix.from_label("q")


def test_from_int_dims_int():
    rho = DensityMatrix.from_int(2, 4)
    assert rho.data.shape == (4, 4)
    assert np.isclose(rho.data[2, 2], 1)


def test_partial_transpose_entangled():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = DensityMatrix.from_instruction(qc)
    ppt = bell.partial_transpose([0])
    evals = np.linalg.eigvalsh(ppt.data)
    assert np.isclose(evals.min(), -0.5)


def test_to_dict_qutrit():
    mat = np.zeros((9, 9), dtype=complex)
    for idx in (0, 3, 6, 8):
        mat[idx, idx] = 0.25
    rho = DensityMatrix(mat, dims=(3, 3))
    d = rho.to_dict()
    assert set(d.keys()) == {"00|00", "10|10", "20|20", "22|22"}


def test_to_dict_rounding():
    rho = DensityMatrix.from_label("+")
    d = rho.to_dict(decimals=2)
    assert d["0|0"] == pytest.approx(0.5)


def test_reset_subsystem_values():
    # Resetting qubit 1 of |11> leaves qubit 0 in |1> -> |01> (index 1).
    rho = DensityMatrix.from_label("11").reset([1])
    assert np.isclose(np.real(rho.data[1, 1]), 1)


def test_is_valid_atol_rtol():
    rho = DensityMatrix([[1.0 + 1e-3, 0], [0, 0]])
    assert rho.is_valid(atol=1e-2)
    assert not rho.is_valid(atol=1e-6)


def test_to_statevector_pure_superposition():
    rho = DensityMatrix.from_label("+")
    sv = rho.to_statevector()
    assert np.isclose(abs(np.dot(np.conj(sv.data), sv.data)), 1)


def test_to_statevector_non_hermitian():
    rho = DensityMatrix([[1, 1], [0, 0]])
    with pytest.raises(QiskitError):
        rho.to_statevector()


def test_purity_unnormalized_vector():
    # Projector of the vector |v> = 2|0> gives rho = 4|0><0|, a valid (trace-4)
    # matrix whose purity Tr[rho^2] = 16.
    rho = DensityMatrix([2, 0])
    assert np.isclose(rho.purity(), 16)


def test_reverse_qargs_exact():
    a = DensityMatrix.from_label("01")
    rev = a.reverse_qargs()
    assert np.allclose(rev.data, DensityMatrix.from_label("10").data)


def test_reverse_qargs_involution():
    a = DensityMatrix.from_label("+1")
    assert a.reverse_qargs().reverse_qargs() == a


# --- Final refinement pass: instruction evolution, raw inputs, misc branches ---


def test_tensor_with_raw_matrix():
    a = DensityMatrix.from_label("0")
    c = a.tensor([[1, 0], [0, 0]])
    assert isinstance(c, DensityMatrix)
    assert np.allclose(c.data, np.kron(a.data, [[1, 0], [0, 0]]))


def test_expand_with_raw_matrix():
    a = DensityMatrix.from_label("0")
    c = a.expand([[1, 0], [0, 0]])
    assert isinstance(c, DensityMatrix)
    assert c.data.shape == (4, 4)


def test_add_with_raw_matrix():
    a = DensityMatrix.from_label("0")
    c = a + [[0, 0], [0, 1]]
    assert np.allclose(c.data, np.eye(2))


def test_evolve_barrier_noop():
    from qiskit.circuit.barrier import Barrier

    rho = DensityMatrix.from_label("1")
    out = rho.evolve(Barrier(1))
    assert np.allclose(out.data, rho.data)


def test_evolve_reset_instruction():
    from qiskit.circuit.reset import Reset

    rho = DensityMatrix.from_label("1")
    out = rho.evolve(Reset())
    assert np.allclose(out.data, DensityMatrix.from_label("0").data)


def test_evolve_instruction_with_definition():
    # A custom gate without a direct matrix uses its circuit definition.
    qc = QuantumCircuit(1)
    qc.h(0)
    gate = qc.to_gate(label="mygate")
    rho = DensityMatrix.from_label("0")
    out = rho.evolve(gate)
    assert np.allclose(out.data, DensityMatrix.from_label("+").data)


def test_expectation_value_qargs_full():
    rho = DensityMatrix.from_label("01")
    assert np.isclose(np.real(rho.expectation_value(Pauli("Z"), qargs=[0])), -1)
    assert np.isclose(np.real(rho.expectation_value(Pauli("Z"), qargs=[1])), 1)


def test_partial_transpose_multi_subsystem():
    rho = DensityMatrix(np.eye(16) / 16, dims=(2, 2, 2, 2))
    ppt = rho.partial_transpose([0, 1])
    assert ppt.data.shape == (16, 16)


def test_partial_transpose_non_qubit_dims():
    rho = DensityMatrix(np.eye(6) / 6, dims=(2, 3))
    ppt = rho.partial_transpose([1])
    assert ppt.dims() == (2, 3)


def test_from_instruction_instruction_object():
    qc = QuantumCircuit(1)
    qc.x(0)
    instr = qc.to_instruction()
    rho = DensityMatrix.from_instruction(instr)
    assert np.allclose(rho.data, DensityMatrix.from_label("1").data)


def test_from_instruction_matches_init():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    assert DensityMatrix(qc) == DensityMatrix.from_instruction(qc)


def test_eq_negative():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    assert a != b


def test_ipython_display_returns_none(capfd):
    rho = DensityMatrix.from_label("0")
    assert rho._ipython_display_() is None


def test_array_dtype_argument():
    rho = DensityMatrix.from_label("0")
    arr = np.array(rho, dtype=np.complex128)
    assert arr.dtype == np.complex128


def test_array_copy_semantics():
    rho = DensityMatrix.from_label("0")
    arr = np.array(rho, copy=True)
    arr[0, 0] = 5
    assert np.isclose(rho.data[0, 0], 1)


def test_evolve_qargs_from_attribute():
    # qargs fall back to the operator-like object's qargs attribute when None.
    class WrappedOp:
        qargs = [1]

        def __init__(self, mat):
            self._op = Operator(mat)

        def to_operator(self):
            return self._op

    rho = DensityMatrix.from_label("00")
    out = rho.evolve(WrappedOp(Pauli("X")))
    # X applied to qubit 1 of |00> -> |10> (index 2)
    assert np.isclose(np.real(out.data[2, 2]), 1)


def test_expectation_value_pauli_with_y():
    # Exercise the x/y phase path in _expectation_value_pauli.
    rho = DensityMatrix.from_label("r")
    val = rho.expectation_value(Pauli("Y"))
    assert val == pytest.approx(1)
