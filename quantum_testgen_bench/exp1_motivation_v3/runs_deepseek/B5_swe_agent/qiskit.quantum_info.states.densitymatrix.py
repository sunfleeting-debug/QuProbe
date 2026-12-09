"""Deterministic pytest suite for qiskit.quantum_info.states.densitymatrix."""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate, CXGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators.operator import Operator
from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.scalar_op import ScalarOp


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def test_init_from_list():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert dm.data.dtype == complex
    assert np.allclose(dm.data, [[1, 0], [0, 0]])


def test_init_from_numpy():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]]))
    assert np.allclose(dm.data, [[0.5, 0.5], [0.5, 0.5]])


def test_init_from_statevector_vector():
    dm = DensityMatrix([1, 0])
    assert np.allclose(dm.data, [[1, 0], [0, 0]])


def test_init_from_column_vector():
    # A column vector is reshaped to 1D (not converted to a projector).
    dm = DensityMatrix(np.array([[1], [0]]))
    assert dm.data.shape == (2,)
    assert np.allclose(dm.data, [1, 0])


def test_init_from_statevector_object():
    sv = Statevector([1, 0])
    dm = DensityMatrix(sv)
    assert np.allclose(dm.data, [[1, 0], [0, 0]])


def test_init_from_operator():
    op = Operator(np.eye(2))
    dm = DensityMatrix(op)
    assert np.allclose(dm.data, np.eye(2))


def test_init_from_circuit():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix(qc)
    assert np.allclose(dm.data, [[0, 0], [0, 1]])


def test_init_from_instruction():
    dm = DensityMatrix(XGate())
    assert np.allclose(dm.data, [[0, 0], [0, 1]])


def test_init_invalid_data():
    with pytest.raises(QiskitError):
        DensityMatrix("not a matrix")


def test_init_non_square():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 3)))


def test_init_dims_int():
    # dims=4 with a 4x4 matrix: OpShape.auto detects qubit dims (2, 2).
    dm = DensityMatrix(np.eye(4) / 4, dims=4)
    assert dm.dims() == (2, 2)


def test_init_dims_tuple():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert dm.dims() == (2, 2)


# ---------------------------------------------------------------------------
# Basic properties
# ---------------------------------------------------------------------------
def test_data_property():
    dm = DensityMatrix.from_label("0")
    assert dm.data is dm._data


def test_settings():
    dm = DensityMatrix.from_label("0")
    s = dm.settings
    assert set(s.keys()) == {"data", "dims"}
    assert s["dims"] == (2,)


def test_array():
    dm = DensityMatrix.from_label("0")
    arr = np.array(dm)
    assert np.allclose(arr, dm.data)


def test_array_dtype():
    dm = DensityMatrix.from_label("0")
    with pytest.warns(np.exceptions.ComplexWarning):
        arr = np.array(dm, dtype=float)
    assert arr.dtype == float


def test_repr():
    dm = DensityMatrix.from_label("0")
    r = repr(dm)
    assert r.startswith("DensityMatrix(")
    assert "dims=(2,)" in r


def test_eq():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("0")
    assert a == b
    c = DensityMatrix.from_label("1")
    assert a != c


def test_eq_non_densitymatrix():
    a = DensityMatrix.from_label("0")
    assert a != "foo"


# ---------------------------------------------------------------------------
# trace / purity / validity
# ---------------------------------------------------------------------------
def test_trace():
    dm = DensityMatrix.from_label("0")
    assert np.isclose(dm.trace(), 1)


def test_purity_pure():
    dm = DensityMatrix.from_label("0")
    assert np.isclose(dm.purity(), 1)


def test_purity_mixed():
    dm = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm.purity(), 0.5)


def test_is_valid_true():
    dm = DensityMatrix.from_label("0")
    assert dm.is_valid()


def test_is_valid_bad_trace():
    dm = DensityMatrix(np.eye(2))
    assert not dm.is_valid()


def test_is_valid_non_hermitian():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]]))
    assert not dm.is_valid()


def test_is_valid_not_psd():
    dm = DensityMatrix(np.array([[1.5, 0], [0, -0.5]]))
    assert not dm.is_valid()


# ---------------------------------------------------------------------------
# to_operator / conjugate
# ---------------------------------------------------------------------------
def test_to_operator():
    dm = DensityMatrix.from_label("0")
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)


def test_conjugate():
    dm = DensityMatrix(np.array([[1, 1j], [-1j, 0]]))
    conj = dm.conjugate()
    assert np.allclose(conj.data, np.conj(dm.data))
    assert conj.dims() == dm.dims()


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------
def test_tensor():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    t = a.tensor(b)
    assert t.dims() == (2, 2)
    assert np.allclose(t.data, np.kron(a.data, b.data))


def test_tensor_non_dm():
    a = DensityMatrix.from_label("0")
    t = a.tensor([0, 1])
    assert t.dims() == (2, 2)


def test_expand():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    e = a.expand(b)
    assert np.allclose(e.data, np.kron(b.data, a.data))


def test_expand_non_dm():
    a = DensityMatrix.from_label("0")
    e = a.expand([0, 1])
    assert e.dims() == (2, 2)


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------
def test_add():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    s = a + b
    assert np.allclose(s.data, a.data + b.data)


def test_add_non_dm():
    a = DensityMatrix.from_label("0")
    s = a + [0, 1]
    assert np.allclose(s.data, a.data + DensityMatrix([0, 1]).data)


def test_multiply():
    a = DensityMatrix.from_label("0")
    m = a * 2
    assert np.allclose(m.data, 2 * a.data)


def test_multiply_invalid():
    a = DensityMatrix.from_label("0")
    with pytest.raises(QiskitError):
        a._multiply("x")


# ---------------------------------------------------------------------------
# evolve
# ---------------------------------------------------------------------------
def test_evolve_operator():
    dm = DensityMatrix.from_label("0")
    x = Operator(XGate())
    out = dm.evolve(x)
    assert np.allclose(out.data, [[0, 0], [0, 1]])


def test_evolve_circuit():
    dm = DensityMatrix.from_label("0")
    qc = QuantumCircuit(1)
    qc.x(0)
    out = dm.evolve(qc)
    assert np.allclose(out.data, [[0, 0], [0, 1]])


def test_evolve_instruction():
    dm = DensityMatrix.from_label("0")
    out = dm.evolve(XGate())
    assert np.allclose(out.data, [[0, 0], [0, 1]])


def test_evolve_qargs():
    dm = DensityMatrix.from_label("00")
    out = dm.evolve(XGate(), qargs=[0])
    assert np.allclose(out.data, DensityMatrix.from_label("01").data)


def test_evolve_channel():
    dm = DensityMatrix.from_label("0")
    chan = SuperOp(ScalarOp(2, coeff=1))
    out = dm.evolve(chan)
    assert np.allclose(out.data, dm.data)


# ---------------------------------------------------------------------------
# reverse_qargs
# ---------------------------------------------------------------------------
def test_reverse_qargs():
    dm = DensityMatrix.from_label("01")
    rev = dm.reverse_qargs()
    assert np.allclose(rev.data, DensityMatrix.from_label("10").data)


def test_reverse_qargs_dims():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    rev = dm.reverse_qargs()
    assert rev.dims() == (2, 2)


# ---------------------------------------------------------------------------
# expectation_value
# ---------------------------------------------------------------------------
def test_expectation_pauli_z():
    dm = DensityMatrix.from_label("0")
    assert np.isclose(dm.expectation_value(Pauli("Z")), 1)


def test_expectation_pauli_x():
    dm = DensityMatrix.from_label("+")
    assert np.isclose(dm.expectation_value(Pauli("X")), 1)


def test_expectation_pauli_identity():
    dm = DensityMatrix.from_label("0")
    assert np.isclose(dm.expectation_value(Pauli("I")), 1)


def test_expectation_pauli_y():
    dm = DensityMatrix.from_label("r")
    assert np.isclose(dm.expectation_value(Pauli("Y")), 1)


def test_expectation_sparse_pauli():
    dm = DensityMatrix.from_label("0")
    spo = SparsePauliOp(["Z", "I"], coeffs=[1.0, 2.0])
    assert np.isclose(dm.expectation_value(spo), 3.0)


def test_expectation_operator():
    dm = DensityMatrix.from_label("0")
    op = Operator(np.array([[1, 0], [0, -1]]))
    assert np.isclose(dm.expectation_value(op), 1)


def test_expectation_qargs():
    dm = DensityMatrix.from_label("00")
    assert np.isclose(dm.expectation_value(Pauli("Z"), qargs=[1]), 1)


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------
def test_probabilities_all():
    dm = DensityMatrix.from_label("+0")
    assert np.allclose(dm.probabilities(), [0.5, 0, 0.5, 0])


def test_probabilities_qargs():
    dm = DensityMatrix.from_label("+0")
    assert np.allclose(dm.probabilities([0]), [1, 0])
    assert np.allclose(dm.probabilities([1]), [0.5, 0.5])


def test_probabilities_decimals():
    dm = DensityMatrix.from_label("+0")
    p = dm.probabilities(decimals=1)
    assert np.allclose(p, [0.5, 0, 0.5, 0])


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------
def test_reset_all():
    dm = DensityMatrix.from_label("11")
    r = dm.reset()
    assert np.allclose(r.data, DensityMatrix.from_label("00").data)


def test_reset_qargs():
    dm = DensityMatrix.from_label("11")
    r = dm.reset([0])
    assert np.allclose(r.data, DensityMatrix.from_label("10").data)


# ---------------------------------------------------------------------------
# from_label / from_int
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label", ["0", "1", "+", "-", "r", "l"])
def test_from_label_single(label):
    dm = DensityMatrix.from_label(label)
    assert dm.is_valid()
    assert np.isclose(dm.trace(), 1)


def test_from_label_multi():
    dm = DensityMatrix.from_label("01")
    assert dm.dims() == (2, 2)


def test_from_label_invalid():
    with pytest.raises(QiskitError):
        DensityMatrix.from_label("q")


def test_from_int():
    dm = DensityMatrix.from_int(2, 4)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1
    assert np.allclose(dm.data, expected)


def test_from_int_dims_tuple():
    dm = DensityMatrix.from_int(1, (2, 2))
    assert dm.dims() == (2, 2)


# ---------------------------------------------------------------------------
# from_instruction
# ---------------------------------------------------------------------------
def test_from_instruction_gate():
    dm = DensityMatrix.from_instruction(XGate())
    assert np.allclose(dm.data, [[0, 0], [0, 1]])


def test_from_instruction_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    assert dm.is_valid()
    assert np.isclose(dm.purity(), 1)


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------
def test_to_dict():
    dm = DensityMatrix.from_label("0")
    d = dm.to_dict()
    assert d["0|0"] == pytest.approx(1)


def test_to_dict_decimals():
    dm = DensityMatrix.from_label("+")
    d = dm.to_dict(decimals=2)
    assert d["0|0"] == pytest.approx(0.5)


def test_to_dict_qutrit():
    mat = np.zeros((9, 9))
    mat[0, 0] = 0.25
    mat[3, 3] = 0.25
    mat[6, 6] = 0.25
    mat[-1, -1] = 0.25
    dm = DensityMatrix(mat, dims=(3, 3))
    d = dm.to_dict()
    assert d["00|00"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# to_statevector
# ---------------------------------------------------------------------------
def test_to_statevector_pure():
    dm = DensityMatrix.from_label("0")
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(sv.data, [1, 0])


def test_to_statevector_not_pure():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector()


def test_to_statevector_non_hermitian():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]]))
    with pytest.raises(QiskitError):
        dm.to_statevector()


# ---------------------------------------------------------------------------
# partial_transpose
# ---------------------------------------------------------------------------
def test_partial_transpose():
    dm = DensityMatrix.from_label("00")
    pt = dm.partial_transpose([0])
    assert np.allclose(pt.data, dm.data)


def test_partial_transpose_bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    pt = dm.partial_transpose([0])
    # Bell state partial transpose has eigenvalue -0.5
    evals = np.linalg.eigvalsh(pt.data)
    assert np.isclose(min(evals), -0.5)


# ---------------------------------------------------------------------------
# draw
# ---------------------------------------------------------------------------
def test_draw_repr():
    dm = DensityMatrix.from_label("0")
    out = dm.draw("repr")
    assert isinstance(out, str)


def test_draw_text():
    dm = DensityMatrix.from_label("0")
    out = dm.draw("text")
    assert out is not None


def test_draw_invalid():
    dm = DensityMatrix.from_label("0")
    with pytest.raises(ValueError):
        dm.draw("invalid_output")


# ---------------------------------------------------------------------------
# Additional edge cases and invariants
# ---------------------------------------------------------------------------
def test_add_dims_mismatch():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("00")
    with pytest.raises(QiskitError):
        a + b


def test_evolve_operator_qargs():
    dm = DensityMatrix.from_label("00")
    out = dm.evolve(Operator(Pauli("X")), qargs=[1])
    # qargs=[1] flips the second qubit -> |10> (index 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1
    assert np.allclose(out.data, expected)


def test_evolve_non_operator_data():
    dm = DensityMatrix.from_label("0")
    out = dm.evolve(np.array([[0, 1], [1, 0]]))
    assert np.allclose(out.data, [[0, 0], [0, 1]])


def test_expectation_pauli_qargs_two_qubit():
    dm = DensityMatrix.from_label("00")
    assert np.isclose(dm.expectation_value(Pauli("ZZ")), 1)
    assert np.isclose(dm.expectation_value(Pauli("ZI")), 1)


def test_expectation_pauli_phase():
    # Pauli with phase 1 -> factor (-1j)**1 = -1j
    dm = DensityMatrix.from_label("0")
    p = Pauli("Z")
    p.phase = 1
    assert np.isclose(dm.expectation_value(p), -1j)


def test_probabilities_permuted_qargs():
    rho = DensityMatrix.from_label("+0")
    assert np.allclose(rho.probabilities([1, 0]), [0.5, 0.5, 0, 0])


def test_probabilities_sum_to_one():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    assert np.isclose(np.sum(dm.probabilities()), 1)


def test_to_dict_large_dims():
    mat = np.zeros((20, 20))
    mat[0, 0] = 0.5
    mat[-1, -1] = 0.5
    rho = DensityMatrix(mat, dims=(2, 10))
    d = rho.to_dict()
    assert d["00|00"] == pytest.approx(0.5)
    assert d["91|91"] == pytest.approx(0.5)


def test_tensor_dims_ordering():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    t = a.tensor(b)
    # tensor: self (x) other -> |01>
    assert np.allclose(t.data, DensityMatrix.from_label("01").data)


def test_expand_dims_ordering():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    e = a.expand(b)
    # expand: other (x) self -> |10>
    assert np.allclose(e.data, DensityMatrix.from_label("10").data)


def test_reverse_qargs_involution():
    dm = DensityMatrix.from_label("01")
    assert dm.reverse_qargs().reverse_qargs() == dm


def test_reverse_qargs_three_qubits():
    dm = DensityMatrix.from_label("001")
    rev = dm.reverse_qargs()
    assert np.allclose(rev.data, DensityMatrix.from_label("100").data)


def test_partial_transpose_involution():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    pt = dm.partial_transpose([0])
    pt2 = pt.partial_transpose([0])
    assert np.allclose(pt2.data, dm.data)


def test_partial_transpose_preserves_trace():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    pt = dm.partial_transpose([1])
    assert np.isclose(pt.trace(), dm.trace())


def test_conjugate_involution():
    dm = DensityMatrix(np.array([[1, 1j], [-1j, 0]]))
    assert dm.conjugate().conjugate() == dm


def test_purity_after_unitary_evolution():
    dm = DensityMatrix.from_label("0")
    out = dm.evolve(Operator(HGate()))
    assert np.isclose(out.purity(), 1)


def test_is_valid_after_evolution():
    dm = DensityMatrix.from_label("0")
    out = dm.evolve(Operator(HGate()))
    assert out.is_valid()


def test_from_int_zero():
    dm = DensityMatrix.from_int(0, 2)
    assert np.allclose(dm.data, [[1, 0], [0, 0]])


def test_from_int_out_of_range():
    with pytest.raises(IndexError):
        DensityMatrix.from_int(5, 2)


def test_from_label_empty():
    with pytest.raises(QiskitError):
        DensityMatrix.from_label("")


def test_reset_preserves_dims():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    r = dm.reset()
    assert r.dims() == (2, 2)


def test_reset_qargs_preserves_dims():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    r = dm.reset([0])
    assert r.dims() == (2, 2)


def test_to_statevector_superposition():
    dm = DensityMatrix.from_label("+")
    sv = dm.to_statevector()
    assert np.isclose(abs(sv.data[0]), 1 / np.sqrt(2))
    assert np.isclose(abs(sv.data[1]), 1 / np.sqrt(2))


def test_to_operator_dims():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    op = dm.to_operator()
    assert op.input_dims() == (2, 2)
    assert op.output_dims() == (2, 2)


def test_multiply_complex():
    dm = DensityMatrix.from_label("0")
    m = dm * 1j
    assert np.allclose(m.data, 1j * dm.data)


def test_evolve_instruction_with_qargs():
    dm = DensityMatrix.from_label("00")
    out = dm.evolve(XGate(), qargs=[0])
    assert np.allclose(out.data, DensityMatrix.from_label("01").data)


def test_evolve_circuit_with_qargs():
    dm = DensityMatrix.from_label("00")
    qc = QuantumCircuit(1)
    qc.x(0)
    out = dm.evolve(qc, qargs=[1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1
    assert np.allclose(out.data, expected)


def test_evolve_reset_instruction():
    from qiskit.circuit.reset import Reset

    dm = DensityMatrix.from_label("1")
    out = dm.evolve(Reset())
    assert np.allclose(out.data, DensityMatrix.from_label("0").data)


def test_evolve_barrier_instruction():
    from qiskit.circuit.barrier import Barrier

    dm = DensityMatrix.from_label("1")
    out = dm.evolve(Barrier(1))
    assert np.allclose(out.data, dm.data)


def test_evolve_invalid_instruction():
    from qiskit.circuit.instruction import Instruction

    inst = Instruction("custom", 1, 0, [])
    dm = DensityMatrix.from_label("0")
    with pytest.raises(QiskitError):
        dm.evolve(inst)


def test_from_instruction_reset():
    from qiskit.circuit.reset import Reset

    dm = DensityMatrix.from_instruction(Reset())
    assert np.allclose(dm.data, DensityMatrix.from_label("0").data)


def test_data_is_complex():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert np.issubdtype(dm.data.dtype, np.complexfloating)


def test_eq_tolerance():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix(np.array([[1 + 1e-12, 0], [0, 0]]))
    assert a == b


def test_trace_of_mixed_state():
    dm = DensityMatrix(np.eye(4) / 4)
    assert np.isclose(dm.trace(), 1)


def test_purity_of_maximally_mixed():
    dm = DensityMatrix(np.eye(4) / 4)
    assert np.isclose(dm.purity(), 0.25)


# ---------------------------------------------------------------------------
# Final branch / error coverage
# ---------------------------------------------------------------------------
def test_init_3d_array_invalid():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 2, 2)))


def test_init_from_to_matrix_object():
    class HasToMatrix:
        def to_matrix(self):
            return np.eye(2)

    dm = DensityMatrix(HasToMatrix())
    assert np.allclose(dm.data, np.eye(2))


def test_init_to_operator_preferred_over_to_matrix():
    class Both:
        def to_operator(self):
            return Operator(np.array([[0, 1], [1, 0]]))

        def to_matrix(self):
            return np.eye(2)

    dm = DensityMatrix(Both())
    assert np.allclose(dm.data, [[0, 1], [1, 0]])


def test_init_to_operator_sets_dims():
    op = Operator(np.eye(4), input_dims=(2, 2), output_dims=(2, 2))
    dm = DensityMatrix(op)
    assert dm.dims() == (2, 2)


def test_is_valid_custom_tolerances():
    dm = DensityMatrix(np.array([[1 + 1e-9, 0], [0, 0]]))
    assert dm.is_valid(atol=1e-6, rtol=1e-6)
    assert not dm.is_valid(atol=1e-12, rtol=1e-12)


def test_to_statevector_custom_tolerances():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector(atol=1e-8, rtol=1e-8)


def test_expectation_sparse_pauli_qargs():
    # SparsePauliOp with qargs is not supported in this version; it raises.
    dm = DensityMatrix.from_label("00")
    spo = SparsePauliOp(["ZI"], coeffs=[1.0])
    with pytest.raises(ValueError):
        dm.expectation_value(spo, qargs=[0])


def test_expectation_operator_qargs():
    dm = DensityMatrix.from_label("00")
    op = Operator(Pauli("X"))
    val = dm.expectation_value(op, qargs=[0])
    assert np.isclose(val, 0)


def test_probabilities_clipped():
    # Slightly negative diagonal due to numerical noise should be clipped.
    dm = DensityMatrix(np.array([[1 + 1e-15, 0], [0, -1e-15]]))
    probs = dm.probabilities()
    assert np.all(probs >= 0)
    assert np.all(probs <= 1)


def test_draw_latex_source():
    dm = DensityMatrix.from_label("0")
    try:
        out = dm.draw("latex_source")
    except Exception as exc:  # optional dependency (sympy) may be missing
        pytest.skip(f"latex drawing unavailable: {exc}")
    assert isinstance(out, str)


def test_repr_roundtrip_data():
    dm = DensityMatrix.from_label("+")
    r = repr(dm)
    assert "DensityMatrix(" in r
    assert "dims=(2,)" in r


def test_settings_data_matches():
    dm = DensityMatrix.from_label("1")
    assert np.allclose(dm.settings["data"], dm.data)


def test_tensor_self_consistency():
    a = DensityMatrix.from_label("+")
    t = a.tensor(a)
    assert t.dims() == (2, 2)
    assert np.isclose(t.trace(), 1)


def test_evolve_preserves_trace():
    dm = DensityMatrix.from_label("0")
    out = dm.evolve(Operator(HGate()))
    assert np.isclose(out.trace(), 1)


def test_from_instruction_identity_circuit():
    qc = QuantumCircuit(2)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, DensityMatrix.from_label("00").data)


def test_from_int_dims_list():
    dm = DensityMatrix.from_int(3, [2, 2])
    assert dm.dims() == (2, 2)
    assert np.isclose(dm.data[3, 3], 1)


def test_conjugate_dims_preserved():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert dm.conjugate().dims() == (2, 2)


def test_multiply_zero():
    dm = DensityMatrix.from_label("0")
    m = dm * 0
    assert np.allclose(m.data, 0)


def test_add_self():
    dm = DensityMatrix.from_label("0")
    s = dm + dm
    assert np.allclose(s.data, 2 * dm.data)
