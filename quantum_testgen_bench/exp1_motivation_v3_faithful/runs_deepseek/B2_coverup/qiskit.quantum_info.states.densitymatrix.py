# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_init_from_list_s0_1():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert dm.dim == 2
    np.testing.assert_allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_from_ndarray_s0_2():
    arr = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    dm = DensityMatrix(arr)
    np.testing.assert_allclose(dm.data, arr)

def test_init_from_circuit_s0_3():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix(qc)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)

def test_init_from_instruction_s0_4():
    qc = QuantumCircuit(1)
    qc.x(0)
    instr = qc.to_instruction()
    dm = DensityMatrix(instr)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)

def test_init_from_to_operator_s0_5():

    class HasToOperator:

        def to_operator(self):
            from qiskit.quantum_info.operators import Operator
            return Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    dm = DensityMatrix(HasToOperator())
    expected = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)
    assert dm.dims() == (2,)

def test_init_from_to_operator_with_dims_s0_6():

    class HasToOperator:

        def to_operator(self):
            from qiskit.quantum_info.operators import Operator
            return Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    dm = DensityMatrix(HasToOperator(), dims=(2,))
    assert dm.dims() == (2,)

def test_init_from_to_matrix_s0_7():

    class HasToMatrix:

        def to_matrix(self):
            return np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(HasToMatrix())
    np.testing.assert_allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_invalid_data_s0_8():
    with pytest.raises(QiskitError):
        DensityMatrix(12345)

def test_init_from_statevector_1d_s0_9():
    vec = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(vec)
    expected = np.outer(vec, np.conj(vec))
    np.testing.assert_allclose(dm.data, expected)

def test_init_from_column_vector_s0_10():
    col = np.array([[1], [0]], dtype=complex)
    dm = DensityMatrix(col)
    expected = np.array([1, 0], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)

def test_init_invalid_non_square_s0_11():
    with pytest.raises(QiskitError):
        DensityMatrix(np.array([[1, 2, 3], [4, 5, 6]], dtype=complex))

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_to_statevector_default_tolerances_pure_s1_1():
    """Lines 822-825 (atol/rtol None) and 830-837 for a pure state."""
    psi = Statevector([1, 0])
    rho = DensityMatrix(psi)
    out = rho.to_statevector()
    assert isinstance(out, Statevector)
    assert np.allclose(out.data, psi.data)

def test_to_statevector_explicit_tolerances_pure_s1_2():
    """Explicit atol/rtol path (822/824 False branches) plus 830-837."""
    psi = Statevector([0, 1])
    rho = DensityMatrix(psi)
    out = rho.to_statevector(atol=1e-08, rtol=1e-08)
    assert isinstance(out, Statevector)
    assert np.allclose(out.data, psi.data)

def test_to_statevector_non_hermitian_raises_s1_3():
    """Line 827-828: non-hermitian matrix raises QiskitError."""
    rho = DensityMatrix(np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex))
    with pytest.raises(QiskitError, match='non-hermitian'):
        rho.to_statevector()

def test_to_statevector_mixed_state_raises_s1_4():
    """Line 833-834: mixed state (multiple nonzero eigenvalues) raises."""
    rho = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    with pytest.raises(QiskitError, match='not a pure state'):
        rho.to_statevector()

def test_to_statevector_nonunit_eigenvalue_raises_s1_5():
    """Line 833-834: single nonzero eigenvalue not close to 1 raises."""
    rho = DensityMatrix(np.array([[0.3, 0.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(QiskitError, match='not a pure state'):
        rho.to_statevector()

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_is_valid_default_tolerances_s2_1():
    """Exercise lines 195-206 with atol/rtol defaulting to instance values."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is True

def test_is_valid_explicit_tolerances_s2_2():
    """Exercise lines 195-206 with explicit atol/rtol provided."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(atol=1e-08, rtol=1e-08) is True

def test_is_valid_bad_trace_returns_false_s2_3():
    """Exercise branch at line 200-201 (trace != 1)."""
    dm = DensityMatrix(np.array([[2, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_non_hermitian_returns_false_s2_4():
    """Exercise branch at line 203-204 (not Hermitian)."""
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_non_psd_returns_false_s2_5():
    """Exercise branch at line 206 (not positive semidefinite)."""
    dm = DensityMatrix(np.array([[1.5, 0], [0, -0.5]], dtype=complex))
    assert dm.is_valid() is False

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.operator import Operator
from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp

def test_expectation_value_pauli_s3_1():
    dm = DensityMatrix.from_label('0')
    result = dm.expectation_value(Pauli('Z'))
    assert np.isclose(result, 1.0)

def test_expectation_value_sparse_pauli_op_s3_2():
    dm = DensityMatrix.from_label('0')
    spo = SparsePauliOp.from_list([('Z', 1.0), ('X', 2.0)])
    result = dm.expectation_value(spo)
    assert np.isclose(result, 1.0)

def test_expectation_value_non_operator_s3_3():
    dm = DensityMatrix.from_label('0')
    raw = np.array([[1, 0], [0, -1]], dtype=complex)
    result = dm.expectation_value(raw)
    assert np.isclose(result, 1.0)

def test_expectation_value_operator_with_qargs_s3_4():
    dm = DensityMatrix.from_label('00')
    op = Operator(Pauli('Z'))
    result = dm.expectation_value(op, qargs=[0])
    assert np.isclose(result, 1.0)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def _manual_partial_transpose(data, qargs, dims):
    """Reference implementation of partial transpose matching the source logic."""
    arr = data.reshape(tuple(reversed(dims)) + tuple(reversed(dims)))
    n = len(dims)
    qargs = n - 1 - np.array(qargs)
    lst = list(range(2 * n))
    for i in qargs:
        lst[i], lst[i + n] = (lst[i + n], lst[i])
    rho = np.transpose(arr, lst)
    return np.reshape(rho, data.shape)

def test_partial_transpose_single_qubit_s4_1():
    """Exercise partial_transpose on a single-qubit state (lines 848-856)."""
    rho = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
    transposed = rho.partial_transpose([0])
    expected = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert isinstance(transposed, DensityMatrix)
    assert np.allclose(transposed.data, expected)
    assert transposed.dims() == rho.dims()

def test_partial_transpose_two_qubits_s4_2():
    """Exercise partial_transpose on a two-qubit state with a non-symmetric matrix."""
    data = np.arange(16).reshape(4, 4).astype(complex)
    rho = DensityMatrix(data)
    transposed = rho.partial_transpose([0])
    assert isinstance(transposed, DensityMatrix)
    assert transposed.dims() == rho.dims()
    manual = _manual_partial_transpose(data, [0], rho.dims())
    assert np.allclose(transposed.data, manual)

def test_partial_transpose_two_qubits_second_subsystem_s4_3():
    """Exercise partial_transpose transposing the second subsystem."""
    data = np.arange(16).reshape(4, 4).astype(complex)
    rho = DensityMatrix(data)
    transposed = rho.partial_transpose([1])
    assert isinstance(transposed, DensityMatrix)
    assert transposed.dims() == rho.dims()
    manual = _manual_partial_transpose(data, [1], rho.dims())
    assert np.allclose(transposed.data, manual)

def test_partial_transpose_both_subsystems_s4_4():
    """Exercise partial_transpose with multiple qargs (loop over more than one index)."""
    data = np.arange(16).reshape(4, 4).astype(complex)
    rho = DensityMatrix(data)
    transposed = rho.partial_transpose([0, 1])
    assert isinstance(transposed, DensityMatrix)
    assert transposed.dims() == rho.dims()
    manual = _manual_partial_transpose(data, [0, 1], rho.dims())
    assert np.allclose(transposed.data, manual)

def test_partial_transpose_three_qubits_s4_5():
    """Exercise partial_transpose on a three-qubit state."""
    data = np.arange(64).reshape(8, 8).astype(complex)
    rho = DensityMatrix(data)
    transposed = rho.partial_transpose([1])
    assert isinstance(transposed, DensityMatrix)
    assert transposed.dims() == rho.dims()
    manual = _manual_partial_transpose(data, [1], rho.dims())
    assert np.allclose(transposed.data, manual)

def test_partial_transpose_returns_new_object_s4_6():
    """Ensure partial_transpose returns a new DensityMatrix and does not mutate the original."""
    data = np.arange(16).reshape(4, 4).astype(complex)
    rho = DensityMatrix(data)
    original = rho.data.copy()
    transposed = rho.partial_transpose([0])
    assert transposed is not rho
    assert np.allclose(rho.data, original)

# === Segment 5 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators.operator import Operator

def test_tensor_with_non_densitymatrix_s5_1():
    """Cover lines 241-246: other is not a DensityMatrix, gets converted."""
    dm = DensityMatrix.from_label('0')
    sv = Statevector.from_label('1')
    result = dm.tensor(sv)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(dm.data, DensityMatrix(sv).data)
    assert np.allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_tensor_with_densitymatrix_direct_s5_2():
    """Cover lines 243-246 with a DensityMatrix input (skip 242)."""
    dm1 = DensityMatrix.from_label('0')
    dm2 = DensityMatrix.from_label('1')
    result = dm1.tensor(dm2)
    assert isinstance(result, DensityMatrix)
    assert np.allclose(result.data, np.kron(dm1.data, dm2.data))
    assert result.dims() == (2, 2)
    assert np.allclose(dm1.data, DensityMatrix.from_label('0').data)

def test_tensor_with_operator_input_s5_3():
    """Cover line 242 with an Operator input."""
    dm = DensityMatrix.from_label('0')
    op = Operator.from_label('X')
    result = dm.tensor(op)
    assert isinstance(result, DensityMatrix)
    assert np.allclose(result.data, np.kron(dm.data, DensityMatrix(op).data))
    assert result.dims() == (2, 2)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_expand_with_non_densitymatrix_s6_1():
    """Lines 260-261: other is not a DensityMatrix, so it gets converted."""
    dm = DensityMatrix.from_label('0')
    other = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    result = dm.expand(other)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(other, dm.data)
    assert np.allclose(result.data, expected)

def test_expand_with_statevector_s6_2():
    """Lines 260-261: other is a Statevector, converted to DensityMatrix."""
    dm = DensityMatrix.from_label('0')
    other = Statevector.from_label('1')
    result = dm.expand(other)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(other.to_operator().data, dm.data)
    assert np.allclose(result.data, expected)

def test_expand_with_densitymatrix_s6_3():
    """Lines 262-265: other is already a DensityMatrix (skip conversion)."""
    dm = DensityMatrix.from_label('0')
    other = DensityMatrix.from_label('1')
    result = dm.expand(other)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(other.data, dm.data)
    assert np.allclose(result.data, expected)
    assert np.allclose(dm.data, DensityMatrix.from_label('0').data)
    assert np.allclose(other.data, DensityMatrix.from_label('1').data)
    assert result.dims() == (2, 2)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix

def test_probabilities_all_qubits_no_decimals_s7_1():
    """Cover line 496 (call), 501 (clip), 503 false branch, 506 (return)."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.5, 0.0])
    assert np.all(probs >= 0)
    assert np.all(probs <= 1)

def test_probabilities_with_decimals_s7_2():
    """Cover line 503 true branch and 504 (round)."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities(decimals=2)
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.5, 0.0])
    np.testing.assert_allclose(probs, np.round(probs, 2))

def test_probabilities_subsystem_qargs_s7_3():
    """Cover line 496 with qargs not None (subsystem marginalization)."""
    rho = DensityMatrix.from_label('+0')
    probs_q0 = rho.probabilities([0])
    np.testing.assert_allclose(probs_q0, [1.0, 0.0])
    probs_q1 = rho.probabilities([1])
    np.testing.assert_allclose(probs_q1, [0.5, 0.5])

def test_probabilities_qargs_permuted_s7_4():
    """Cover line 496 with permuted qargs ordering."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities([1, 0])
    np.testing.assert_allclose(probs, [0.5, 0.5, 0.0, 0.0])

def test_probabilities_qargs_with_decimals_s7_5():
    """Cover qargs path together with the decimals rounding branch."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities([1], decimals=3)
    np.testing.assert_allclose(probs, [0.5, 0.5])
    np.testing.assert_allclose(probs, np.round(probs, 3))

def test_probabilities_clip_roundoff_s7_6(monkeypatch):
    """Force tiny negative/over-1 values to exercise the clip on line 501."""
    rho = DensityMatrix.from_label('0')
    original = DensityMatrix._subsystem_probabilities

    def fake_subsystem_probabilities(probs, dims, qargs=None):
        return np.array([-1e-12, 1.0 + 1e-12])
    monkeypatch.setattr(DensityMatrix, '_subsystem_probabilities', staticmethod(fake_subsystem_probabilities))
    try:
        probs = rho.probabilities()
        assert np.all(probs >= 0)
        assert np.all(probs <= 1)
        np.testing.assert_allclose(probs, [0.0, 1.0])
    finally:
        monkeypatch.setattr(DensityMatrix, '_subsystem_probabilities', staticmethod(original))

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_reverse_qargs_single_qubit_s8_1():
    """reverse_qargs on a single qubit returns an equivalent state."""
    rho = DensityMatrix.from_label('+')
    reversed_rho = rho.reverse_qargs()
    assert isinstance(reversed_rho, DensityMatrix)
    assert np.allclose(reversed_rho.data, rho.data)
    assert reversed_rho.dims() == rho.dims()
    assert np.allclose(rho.data, DensityMatrix.from_label('+').data)

def test_reverse_qargs_two_qubits_swaps_subsystems_s8_2():
    """reverse_qargs on a 2-qubit product state swaps the subsystems."""
    rho0 = DensityMatrix.from_label('0')
    rho1 = DensityMatrix.from_label('1')
    rho = rho1.tensor(rho0)
    reversed_rho = rho.reverse_qargs()
    expected = rho0.tensor(rho1)
    assert np.allclose(reversed_rho.data, expected.data)
    assert reversed_rho.dims() == expected.dims()
    assert np.allclose(reversed_rho.reverse_qargs().data, rho.data)

def test_reverse_qargs_three_qubits_permutation_s8_3():
    """reverse_qargs on a 3-qubit state reverses subsystem ordering."""
    rho = DensityMatrix.from_label('01+')
    reversed_rho = rho.reverse_qargs()
    expected = DensityMatrix.from_label('+10')
    assert np.allclose(reversed_rho.data, expected.data)
    assert reversed_rho.dims() == expected.dims()
    assert np.allclose(reversed_rho.reverse_qargs().data, rho.data)

def test_reverse_qargs_entangled_state_s8_4():
    """reverse_qargs correctly permutes an entangled 2-qubit state."""
    sv = Statevector([0.0, 1.0, 1.0, 0.0] / np.sqrt(2))
    rho = DensityMatrix(sv)
    reversed_rho = rho.reverse_qargs()
    assert np.allclose(reversed_rho.data, rho.data)
    sv2 = Statevector([1.0, 0.0, 0.0, 1.0] / np.sqrt(2))
    rho2 = DensityMatrix(sv2)
    from qiskit.quantum_info.operators import Operator
    op = Operator([[1, 0], [0, 1j]])
    rho3 = rho2.evolve(op, qargs=[0])
    reversed_rho3 = rho3.reverse_qargs()
    data = rho3.data.reshape(2, 2, 2, 2)
    expected = np.transpose(data, (1, 0, 3, 2)).reshape(4, 4)
    assert np.allclose(reversed_rho3.data, expected)
    assert reversed_rho3.dims() == rho3.dims()

def test_reverse_qargs_does_not_mutate_original_s8_5():
    """reverse_qargs must not modify the original DensityMatrix."""
    rho = DensityMatrix.from_label('01')
    original_data = rho.data.copy()
    original_shape = rho._op_shape
    _ = rho.reverse_qargs()
    assert np.allclose(rho.data, original_data)
    assert rho._op_shape == original_shape

def test_reverse_qargs_qudit_dims_s8_6():
    """reverse_qargs works with non-qubit (qudit) subsystem dimensions."""
    dim = 3
    rng = np.random.default_rng(1234)
    mat = rng.random((dim * dim, dim * dim)) + 1j * rng.random((dim * dim, dim * dim))
    rho = DensityMatrix(mat, dims=(dim, dim))
    reversed_rho = rho.reverse_qargs()
    data = rho.data.reshape(dim, dim, dim, dim)
    expected = np.transpose(data, (1, 0, 3, 2)).reshape(dim * dim, dim * dim)
    assert np.allclose(reversed_rho.data, expected)
    assert reversed_rho.dims() == (dim, dim)
    assert np.allclose(reversed_rho.reverse_qargs().data, rho.data)

# === Segment 9 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_from_int_integer_dims_s9_1():
    """from_int with an integer dims (power of two -> N-qubit state)."""
    dm = DensityMatrix.from_int(2, 4)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 2)

def test_from_int_iterable_dims_s9_2():
    """from_int with an iterable dims (subsystem dimensions)."""
    dm = DensityMatrix.from_int(1, [2, 3])
    size = 6
    expected = np.zeros((size, size), dtype=complex)
    expected[1, 1] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 3)

def test_from_int_non_power_of_two_s9_3():
    """from_int with a non-power-of-two integer dims -> single d-dim subsystem."""
    dm = DensityMatrix.from_int(3, 5)
    expected = np.zeros((5, 5), dtype=complex)
    expected[3, 3] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (5,)

def test_from_int_tuple_dims_s9_4():
    """from_int with a tuple dims."""
    dm = DensityMatrix.from_int(0, (2, 2, 2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[0, 0] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 2, 2)
    assert np.isclose(np.trace(dm.data), 1.0)
    assert np.allclose(dm.data, dm.data.conj().T)

# === Segment 10 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_repr_single_qubit_s10_1():
    """Exercise __repr__ (lines 125-127) for a simple density matrix."""
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(rho)
    assert result.startswith('DensityMatrix(')
    assert 'dims=' in result
    assert ', ' in result
    pad = len('DensityMatrix(') * ' '
    assert f'\n{pad}dims=' in result
    assert result.endswith('dims=(2,))')

def test_repr_multi_qubit_s10_2():
    """Exercise __repr__ with a multi-qubit density matrix and custom dims."""
    rho = DensityMatrix(np.eye(4, dtype=complex) / 4, dims=(2, 2))
    result = repr(rho)
    assert result.startswith('DensityMatrix(')
    pad = len('DensityMatrix(') * ' '
    assert f'\n{pad}dims=' in result
    assert result.endswith('dims=(2, 2))')

def test_repr_qutrit_s10_3():
    """Exercise __repr__ with a non-power-of-two (qutrit) dimension."""
    rho = DensityMatrix(np.eye(3, dtype=complex) / 3)
    result = repr(rho)
    assert result.startswith('DensityMatrix(')
    assert result.endswith('dims=(3,))')

# === Segment 11 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_array_dtype_none_uses_data_dtype_s11_1():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = np.asarray(dm)
    assert result.dtype == dm.data.dtype
    assert np.array_equal(result, dm.data)

def test_array_explicit_dtype_and_copy_s11_2():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = np.array(dm, dtype=float)
    assert result.dtype == float
    assert np.array_equal(result, dm.data.real)
    copied = np.array(dm, copy=True)
    assert copied is not dm.data
    assert np.array_equal(copied, dm.data)

# === Segment 12 ===
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_draw_default_output_s12_1():
    """Test that draw() calls state_drawer with default output and returns a result."""
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.draw()
    assert result is not None

def test_draw_text_output_s12_2():
    """Test that draw() with explicit output='text' returns a TextMatrix."""
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.draw(output='text')
    assert result is not None

def test_draw_passes_drawer_args_s12_3(monkeypatch):
    """Test that draw() forwards drawer_args to state_drawer."""
    import qiskit.visualization.state_visualization as sv
    captured = {}

    def fake_state_drawer(state, output=None, **kwargs):
        captured['state'] = state
        captured['output'] = output
        captured['kwargs'] = kwargs
        return 'sentinel'
    monkeypatch.setattr(sv, 'state_drawer', fake_state_drawer)
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.draw(output='text', foo='bar', baz=123)
    assert result == 'sentinel'
    assert captured['state'] is dm
    assert captured['output'] == 'text'
    assert captured['kwargs'] == {'foo': 'bar', 'baz': 123}

# === Segment 13 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_eq_same_dims_equal_data_s13_1():
    """Line 120 executes and returns True when dims match and data is allclose."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2
    assert dm2 == dm1

def test_eq_same_dims_unequal_data_s13_2():
    """Line 120 executes and returns False when dims match but data differs."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert not dm1 == dm2
    assert not dm2 == dm1

def test_eq_different_dims_short_circuits_s13_3():
    """super().__eq__ is False so line 120 is not reached; result is False."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex), dims=(2,))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex), dims=(1, 2))
    assert not dm1 == dm2

def test_eq_different_type_short_circuits_s13_4():
    """super().__eq__ is False for a non-DensityMatrix; result is False."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert not dm == np.array([[1, 0], [0, 0]], dtype=complex)
    assert not dm == 'not a density matrix'

def test_eq_within_tolerance_s13_5():
    """Line 120 uses rtol/atol; verify tolerance-based equality works."""
    dm1 = DensityMatrix(np.array([[1.0, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1.0 + 1e-12, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2
    dm3 = DensityMatrix(np.array([[1.0, 0], [0, 0]], dtype=complex))
    dm4 = DensityMatrix(np.array([[0.5, 0], [0, 0]], dtype=complex))
    assert not dm3 == dm4

# === Segment 14 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_settings_returns_data_and_dims_s14_1():
    """Line 135: settings property returns data and dims."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    settings = dm.settings
    assert isinstance(settings, dict)
    assert set(settings.keys()) == {'data', 'dims'}
    assert np.array_equal(settings['data'], dm.data)
    assert settings['dims'] == dm._op_shape.dims_l()

def test_settings_multiqubit_dims_s14_2():
    """Line 135 with a multi-qubit state to exercise dims_l."""
    dm = DensityMatrix(np.eye(4, dtype=complex) / 4)
    settings = dm.settings
    assert settings['dims'] == (2, 2)
    assert np.array_equal(settings['data'], dm.data)

# === Segment 15 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_conjugate_returns_conjugated_density_matrix_s15_1():
    """Line 215: conjugate() must build a new DensityMatrix from np.conj(data)."""
    data = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    conj = rho.conjugate()
    assert isinstance(conj, DensityMatrix)
    assert conj is not rho
    np.testing.assert_allclose(conj.data, np.conj(data))
    assert conj.dims() == rho.dims()

def test_conjugate_is_involution_and_preserves_trace_s15_2():
    """conjugate() applied twice returns the original data; trace is preserved."""
    data = np.array([[0.25, 0.25j, 0.0, 0.0], [-0.25j, 0.25, 0.0, 0.0], [0.0, 0.0, 0.25, -0.25j], [0.0, 0.0, 0.25j, 0.25]], dtype=complex)
    rho = DensityMatrix(data)
    conj = rho.conjugate()
    double_conj = conj.conjugate()
    np.testing.assert_allclose(double_conj.data, rho.data)
    assert np.isclose(np.trace(conj.data), np.trace(rho.data))
    assert conj.dims() == rho.dims()

def test_conjugate_with_custom_dims_s15_3():
    """conjugate() must forward the dims of the original state."""
    data = np.eye(4, dtype=complex) / 4
    rho = DensityMatrix(data, dims=(2, 2))
    conj = rho.conjugate()
    assert conj.dims() == (2, 2)
    np.testing.assert_allclose(conj.data, np.conj(data))

# === Segment 16 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_purity_pure_state_s16_1():
    """purity() of a pure state projector should be 1."""
    psi = np.array([1, 0], dtype=complex)
    rho = DensityMatrix(psi)
    assert np.isclose(rho.purity(), 1.0)

def test_purity_maximally_mixed_state_s16_2():
    """purity() of the maximally mixed qubit state should be 1/2."""
    rho = DensityMatrix(np.eye(2, dtype=complex) / 2)
    assert np.isclose(rho.purity(), 0.5)

def test_purity_unnormalized_vector_s16_3():
    """purity() of an unnormalized vector equals the squared trace."""
    vec = np.array([1, 1], dtype=complex)
    rho = DensityMatrix(vec)
    assert np.isclose(rho.purity(), 4.0)

def test_purity_returns_trace_of_square_s16_4():
    """purity() must equal np.trace(np.dot(data, data))."""
    data = np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    expected = np.trace(np.dot(rho.data, rho.data))
    assert np.isclose(rho.purity(), expected)

# === Segment 17 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix

def test_to_dict_qubit_no_decimals_s17_1():
    """to_dict on a 2-qubit density matrix with no rounding."""
    rho = DensityMatrix.from_label('-0')
    result = rho.to_dict()
    assert isinstance(result, dict)
    assert set(result.keys()) == {'00|00', '10|00', '00|10', '10|10'}
    assert result['00|00'] == pytest.approx(0.5 + 0j)
    assert result['10|00'] == pytest.approx(-0.5 + 0j)
    assert result['00|10'] == pytest.approx(-0.5 + 0j)
    assert result['10|10'] == pytest.approx(0.5 + 0j)

def test_to_dict_qutrit_s17_2():
    """to_dict on a qutrit system (dims=(3, 3))."""
    mat = np.zeros((9, 9))
    mat[0, 0] = 0.25
    mat[3, 3] = 0.25
    mat[6, 6] = 0.25
    mat[-1, -1] = 0.25
    rho = DensityMatrix(mat, dims=(3, 3))
    result = rho.to_dict()
    assert set(result.keys()) == {'00|00', '10|10', '20|20', '22|22'}
    for key in result:
        assert result[key] == pytest.approx(0.25 + 0j)

def test_to_dict_large_dims_delimiters_s17_3():
    """to_dict on a qubit + 10-dimensional qudit requires delimiters."""
    mat = np.zeros((2 * 10, 2 * 10))
    mat[0, 0] = 0.5
    mat[-1, -1] = 0.5
    rho = DensityMatrix(mat, dims=(2, 10))
    result = rho.to_dict()
    assert set(result.keys()) == {'00|00', '91|91'}
    assert result['00|00'] == pytest.approx(0.5 + 0j)
    assert result['91|91'] == pytest.approx(0.5 + 0j)

def test_to_dict_with_decimals_s17_4():
    """to_dict with the decimals rounding argument."""
    rho = DensityMatrix.from_label('-0')
    result = rho.to_dict(decimals=3)
    assert set(result.keys()) == {'00|00', '10|00', '00|10', '10|10'}
    for key in result:
        assert result[key] in (pytest.approx(0.5 + 0j), pytest.approx(-0.5 + 0j))

def test_to_dict_decimals_rounds_to_zero_s17_5():
    """Rounding with decimals can drop tiny off-diagonal entries."""
    mat = np.array([[0.5, 1e-09], [1e-09, 0.5]], dtype=complex)
    rho = DensityMatrix(mat)
    result = rho.to_dict(decimals=3)
    assert set(result.keys()) == {'0|0', '1|1'}
    assert result['0|0'] == pytest.approx(0.5 + 0j)
    assert result['1|1'] == pytest.approx(0.5 + 0j)

def test_to_dict_single_qubit_s17_6():
    """to_dict on a single qubit basis state."""
    rho = DensityMatrix.from_label('0')
    result = rho.to_dict()
    assert result == {'0|0': pytest.approx(1 + 0j)}

def test_to_dict_returns_string_labels_s17_7():
    """to_dict always returns string-labelled keys."""
    rho = DensityMatrix.from_label('+')
    result = rho.to_dict()
    for key in result:
        assert isinstance(key, str)
        assert '|' in key

# === Segment 18 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, Pauli

def test_expectation_value_pauli_with_qargs_s18_1():
    """Line 380: qargs is not None -> qubits = np.array(qargs)."""
    dm = DensityMatrix.from_label('000')
    pauli = Pauli('X')
    result = dm.expectation_value(pauli, qargs=[1])
    assert np.isclose(result, 0.0)
    result_z = dm.expectation_value(Pauli('Z'), qargs=[2])
    assert np.isclose(result_z, 1.0)
    dm1 = DensityMatrix.from_label('1')
    result_z1 = dm1.expectation_value(Pauli('Z'), qargs=[0])
    assert np.isclose(result_z1, -1.0)

def test_expectation_value_pauli_identity_on_qargs_s18_2():
    """Line 386: x_mask + z_mask == 0 -> return pauli_phase * self.trace()."""
    dm = DensityMatrix.from_label('00')
    result = dm.expectation_value(Pauli('I'), qargs=[0])
    assert np.isclose(result, 1.0)
    dm_mixed = DensityMatrix(np.diag([0.3, 0.7]))
    result_mixed = dm_mixed.expectation_value(Pauli('I'), qargs=[0])
    assert np.isclose(result_mixed, dm_mixed.trace())
    assert np.isclose(result_mixed, 1.0)
    pauli_phased = Pauli('I')
    pauli_phased.phase = 1
    result_phased = dm.expectation_value(pauli_phased, qargs=[0])
    assert np.isclose(result_phased, -1j * dm.trace())

# === Segment 19 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.operator import Operator

def test_evolve_operator_full_matrix_s19_1():
    """Test _evolve_operator with qargs=None (lines 730-733)."""
    dm = DensityMatrix.from_label('0')
    op = Operator.from_label('X')
    result = dm._evolve_operator(op, qargs=None)
    assert isinstance(result, DensityMatrix)
    expected = DensityMatrix.from_label('1')
    assert result == expected
    assert dm == DensityMatrix.from_label('0')
    assert result._op_shape == expected._op_shape

def test_evolve_operator_full_matrix_2q_s19_2():
    """Test _evolve_operator with qargs=None on a 2-qubit state."""
    dm = DensityMatrix.from_label('00')
    op = Operator.from_label('IX')
    result = dm._evolve_operator(op, qargs=None)
    expected = DensityMatrix.from_label('01')
    assert result == expected
    assert dm == DensityMatrix.from_label('00')

def test_evolve_operator_with_qargs_s19_3():
    """Test _evolve_operator with explicit qargs (non-None branch)."""
    dm = DensityMatrix.from_label('00')
    op = Operator.from_label('X')
    result = dm._evolve_operator(op, qargs=[0])
    expected = DensityMatrix.from_label('01')
    assert result == expected
    assert dm == DensityMatrix.from_label('00')

# === Segment 20 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.exceptions import QiskitError

def test_add_with_non_densitymatrix_other_s20_1():
    """Line 280-281: other is not a DensityMatrix, so it gets converted."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm._add(np.array([[0, 0], [0, 1]], dtype=complex))
    assert isinstance(result, DensityMatrix)
    expected = np.array([[1, 0], [0, 1]], dtype=complex)
    assert np.allclose(result.data, expected)

def test_add_with_densitymatrix_other_s20_2():
    """Line 280 branch False: other already a DensityMatrix."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1._add(dm2)
    assert isinstance(result, DensityMatrix)
    assert np.allclose(result.data, np.array([[1, 0], [0, 1]], dtype=complex))

def test_add_returns_copy_not_mutating_self_s20_3():
    """Lines 283-285: result is a copy; self is unchanged."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    original = dm1.data.copy()
    result = dm1._add(dm2)
    assert result is not dm1
    assert np.allclose(dm1.data, original)

def test_add_incompatible_dimensions_raises_s20_4():
    """Line 282: validation raises for incompatible dimensions."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.eye(4, dtype=complex) / 4)
    with pytest.raises(QiskitError):
        dm1._add(dm2)

# === Segment 21 ===
import sys
import types
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_ipython_display_string_branch_s21_1(monkeypatch, capsys):
    """Test _ipython_display_ when draw() returns a string (lines 180-182)."""
    dm = DensityMatrix.from_label('0')
    monkeypatch.setattr(dm, 'draw', lambda *args, **kwargs: 'some text drawing')
    dm._ipython_display_()
    captured = capsys.readouterr()
    assert 'some text drawing' in captured.out

def test_ipython_display_non_string_branch_s21_2(monkeypatch):
    """Test _ipython_display_ when draw() returns a non-string (lines 180, 184-186)."""
    dm = DensityMatrix.from_label('0')
    sentinel = object()
    displayed = []

    def fake_display(obj):
        displayed.append(obj)
    fake_ipython = types.ModuleType('IPython')
    fake_display_mod = types.ModuleType('IPython.display')
    fake_display_mod.display = fake_display
    fake_ipython.display = fake_display_mod
    monkeypatch.setitem(sys.modules, 'IPython', fake_ipython)
    monkeypatch.setitem(sys.modules, 'IPython.display', fake_display_mod)
    monkeypatch.setattr(dm, 'draw', lambda *args, **kwargs: sentinel)
    dm._ipython_display_()
    assert displayed == [sentinel]

# === Segment 22 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_multiply_with_number_s22_1():
    """Test _multiply with a valid number returns a scaled copy."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm._multiply(2)
    assert isinstance(result, DensityMatrix)
    np.testing.assert_allclose(result.data, 2 * dm.data)
    np.testing.assert_allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_multiply_with_complex_number_s22_2():
    """Test _multiply with a complex number."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm._multiply(1j)
    np.testing.assert_allclose(result.data, 1j * dm.data)

def test_multiply_with_non_number_raises_s22_3():
    """Test _multiply raises QiskitError when other is not a Number."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm._multiply('not a number')
