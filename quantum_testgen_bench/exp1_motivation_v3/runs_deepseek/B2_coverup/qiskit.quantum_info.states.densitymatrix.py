# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators.operator import Operator
from qiskit.exceptions import QiskitError

def test_init_from_list_and_ndarray_s0_1():
    dm_list = DensityMatrix([[1, 0], [0, 0]])
    assert np.allclose(dm_list.data, np.array([[1, 0], [0, 0]], dtype=complex))
    dm_arr = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    assert np.allclose(dm_arr.data, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))

def test_init_from_circuit_and_instruction_s0_2():
    qc = QuantumCircuit(1)
    qc.h(0)
    dm = DensityMatrix(qc)
    expected = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
    assert np.allclose(dm.data, expected.data)
    inst = HGate()
    dm_inst = DensityMatrix(inst)
    assert dm_inst.data.shape == (2, 2)

def test_init_from_to_operator_with_dims_s0_3():
    op = Operator(np.array([[1, 0], [0, 0]], dtype=complex))
    dm = DensityMatrix(op)
    assert np.allclose(dm.data, op.data)
    assert dm.dims() == (2,)
    dm_dims = DensityMatrix(op, dims=(2,))
    assert dm_dims.dims() == (2,)

def test_init_from_to_matrix_s0_4():

    class HasToMatrix:

        def to_matrix(self):
            return np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(HasToMatrix())
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_invalid_data_raises_s0_5():
    with pytest.raises(QiskitError):
        DensityMatrix(42)

def test_init_statevector_1d_s0_6():
    sv = Statevector([1, 0])
    dm = DensityMatrix(sv)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_column_vector_2d_s0_7():
    col = np.array([[1], [0]], dtype=complex)
    dm = DensityMatrix(col)
    assert dm.data.shape == (2,)
    assert np.allclose(dm.data, np.array([1, 0], dtype=complex))

def test_init_square_matrix_pass_s0_8():
    mat = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(mat)
    assert np.allclose(dm.data, mat)

def test_init_invalid_shape_raises_s0_9():
    bad = np.zeros((2, 3), dtype=complex)
    with pytest.raises(QiskitError):
        DensityMatrix(bad)

def test_init_op_shape_auto_s0_10():
    dm = DensityMatrix(np.eye(4) / 4)
    assert dm.dims() == (2, 2)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.operators.channel import SuperOp
from qiskit.circuit import QuantumCircuit, Instruction
from qiskit.circuit.library import XGate

def test_evolve_qargs_none_uses_other_qargs_s1_1():
    dm = DensityMatrix.from_label('0')
    op = Operator(XGate())
    result = dm.evolve(op)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(result.data, expected.data)

def test_evolve_circuit_and_instruction_s1_2():
    dm = DensityMatrix.from_label('0')
    qc = QuantumCircuit(1)
    qc.x(0)
    result = dm.evolve(qc)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(result.data, expected.data)
    dm2 = DensityMatrix.from_label('0')
    instr = XGate()
    result2 = dm2.evolve(instr)
    assert np.allclose(result2.data, expected.data)

def test_evolve_to_quantumchannel_s1_3():

    class FakeChannel:

        def __init__(self, channel):
            self._channel = channel

        def to_quantumchannel(self):
            return self._channel
    dm = DensityMatrix.from_label('0')
    superop = SuperOp(Operator(XGate()))
    fake = FakeChannel(superop)
    result = dm.evolve(fake)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(result.data, expected.data)

def test_evolve_quantumchannel_s1_4():
    dm = DensityMatrix.from_label('0')
    superop = SuperOp(Operator(XGate()))
    result = dm.evolve(superop)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(result.data, expected.data)

def test_evolve_non_operator_matrix_s1_5():
    dm = DensityMatrix.from_label('0')
    x_matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    result = dm.evolve(x_matrix)
    expected = DensityMatrix.from_label('1')
    assert np.allclose(result.data, expected.data)

def test_evolve_non_operator_with_qargs_s1_6():
    dm = DensityMatrix.from_label('00')
    x_matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    result = dm.evolve(x_matrix, qargs=[1])
    expected = DensityMatrix.from_label('10')
    assert np.allclose(result.data, expected.data)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.exceptions import QiskitError

def test_to_statevector_default_tolerances_pure_s2_1():
    psi = np.array([1, 0], dtype=complex)
    rho = DensityMatrix(np.outer(psi, np.conj(psi)))
    sv = rho.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(sv.data, psi)

def test_to_statevector_explicit_tolerances_pure_s2_2():
    psi = np.array([0, 1], dtype=complex)
    rho = DensityMatrix(np.outer(psi, np.conj(psi)))
    sv = rho.to_statevector(atol=1e-08, rtol=1e-08)
    assert isinstance(sv, Statevector)
    assert np.allclose(sv.data, psi)

def test_to_statevector_non_hermitian_raises_s2_3():
    data = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    with pytest.raises(QiskitError):
        rho.to_statevector()

def test_to_statevector_mixed_state_raises_s2_4():
    rho = DensityMatrix(np.eye(2, dtype=complex) / 2)
    with pytest.raises(QiskitError):
        rho.to_statevector()

def test_to_statevector_non_unit_eigenvalue_raises_s2_5():
    data = np.array([[2.0, 0.0], [0.0, 0.0]], dtype=complex)
    rho = DensityMatrix(data)
    with pytest.raises(QiskitError):
        rho.to_statevector()

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_is_valid_default_tolerances_valid_s3_1():
    """Cover lines 195-198 (atol/rtol None -> defaults) and 200, 203, 206 (valid path)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is True

def test_is_valid_explicit_tolerances_valid_s3_2():
    """Cover lines 195-198 with explicit tolerances and valid path 200, 203, 206."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(atol=1e-08, rtol=1e-08) is True

def test_is_valid_trace_not_one_returns_false_s3_3():
    """Cover line 200-201: trace != 1 returns False."""
    dm = DensityMatrix(np.array([[2, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_non_hermitian_returns_false_s3_4():
    """Cover line 203-204: non-Hermitian matrix returns False."""
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_not_positive_semidefinite_returns_false_s3_5():
    """Cover line 206: Hermitian, trace 1, but not PSD returns False."""
    dm = DensityMatrix(np.array([[1, 0], [0, -1]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_atol_only_s3_6():
    """Cover line 195-196 branch (atol None) while rtol provided."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(rtol=1e-08) is True

def test_is_valid_rtol_only_s3_7():
    """Cover line 197-198 branch (rtol None) while atol provided."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(atol=1e-08) is True

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_partial_transpose_single_qubit_s4_1():
    rho = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=complex))
    pt = rho.partial_transpose([0])
    expected = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=complex)
    assert np.allclose(pt.data, expected)
    assert pt.dims() == (2, 2)

def test_partial_transpose_second_qubit_s4_2():
    rho = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=complex))
    pt = rho.partial_transpose([1])
    expected = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=complex)
    assert np.allclose(pt.data, expected)
    assert pt.dims() == (2, 2)

def test_partial_transpose_both_qubits_s4_3():
    rho = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=complex))
    pt = rho.partial_transpose([0, 1])
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=complex)
    assert np.allclose(pt.data, expected)
    assert pt.dims() == (2, 2)

def test_partial_transpose_qutrit_s4_4():
    dim = 3
    rho = DensityMatrix(np.eye(dim * dim, dtype=complex) / (dim * dim), dims=(dim, dim))
    pt = rho.partial_transpose([0])
    assert np.allclose(pt.data, rho.data)
    assert pt.dims() == (dim, dim)

def test_partial_transpose_three_qubits_s4_5():
    n = 3
    dim = 2 ** n
    rho = DensityMatrix(np.eye(dim, dtype=complex) / dim)
    pt = rho.partial_transpose([0, 2])
    assert np.allclose(pt.data, rho.data)
    assert pt.dims() == (2, 2, 2)

def test_partial_transpose_returns_densitymatrix_s4_6():
    rho = DensityMatrix(np.eye(4, dtype=complex) / 4)
    pt = rho.partial_transpose([0])
    assert isinstance(pt, DensityMatrix)
    assert pt.dims() == (2, 2)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.operator import Operator
from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp

def test_expectation_value_pauli_branch_s5_1():
    """Cover line 409-410: isinstance(oper, Pauli) branch."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    pauli = Pauli('Z')
    result = dm.expectation_value(pauli)
    assert np.isclose(result, 1.0)
    dm2 = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex))
    result2 = dm2.expectation_value(Pauli('Z'), qargs=[0])
    assert np.isclose(result2, 1.0)

def test_expectation_value_sparse_pauli_op_branch_s5_2():
    """Cover lines 412-416: isinstance(oper, SparsePauliOp) branch."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    spo = SparsePauliOp.from_list([('Z', 1.0), ('X', 0.5)])
    result = dm.expectation_value(spo)
    assert np.isclose(result, 1.0)
    dm2 = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex))
    spo2 = SparsePauliOp.from_list([('Z', 1.0), ('X', 0.5)])
    result2 = dm2.expectation_value(spo2, qargs=[0])
    assert np.isclose(result2, 1.0)

def test_expectation_value_operator_conversion_branch_s5_3():
    """Cover lines 418-420: non-Operator input gets converted via Operator(oper)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    raw_op = np.array([[1, 0], [0, -1]], dtype=complex)
    result = dm.expectation_value(raw_op)
    assert np.isclose(result, 1.0)
    raw_list = [[1, 0], [0, -1]]
    result2 = dm.expectation_value(raw_list)
    assert np.isclose(result2, 1.0)

def test_expectation_value_operator_with_qargs_s5_4():
    """Cover line 420 with qargs specified."""
    dm = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex))
    op = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    result = dm.expectation_value(op, qargs=[0])
    assert np.isclose(result, 1.0)

def test_expectation_value_operator_direct_s5_5():
    """Cover line 420 with an actual Operator instance (no conversion)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    result = dm.expectation_value(op)
    assert np.isclose(result, 0.0)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators.operator import Operator
from qiskit.exceptions import QiskitError

def test_tensor_with_densitymatrix_s6_1():
    """Cover the branch where other is already a DensityMatrix (line 241 false)."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1.tensor(dm2)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(dm1.data, dm2.data)
    np.testing.assert_allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_tensor_with_non_densitymatrix_s6_2():
    """Cover the branch where other is not a DensityMatrix (lines 241-242)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    other = np.array([[0, 0], [0, 1]], dtype=complex)
    result = dm.tensor(other)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(dm.data, other)
    np.testing.assert_allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_tensor_with_statevector_s6_3():
    """Cover conversion of a Statevector input (lines 241-242)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = Statevector([0, 1])
    result = dm.tensor(sv)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(dm.data, np.outer(sv.data, np.conj(sv.data)))
    np.testing.assert_allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_tensor_with_operator_s6_4():
    """Cover conversion of an Operator input (lines 241-242)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm.tensor(op)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(dm.data, op.data)
    np.testing.assert_allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_tensor_does_not_mutate_self_s6_5():
    """Ensure copy semantics: self is not modified (line 243)."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    original_data = dm1.data.copy()
    original_shape = dm1._op_shape
    result = dm1.tensor(dm2)
    np.testing.assert_allclose(dm1.data, original_data)
    assert dm1._op_shape == original_shape
    assert result is not dm1

def test_tensor_op_shape_s6_6():
    """Cover line 245: op_shape tensor product."""
    dm1 = DensityMatrix(np.eye(2, dtype=complex) / 2)
    dm2 = DensityMatrix(np.eye(3, dtype=complex) / 3)
    result = dm1.tensor(dm2)
    assert result.dims() == (3, 2)
    assert result._op_shape == dm1._op_shape.tensor(dm2._op_shape)

def test_tensor_qubit_dims_s6_7():
    """Tensor of two single-qubit states yields a 2-qubit state."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm1.tensor(dm2)
    assert result.dims() == (2, 2)
    assert result.num_qubits == 2
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(result.data, expected)

def test_tensor_invalid_input_raises_s6_8():
    """Invalid input should raise QiskitError during conversion."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm.tensor('not a valid state')

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_expand_with_densitymatrix_s7_1():
    """Cover the branch where other is already a DensityMatrix (line 260 false)."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1.expand(dm2)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(dm2.data, dm1.data)
    np.testing.assert_allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_expand_with_non_densitymatrix_input_s7_2():
    """Cover the branch where other is not a DensityMatrix (lines 260-261)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    other = np.array([[0, 0], [0, 1]], dtype=complex)
    result = dm.expand(other)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(other, dm.data)
    np.testing.assert_allclose(result.data, expected)

def test_expand_with_statevector_input_s7_3():
    """Cover conversion of a Statevector into a DensityMatrix inside expand."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = Statevector([0, 1])
    result = dm.expand(sv)
    assert isinstance(result, DensityMatrix)
    expected = np.kron(np.outer(sv.data, np.conj(sv.data)), dm.data)
    np.testing.assert_allclose(result.data, expected)

def test_expand_returns_new_object_and_preserves_original_s7_4():
    """Cover lines 262-265: copy, kron, op_shape expand, return."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    original_data = dm1.data.copy()
    original_shape = dm1._op_shape
    result = dm1.expand(dm2)
    np.testing.assert_allclose(dm1.data, original_data)
    assert dm1._op_shape == original_shape
    assert result is not dm1
    np.testing.assert_allclose(result.data, np.kron(dm2.data, dm1.data))
    assert result._op_shape == dm1._op_shape.expand(dm2._op_shape)

def test_expand_dims_ordering_s7_5():
    """Verify dims ordering: other ⊗ self."""
    dm1 = DensityMatrix(np.eye(2, dtype=complex) / 2, dims=(2,))
    dm2 = DensityMatrix(np.eye(3, dtype=complex) / 3, dims=(3,))
    result = dm1.expand(dm2)
    assert result.dims() == (2, 3)
    np.testing.assert_allclose(result.data, np.kron(dm2.data, dm1.data))

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_from_int_single_int_dims_s8_1():
    """Cover lines 598-601 with dims as an int."""
    dm = DensityMatrix.from_int(0, 2)
    assert dm.dims() == (2,)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)

def test_from_int_int_dims_nonzero_index_s8_2():
    dm = DensityMatrix.from_int(1, 2)
    expected = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)

def test_from_int_list_dims_s8_3():
    """Cover lines 598-601 with dims as a list."""
    dm = DensityMatrix.from_int(0, [2, 3])
    assert dm.dims() == (2, 3)
    size = 6
    expected = np.zeros((size, size), dtype=complex)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(dm.data, expected)

def test_from_int_tuple_dims_s8_4():
    """Cover lines 598-601 with dims as a tuple."""
    dm = DensityMatrix.from_int(5, (2, 3))
    assert dm.dims() == (2, 3)
    size = 6
    expected = np.zeros((size, size), dtype=complex)
    expected[5, 5] = 1.0
    np.testing.assert_allclose(dm.data, expected)

def test_from_int_three_subsystems_s8_5():
    dm = DensityMatrix.from_int(3, [2, 2, 2])
    assert dm.dims() == (2, 2, 2)
    size = 8
    expected = np.zeros((size, size), dtype=complex)
    expected[3, 3] = 1.0
    np.testing.assert_allclose(dm.data, expected)

def test_from_int_qubit_state_is_valid_s8_6():
    dm = DensityMatrix.from_int(2, 4)
    assert dm.is_valid()
    assert dm.trace() == pytest.approx(1.0)
    assert dm.purity() == pytest.approx(1.0)

# === Segment 9 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_repr_basic_s9_1():
    """Cover lines 125, 126, 127: __repr__ prefix, pad, and return."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert isinstance(result, str)
    assert result.startswith('DensityMatrix(')
    pad = len('DensityMatrix(') * ' '
    assert f'\n{pad}dims=' in result
    assert result.endswith(')')

def test_repr_dims_content_s9_2():
    """Verify dims are included in the repr output."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert 'dims=' in result
    assert '(2,)' in result

def test_repr_multiqubit_s9_3():
    """Cover __repr__ for a larger multi-qubit density matrix."""
    dm = DensityMatrix(np.eye(4, dtype=complex) / 4)
    result = repr(dm)
    assert result.startswith('DensityMatrix(')
    pad = len('DensityMatrix(') * ' '
    assert f'\n{pad}dims=' in result
    assert result.endswith(')')

def test_repr_roundtrip_consistency_s9_4():
    """Ensure repr is deterministic and consistent across calls."""
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    r1 = repr(dm)
    r2 = repr(dm)
    assert r1 == r2
    assert r1.startswith('DensityMatrix(')
    assert 'dims=' in r1

# === Segment 10 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_array_default_dtype_s10_1():
    """Cover lines 116-117 with dtype=None (default branch)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == complex
    np.testing.assert_allclose(arr, np.array([[1, 0], [0, 0]], dtype=complex))

def test_array_explicit_dtype_s10_2():
    """Cover line 116 else-branch (dtype provided) and line 117."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm, dtype=np.float64)
    assert arr.dtype == np.float64
    np.testing.assert_allclose(arr, np.array([[1.0, 0.0], [0.0, 0.0]]))

def test_array_copy_false_s10_3():
    """Cover line 117 with copy=False."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm, copy=False)
    assert isinstance(arr, np.ndarray)
    np.testing.assert_allclose(arr, np.array([[1, 0], [0, 0]], dtype=complex))

def test_array_copy_true_s10_4():
    """Cover line 117 with copy=True."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm, copy=True)
    assert isinstance(arr, np.ndarray)
    np.testing.assert_allclose(arr, np.array([[1, 0], [0, 0]], dtype=complex))

def test_array_direct_call_s10_5():
    """Directly call __array__ to cover lines 116-117."""
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    arr = dm.__array__()
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == complex
    np.testing.assert_allclose(arr, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    arr2 = dm.__array__(dtype=np.float32)
    assert arr2.dtype == np.float32
    np.testing.assert_allclose(arr2, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32))

# === Segment 11 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_draw_default_repr_s11_1():
    """Cover lines 175 and 177: import state_drawer and call it with default output."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.draw()
    assert result is not None
    assert isinstance(str(result), str)
    assert len(str(result)) > 0

def test_draw_text_output_s11_2():
    """Cover lines 175 and 177 with explicit 'text' output."""
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    result = dm.draw(output='text')
    assert result is not None
    text = str(result)
    assert isinstance(text, str)
    assert len(text) > 0

def test_draw_latex_source_output_s11_3():
    """Cover lines 175 and 177 with 'latex_source' output."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.draw(output='latex_source')
    assert isinstance(result, str)
    assert '\\begin' in result or 'matrix' in result.lower()

def test_draw_invalid_output_raises_s11_4():
    """Cover lines 175 and 177 and the ValueError branch for invalid output."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(ValueError):
        dm.draw(output='not_a_valid_output')

def test_draw_with_drawer_args_s11_5():
    """Cover lines 175 and 177 passing drawer_args through."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.draw(output='text', max_size=16)
    assert result is not None
    assert isinstance(str(result), str)

# === Segment 12 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_eq_returns_true_for_equal_density_matrices_s12_1():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2

def test_eq_returns_false_for_different_density_matrices_s12_2():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert not dm1 == dm2

def test_eq_returns_false_for_non_density_matrix_other_s12_3():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert not dm == 'not a density matrix'

def test_eq_uses_tolerances_s12_4():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1 + 1e-09, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2
    dm3 = DensityMatrix(np.array([[1 + 0.001, 0], [0, 0]], dtype=complex))
    assert not dm1 == dm3

# === Segment 13 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_settings_returns_data_and_dims_s13_1():
    """Cover DensityMatrix.settings (line 135)."""
    state = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    rho = DensityMatrix(state)
    settings = rho.settings
    assert set(settings.keys()) == {'data', 'dims'}
    assert isinstance(settings['data'], np.ndarray)
    np.testing.assert_allclose(settings['data'], rho.data)
    assert settings['dims'] == rho._op_shape.dims_l()
    assert settings['dims'] == (2, 2)
    assert settings['data'] is rho.data

def test_settings_with_explicit_dims_s13_2():
    """Cover settings with non-default dims (qutrit)."""
    rho = DensityMatrix(np.eye(3) / 3, dims=3)
    settings = rho.settings
    assert set(settings.keys()) == {'data', 'dims'}
    assert settings['dims'] == (3,)
    np.testing.assert_allclose(settings['data'], np.eye(3) / 3)
    assert settings['data'] is rho.data

def test_settings_roundtrip_reconstructs_state_s13_3():
    """Settings output can be used to reconstruct an equivalent DensityMatrix."""
    state = np.array([1.0, 1j, 0.0, 0.0], dtype=complex) / np.sqrt(2)
    rho = DensityMatrix(state)
    settings = rho.settings
    rho2 = DensityMatrix(settings['data'], dims=settings['dims'])
    np.testing.assert_allclose(rho2.data, rho.data)
    assert rho2.dims() == rho.dims()
    assert rho2.settings == settings

# === Segment 14 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_conjugate_returns_conjugate_density_matrix_s14_1():
    """Line 215: conjugate() must return DensityMatrix(np.conj(data), dims=self.dims())."""
    data = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    conj = rho.conjugate()
    assert isinstance(conj, DensityMatrix)
    np.testing.assert_allclose(conj.data, np.conj(data))
    assert conj.dims() == rho.dims()
    np.testing.assert_allclose(rho.data, data)

def test_conjugate_is_involution_s14_2():
    """Applying conjugate twice returns the original data."""
    data = np.array([[0.25, 0.25j, 0.0, 0.0], [-0.25j, 0.25, 0.0, 0.0], [0.0, 0.0, 0.25, -0.25j], [0.0, 0.0, 0.25j, 0.25]], dtype=complex)
    rho = DensityMatrix(data)
    twice = rho.conjugate().conjugate()
    np.testing.assert_allclose(twice.data, data)
    assert twice.dims() == rho.dims()

def test_conjugate_preserves_custom_dims_s14_3():
    """dims passed to the constructor must be preserved by conjugate()."""
    data = np.eye(4, dtype=complex) / 4
    rho = DensityMatrix(data, dims=(2, 2))
    conj = rho.conjugate()
    assert conj.dims() == (2, 2)
    np.testing.assert_allclose(conj.data, np.conj(data))

def test_conjugate_of_real_density_matrix_is_identity_s14_4():
    """A real density matrix is unchanged by conjugation."""
    data = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    rho = DensityMatrix(data)
    conj = rho.conjugate()
    np.testing.assert_allclose(conj.data, data)
    assert conj.dims() == rho.dims()

def test_conjugate_does_not_mutate_original_s14_5():
    """conjugate() must not modify the original DensityMatrix."""
    data = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    original = rho.data.copy()
    _ = rho.conjugate()
    np.testing.assert_allclose(rho.data, original)

# === Segment 15 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_to_dict_decimals_rounding_s15_1():
    """Cover line 716: rounding branch when decimals is not None."""
    rho = DensityMatrix.from_label('-0')
    result = rho.to_dict(decimals=3)
    assert isinstance(result, dict)
    for key, val in result.items():
        assert isinstance(key, str)
        assert isinstance(val, complex)
        assert val == complex(round(val.real, 3), round(val.imag, 3))
    assert result['00|00'] == complex(0.5, 0.0)
    assert result['10|00'] == complex(-0.5, 0.0)
    assert result['00|10'] == complex(-0.5, 0.0)
    assert result['10|10'] == complex(0.5, 0.0)

def test_to_dict_no_decimals_s15_2():
    """Cover the branch where decimals is None (no rounding)."""
    rho = DensityMatrix.from_label('0')
    result = rho.to_dict()
    assert result == {'0|0': complex(1.0, 0.0)}

def test_to_dict_qutrit_decimals_s15_3():
    """Cover line 716 with a non-qubit (qutrit) system and rounding."""
    mat = np.zeros((9, 9))
    mat[0, 0] = 0.25
    mat[3, 3] = 0.25
    mat[6, 6] = 0.25
    mat[-1, -1] = 0.25
    rho = DensityMatrix(mat, dims=(3, 3))
    result = rho.to_dict(decimals=2)
    assert isinstance(result, dict)
    for key, val in result.items():
        assert isinstance(val, complex)
        assert val == complex(round(val.real, 2), round(val.imag, 2))
    assert result['00|00'] == complex(0.25, 0.0)
    assert result['10|10'] == complex(0.25, 0.0)
    assert result['20|20'] == complex(0.25, 0.0)
    assert result['22|22'] == complex(0.25, 0.0)

# === Segment 16 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Instruction
from qiskit.circuit.library import HGate, XGate
from qiskit.circuit.reset import Reset
from qiskit.circuit.barrier import Barrier
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_append_instruction_reset_branch_s16_1():
    """Cover lines 765-766: Reset instruction branch."""
    dm = DensityMatrix.from_label('1')
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))
    reset = Reset()
    dm._append_instruction(reset, qargs=[0])
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.allclose(dm.data, expected)

def test_append_instruction_barrier_branch_s16_2():
    """Cover lines 767-768: Barrier instruction branch (no-op)."""
    dm = DensityMatrix.from_label('+')
    before = dm.data.copy()
    barrier = Barrier(1)
    dm._append_instruction(barrier, qargs=[0])
    assert np.allclose(dm.data, before)

def test_append_instruction_superop_branch_s16_3():
    """Cover lines 774-775: SuperOp evolution branch."""
    from qiskit.quantum_info.operators.channel import Kraus
    kraus = Kraus([np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)])
    instr = Instruction('kraus_chan', 1, 0, [])
    instr._definition = None
    qc = QuantumCircuit(1)
    qc.reset(0)
    instr = qc.to_instruction()
    dm = DensityMatrix.from_label('1')
    dm._append_instruction(instr, qargs=[0])
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.allclose(dm.data, expected)

def test_append_instruction_no_definition_raises_s16_4():
    """Cover lines 779-780: instruction with no definition raises QiskitError."""
    instr = Instruction('no_def', 1, 0, [])
    assert instr.definition is None
    dm = DensityMatrix.from_label('0')
    with pytest.raises(QiskitError, match='Cannot apply Instruction: no_def'):
        dm._append_instruction(instr, qargs=[0])

def test_append_instruction_bad_definition_type_raises_s16_5():
    """Cover lines 781-785: definition not a QuantumCircuit raises QiskitError."""
    instr = Instruction('bad_def', 1, 0, [])
    instr.definition = 'not a circuit'
    dm = DensityMatrix.from_label('0')
    with pytest.raises(QiskitError, match='expected QuantumCircuit'):
        dm._append_instruction(instr, qargs=[0])

def test_append_instruction_classical_bits_raises_s16_6():
    """Cover lines 788-791: instruction with classical bits raises QiskitError."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    instr = qc.to_instruction()
    dm = DensityMatrix.from_label('0')
    with pytest.raises(QiskitError, match='Cannot apply instruction with classical bits'):
        dm._append_instruction(instr, qargs=[0])

def test_append_instruction_definition_with_qargs_none_s16_7():
    """Cover lines 793-794: qargs is None path in definition iteration."""
    qc = QuantumCircuit(1)
    qc.h(0)
    instr = qc.to_instruction()
    dm = DensityMatrix.from_label('0')
    dm._append_instruction(instr, qargs=None)
    expected = 0.5 * np.array([[1, 1], [1, 1]], dtype=complex)
    assert np.allclose(dm.data, expected)

def test_append_instruction_definition_with_qargs_not_none_s16_8():
    """Cover lines 795-796: qargs is not None path in definition iteration."""
    qc = QuantumCircuit(1)
    qc.x(0)
    instr = qc.to_instruction()
    dm = DensityMatrix.from_label('0')
    dm._append_instruction(instr, qargs=[0])
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.allclose(dm.data, expected)

# === Segment 17 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.symplectic import Pauli

def test_expectation_value_pauli_identity_returns_trace_s17_1():
    """Line 386: x_mask + z_mask == 0 branch returns pauli_phase * trace."""
    rho = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    ident = Pauli('I')
    val = rho._expectation_value_pauli(ident)
    assert val == pytest.approx(1.0 + 0j)
    assert rho.trace() == pytest.approx(1.0 + 0j)

def test_expectation_value_pauli_identity_with_phase_s17_2():
    """Line 386 with a non-trivial pauli_phase (phase != 0)."""
    rho = DensityMatrix(np.array([[0.25, 0.0], [0.0, 0.75]], dtype=complex))
    ident = Pauli('I')
    ident.phase = 1
    val = rho._expectation_value_pauli(ident)
    assert val == pytest.approx(-1j * rho.trace())

def test_expectation_value_pauli_identity_with_qargs_s17_3():
    """Line 386 reached via qargs path (qubits from qargs)."""
    rho = DensityMatrix(np.eye(4, dtype=complex) / 4.0)
    ident = Pauli('II')
    val = rho._expectation_value_pauli(ident, qargs=[0, 1])
    assert val == pytest.approx(1.0 + 0j)

def test_expectation_value_pauli_identity_single_qubit_qargs_s17_4():
    """Line 386 with qargs selecting a subset, identity on that subset."""
    rho = DensityMatrix(np.eye(4, dtype=complex) / 4.0)
    ident = Pauli('I')
    val = rho._expectation_value_pauli(ident, qargs=[0])
    assert val == pytest.approx(1.0 + 0j)

def test_expectation_value_pauli_nonzero_mask_paths_s17_5():
    """Ensure non-identity paths still work (sanity, not the uncovered line)."""
    rho = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    val_z = rho._expectation_value_pauli(Pauli('Z'))
    assert val_z == pytest.approx(1.0 + 0j)
    val_x = rho._expectation_value_pauli(Pauli('X'))
    assert val_x == pytest.approx(0.0 + 0j)
    val_y = rho._expectation_value_pauli(Pauli('Y'))
    assert val_y == pytest.approx(0.0 + 0j)

# === Segment 18 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.exceptions import QiskitError

def test_add_with_densitymatrix_s18_1():
    """Cover _add when other is already a DensityMatrix (line 280 false branch)."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1._add(dm2)
    assert isinstance(result, DensityMatrix)
    np.testing.assert_allclose(result.data, np.array([[1, 0], [0, 1]], dtype=complex))
    np.testing.assert_allclose(dm1.data, np.array([[1, 0], [0, 0]], dtype=complex))
    np.testing.assert_allclose(dm2.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_add_with_non_densitymatrix_s18_2():
    """Cover _add when other is not a DensityMatrix (lines 280-281 true branch)."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    other = np.array([[0, 0], [0, 1]], dtype=complex)
    result = dm._add(other)
    assert isinstance(result, DensityMatrix)
    np.testing.assert_allclose(result.data, np.array([[1, 0], [0, 1]], dtype=complex))

def test_add_with_statevector_s18_3():
    """Cover _add with a Statevector input (converted via DensityMatrix(other))."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = Statevector(np.array([0, 1], dtype=complex))
    result = dm._add(sv)
    assert isinstance(result, DensityMatrix)
    expected = np.array([[1, 0], [0, 0]], dtype=complex) + np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result.data, expected)

def test_add_incompatible_dims_raises_s18_4():
    """Cover _validate_add raising QiskitError for incompatible dimensions (line 282)."""
    dm1 = DensityMatrix(np.eye(2, dtype=complex))
    dm2 = DensityMatrix(np.eye(4, dtype=complex))
    with pytest.raises(QiskitError):
        dm1._add(dm2)

def test_add_returns_new_object_s18_5():
    """Cover that _add returns a copy (lines 283-285)."""
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1._add(dm2)
    assert result is not dm1
    assert result is not dm2
    result._data[0, 0] = 99
    assert dm1.data[0, 0] == 1
    assert dm2.data[0, 0] == 0

# === Segment 19 ===
import sys
import types
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_ipython_display_string_branch_s19_1(monkeypatch):
    """Cover lines 180, 181, 182: draw() returns a str -> print(out)."""
    dm = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    monkeypatch.setattr(dm, 'draw', lambda *a, **k: 'FAKE-DRAW-STRING')
    printed = []
    monkeypatch.setattr('builtins.print', lambda *a, **k: printed.append(a))
    dm._ipython_display_()
    assert printed == [('FAKE-DRAW-STRING',)]

def test_ipython_display_non_string_branch_s19_2(monkeypatch):
    """Cover lines 180, 181, 184, 186: draw() returns non-str -> IPython display."""
    dm = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    sentinel = object()
    monkeypatch.setattr(dm, 'draw', lambda *a, **k: sentinel)
    displayed = []
    fake_ipython = types.ModuleType('IPython')
    fake_display_mod = types.ModuleType('IPython.display')
    fake_display_mod.display = lambda obj: displayed.append(obj)
    fake_ipython.display = fake_display_mod
    monkeypatch.setitem(sys.modules, 'IPython', fake_ipython)
    monkeypatch.setitem(sys.modules, 'IPython.display', fake_display_mod)
    dm._ipython_display_()
    assert displayed == [sentinel]

# === Segment 20 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.exceptions import QiskitError

def test_multiply_with_number_s20_1():
    """Cover lines 301-303: valid Number input path."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm._multiply(2.0)
    assert isinstance(result, DensityMatrix)
    assert result is not dm
    np.testing.assert_allclose(result.data, 2.0 * dm.data)
    np.testing.assert_allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_multiply_with_complex_number_s20_2():
    """Cover lines 301-303 with a complex scalar."""
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    result = dm._multiply(1j)
    np.testing.assert_allclose(result.data, 1j * dm.data)

def test_multiply_with_int_s20_3():
    """Cover lines 301-303 with an int scalar."""
    dm = DensityMatrix(np.array([[1, 0], [0, 1]], dtype=complex) / 2)
    result = dm._multiply(3)
    np.testing.assert_allclose(result.data, 3 * dm.data)

def test_multiply_invalid_raises_s20_4():
    """Cover lines 299-300: non-Number input raises QiskitError."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm._multiply('not a number')
    with pytest.raises(QiskitError):
        dm._multiply([1, 2])
    with pytest.raises(QiskitError):
        dm._multiply(None)

# === Segment 21 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_reset_all_qubits_returns_ground_state_s21_1():
    """Cover lines 527-531: qargs is None branch."""
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(bell, np.conj(bell)))
    assert dm.dims() == (2, 2)
    reset_dm = dm.reset()
    assert isinstance(reset_dm, DensityMatrix)
    assert not np.allclose(dm.data, reset_dm.data)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1
    assert np.allclose(reset_dm.data, expected)
    assert reset_dm.dims() == (2, 2)
    assert np.isclose(reset_dm.trace(), 1.0)
    assert np.isclose(reset_dm.purity(), 1.0)

def test_reset_all_qubits_single_qubit_s21_2():
    """Cover lines 527-531 with a single-qubit state."""
    dm = DensityMatrix([[0, 0], [0, 1]])
    reset_dm = dm.reset()
    assert isinstance(reset_dm, DensityMatrix)
    assert np.allclose(reset_dm.data, [[1, 0], [0, 0]])
    assert np.allclose(dm.data, [[0, 0], [0, 1]])

def test_reset_all_qubits_qutrit_s21_3():
    """Cover lines 527-531 with a non-qubit (qutrit) system."""
    dm = DensityMatrix(np.diag([0, 0, 1]).astype(complex))
    assert dm.dims() == (3,)
    reset_dm = dm.reset()
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 0] = 1
    assert np.allclose(reset_dm.data, expected)
    assert reset_dm.dims() == (3,)

def test_reset_subset_uses_superop_branch_s21_4():
    """Ensure the qargs-not-None branch still works (lines 533-537)."""
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(bell, np.conj(bell)))
    reset_dm = dm.reset([0])
    assert isinstance(reset_dm, DensityMatrix)
    assert reset_dm.dims() == (2, 2)
    reduced = reset_dm.probabilities([0])
    assert np.isclose(reduced[0], 1.0)

# === Segment 22 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_reverse_qargs_single_qubit_s22_1():
    """Cover reverse_qargs for a single qubit (num_qargs_l == 1)."""
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    rev = rho.reverse_qargs()
    assert np.allclose(rev.data, rho.data)
    assert rev.dims() == rho.dims()
    assert rev is not rho

def test_reverse_qargs_two_qubits_s22_2():
    """Cover reverse_qargs for a 2-qubit state."""
    psi = np.array([1, 0, 0, 0], dtype=complex)
    rho = DensityMatrix(np.outer(psi, np.conj(psi)))
    rev = rho.reverse_qargs()
    assert np.allclose(rev.data, rho.data)
    assert rev.dims() == (2, 2)
    psi2 = np.array([0, 1, 0, 0], dtype=complex)
    rho2 = DensityMatrix(np.outer(psi2, np.conj(psi2)))
    rev2 = rho2.reverse_qargs()
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1.0
    assert np.allclose(rev2.data, expected)
    assert rev2.dims() == (2, 2)

def test_reverse_qargs_three_qubits_s22_3():
    """Cover reverse_qargs for a 3-qubit state with non-trivial permutation."""
    psi = np.zeros(8, dtype=complex)
    psi[1] = 1.0
    rho = DensityMatrix(np.outer(psi, np.conj(psi)))
    rev = rho.reverse_qargs()
    expected = np.zeros((8, 8), dtype=complex)
    expected[4, 4] = 1.0
    assert np.allclose(rev.data, expected)
    assert rev.dims() == (2, 2, 2)

def test_reverse_qargs_qudits_s22_4():
    """Cover reverse_qargs with non-qubit (qudit) subsystems."""
    dims = (2, 3)
    data = np.zeros((6, 6), dtype=complex)
    data[0, 0] = 1.0
    rho = DensityMatrix(data, dims=dims)
    rev = rho.reverse_qargs()
    assert rev.dims() == (3, 2)
    assert np.allclose(rev.data, data)

def test_reverse_qargs_returns_new_object_and_shape_s22_5():
    """Cover lines 356-364 including _op_shape.reverse assignment."""
    psi = np.array([0, 1, 0, 0], dtype=complex)
    rho = DensityMatrix(np.outer(psi, np.conj(psi)))
    original_data = rho.data.copy()
    original_shape = rho._op_shape
    rev = rho.reverse_qargs()
    assert np.allclose(rho.data, original_data)
    assert rev._op_shape == original_shape.reverse()
    assert rev is not rho
    assert rev.data.shape == rho.data.shape

# === Segment 23 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_probabilities_decimals_rounding_s23_1():
    """Cover line 504: rounding of probabilities when decimals is not None."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities(decimals=3)
    expected = np.array([0.5, 0.0, 0.5, 0.0])
    np.testing.assert_allclose(probs, expected, atol=1e-12)
    assert probs.dtype == np.float64

def test_probabilities_decimals_rounding_non_trivial_s23_2():
    """Cover line 504 with a state whose probabilities need rounding."""
    psi = np.array([np.sqrt(1.0 / 3.0), np.sqrt(2.0 / 3.0)], dtype=complex)
    rho = DensityMatrix(psi)
    probs = rho.probabilities(decimals=2)
    expected = np.array([0.33, 0.67])
    np.testing.assert_allclose(probs, expected, atol=1e-12)

def test_probabilities_no_decimals_s23_3():
    """Ensure the no-decimals path still works (branch coverage)."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities()
    expected = np.array([0.5, 0.0, 0.5, 0.0])
    np.testing.assert_allclose(probs, expected, atol=1e-12)

def test_probabilities_qargs_and_decimals_s23_4():
    """Cover line 504 when qargs is also provided."""
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities(qargs=[0], decimals=1)
    expected = np.array([1.0, 0.0])
    np.testing.assert_allclose(probs, expected, atol=1e-12)

# === Segment 24 ===
import numpy as np
import pytest
from qiskit.circuit import Instruction
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.channel import SuperOp, Kraus
from qiskit.quantum_info.operators.operator import Operator

def test_append_instruction_superop_branch_s24_1():
    """Cover lines 774-775: evolving by a Superoperator."""
    rho = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    kraus = Kraus([np.array([[1.0, 0.0], [0.0, np.sqrt(0.5)]], dtype=complex), np.array([[0.0, np.sqrt(0.5)], [0.0, 0.0]], dtype=complex)])

    class ChannelInstruction(Instruction):

        def __init__(self, channel):
            super().__init__('channel_inst', 1, 0, [])
            self._channel = channel
    inst = ChannelInstruction(kraus)
    orig_matrix = Operator._instruction_to_matrix
    orig_superop = SuperOp._instruction_to_superop

    def fake_matrix(other):
        return None

    def fake_superop(other):
        if isinstance(other, ChannelInstruction):
            return other._channel
        return orig_superop(other)
    Operator._instruction_to_matrix = staticmethod(fake_matrix)
    SuperOp._instruction_to_superop = staticmethod(fake_superop)
    try:
        rho._append_instruction(inst, qargs=[0])
    finally:
        Operator._instruction_to_matrix = orig_matrix
        SuperOp._instruction_to_superop = orig_superop
    expected = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(rho.data, expected, atol=1e-12)
    rho1 = DensityMatrix(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    Operator._instruction_to_matrix = staticmethod(fake_matrix)
    SuperOp._instruction_to_superop = staticmethod(fake_superop)
    try:
        rho1._append_instruction(inst, qargs=[0])
    finally:
        Operator._instruction_to_matrix = orig_matrix
        SuperOp._instruction_to_superop = orig_superop
    expected1 = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    np.testing.assert_allclose(rho1.data, expected1, atol=1e-12)

def test_append_instruction_superop_branch_via_evolve_s24_2():
    """Cover lines 774-775 through the public evolve path with a channel."""
    rho = DensityMatrix(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    kraus = Kraus([np.array([[1.0, 0.0], [0.0, np.sqrt(0.5)]], dtype=complex), np.array([[0.0, np.sqrt(0.5)], [0.0, 0.0]], dtype=complex)])
    result = rho.evolve(kraus, qargs=[0])
    expected = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
