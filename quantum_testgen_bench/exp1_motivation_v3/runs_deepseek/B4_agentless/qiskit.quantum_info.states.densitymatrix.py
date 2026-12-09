# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import HGate, XGate, Reset, Barrier
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators import Operator, Pauli, SparsePauliOp, ScalarOp
from qiskit.quantum_info.operators.channel import SuperOp, Choi

def test_init_from_list_s0_1():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert dm.data.shape == (2, 2)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_from_ndarray_s0_2():
    arr = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    dm = DensityMatrix(arr)
    assert np.allclose(dm.data, arr)

def test_init_from_1d_vector_outer_product_s0_3():
    vec = np.array([1, 1]) / np.sqrt(2)
    dm = DensityMatrix(vec)
    expected = np.outer(vec, np.conj(vec))
    assert dm.data.shape == (2, 2)
    assert np.allclose(dm.data, expected)

def test_init_from_column_vector_s0_4():
    col = np.array([[1], [0]], dtype=complex)
    dm = DensityMatrix(col)
    assert dm.data.shape == (2,)

def test_init_from_quantum_circuit_s0_5():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix(qc)
    assert dm.data.shape == (2, 2)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_init_from_instruction_s0_6():
    inst = Instruction('x', 1, 0, [])
    inst.definition = QuantumCircuit(1)
    inst.definition.x(0)
    dm = DensityMatrix(inst)
    assert dm.data.shape == (2, 2)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_init_from_operator_object_s0_7():
    op = Operator([[0, 1], [1, 0]])
    dm = DensityMatrix(op)
    assert dm.data.shape == (2, 2)

def test_init_from_object_with_to_matrix_s0_8():

    class WithToMatrix:

        def to_matrix(self):
            return np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(WithToMatrix())
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_invalid_data_raises_s0_9():
    with pytest.raises(QiskitError, match='Invalid input data format'):
        DensityMatrix(42)

def test_init_nonsquare_matrix_raises_s0_10():
    with pytest.raises(QiskitError, match='not a square matrix'):
        DensityMatrix(np.zeros((2, 3)))

def test_init_3d_array_raises_s0_11():
    with pytest.raises(QiskitError, match='not a square matrix'):
        DensityMatrix(np.zeros((2, 2, 2)))

def test_init_1x1_matrix_s0_12():
    dm = DensityMatrix([[1.0]])
    assert dm.data.shape == (1, 1)
    assert dm.trace() == 1

def test_init_dims_int_s0_13():
    dm = DensityMatrix(np.eye(2) / 2, dims=2)
    assert dm.dims() == (2,)

def test_init_dims_tuple_s0_14():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert dm.dims() == (2, 2)

def test_init_dims_list_s0_15():
    dm = DensityMatrix(np.eye(4) / 4, dims=[2, 2])
    assert dm.dims() == (2, 2)

def test_array_returns_ndarray_s0_16():
    dm = DensityMatrix([[1, 0], [0, 0]])
    arr = np.array(dm)
    assert isinstance(arr, np.ndarray)
    assert np.allclose(arr, dm.data)

def test_array_with_dtype_s0_17():
    dm = DensityMatrix([[1, 0], [0, 0]])
    arr = np.array(dm, dtype=complex)
    assert arr.dtype == complex

def test_eq_equal_s0_18():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix([[1, 0], [0, 0]])
    assert dm1 == dm2

def test_eq_not_equal_s0_19():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix([[0, 0], [0, 1]])
    assert not dm1 == dm2

def test_eq_non_densitymatrix_s0_20():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert not dm == 5

def test_repr_contains_dims_s0_21():
    dm = DensityMatrix(np.eye(2) / 2)
    r = repr(dm)
    assert 'DensityMatrix(' in r
    assert 'dims=' in r

def test_settings_keys_s0_22():
    dm = DensityMatrix(np.eye(2) / 2, dims=(2,))
    s = dm.settings
    assert set(s.keys()) == {'data', 'dims'}
    assert np.allclose(s['data'], dm.data)
    assert s['dims'] == (2,)

def test_data_property_returns_ndarray_s0_23():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert isinstance(dm.data, np.ndarray)

def test_is_valid_true_s0_24():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert dm.is_valid()

def test_is_valid_false_trace_s0_25():
    dm = DensityMatrix([[2, 0], [0, 0]])
    assert not dm.is_valid()

def test_is_valid_false_non_hermitian_s0_26():
    dm = DensityMatrix([[1, 1], [0, 0]])
    assert not dm.is_valid()

def test_is_valid_false_non_psd_s0_27():
    dm = DensityMatrix([[1, 0], [0, -1]])
    assert not dm.is_valid()

def test_is_valid_custom_tolerances_s0_28():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert dm.is_valid(atol=1e-08, rtol=1e-08)

def test_to_operator_s0_29():
    dm = DensityMatrix([[1, 0], [0, 0]])
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)

def test_conjugate_s0_30():
    dm = DensityMatrix([[1, 1j], [-1j, 0]])
    conj = dm.conjugate()
    assert isinstance(conj, DensityMatrix)
    assert np.allclose(conj.data, np.conj(dm.data))

def test_trace_s0_31():
    dm = DensityMatrix([[0.5, 0], [0, 0.5]])
    assert np.isclose(dm.trace(), 1.0)

def test_purity_pure_s0_32():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert np.isclose(dm.purity(), 1.0)

def test_purity_mixed_s0_33():
    dm = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm.purity(), 0.5)

def test_tensor_with_densitymatrix_s0_34():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix([[0, 0], [0, 1]])
    result = dm1.tensor(dm2)
    assert result.data.shape == (4, 4)
    assert np.allclose(result.data, np.kron(dm1.data, dm2.data))

def test_tensor_with_non_densitymatrix_converts_s0_35():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    result = dm1.tensor([[0, 0], [0, 1]])
    assert result.data.shape == (4, 4)

def test_expand_with_densitymatrix_s0_36():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix([[0, 0], [0, 1]])
    result = dm1.expand(dm2)
    assert result.data.shape == (4, 4)
    assert np.allclose(result.data, np.kron(dm2.data, dm1.data))

def test_expand_with_non_densitymatrix_converts_s0_37():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    result = dm1.expand([[0, 0], [0, 1]])
    assert result.data.shape == (4, 4)

def test_add_densitymatrices_s0_38():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix([[0, 0], [0, 1]])
    result = dm1._add(dm2)
    assert np.allclose(result.data, dm1.data + dm2.data)

def test_add_with_non_densitymatrix_converts_s0_39():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    result = dm1._add([[0, 0], [0, 1]])
    assert result.data.shape == (2, 2)

def test_add_shape_mismatch_raises_s0_40():
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix(np.eye(4) / 4)
    with pytest.raises(QiskitError):
        dm1._add(dm2)

def test_multiply_by_number_s0_41():
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm._multiply(2)
    assert np.allclose(result.data, 2 * dm.data)

def test_multiply_by_complex_number_s0_42():
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm._multiply(1j)
    assert np.allclose(result.data, 1j * dm.data)

def test_multiply_non_number_raises_s0_43():
    dm = DensityMatrix([[1, 0], [0, 0]])
    with pytest.raises(QiskitError, match='other is not a number'):
        dm._multiply('not a number')

def test_evolve_operator_no_qargs_s0_44():
    dm = DensityMatrix([[1, 0], [0, 0]])
    op = Operator([[0, 1], [1, 0]])
    result = dm.evolve(op)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_operator_with_qargs_s0_45():
    dm = DensityMatrix(np.eye(4) / 4)
    op = Operator([[0, 1], [1, 0]])
    result = dm.evolve(op, qargs=[0])
    assert result.data.shape == (4, 4)

def test_evolve_quantum_circuit_s0_46():
    dm = DensityMatrix([[1, 0], [0, 0]])
    qc = QuantumCircuit(1)
    qc.x(0)
    result = dm.evolve(qc)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_instruction_s0_47():
    inst = Instruction('x', 1, 0, [])
    inst.definition = QuantumCircuit(1)
    inst.definition.x(0)
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.evolve(inst)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_quantum_channel_s0_48():
    dm = DensityMatrix([[1, 0], [0, 0]])
    chan = Choi(np.eye(4))
    result = dm.evolve(chan)
    assert isinstance(result, DensityMatrix)

def test_evolve_convertible_to_operator_s0_49():
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.evolve([[0, 1], [1, 0]])
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_reverse_qargs_single_qubit_s0_50():
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.reverse_qargs()
    assert np.allclose(result.data, dm.data)

def test_reverse_qargs_two_qubits_s0_51():
    dm = DensityMatrix(np.arange(16).reshape(4, 4).astype(complex))
    result = dm.reverse_qargs()
    assert result.data.shape == (4, 4)
    assert np.allclose(result.reverse_qargs().data, dm.data)

def test_expectation_value_pauli_z_s0_52():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert np.isclose(dm.expectation_value(Pauli('Z')), 1.0)

def test_expectation_value_pauli_x_s0_53():
    dm = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
    assert np.isclose(dm.expectation_value(Pauli('X')), 1.0)

def test_expectation_value_pauli_identity_s0_54():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert np.isclose(dm.expectation_value(Pauli('I')), 1.0)

def test_expectation_value_sparse_pauli_op_s0_55():
    dm = DensityMatrix([[1, 0], [0, 0]])
    spo = SparsePauliOp.from_list([('Z', 1.0), ('X', 0.5)])
    val = dm.expectation_value(spo)
    assert np.isclose(val, 1.0)

def test_expectation_value_operator_s0_56():
    dm = DensityMatrix([[1, 0], [0, 0]])
    op = Operator([[1, 0], [0, -1]])
    assert np.isclose(dm.expectation_value(op), 1.0)

def test_expectation_value_convertible_s0_57():
    dm = DensityMatrix([[1, 0], [0, 0]])
    val = dm.expectation_value([[1, 0], [0, -1]])
    assert np.isclose(val, 1.0)

def test_expectation_value_pauli_with_qargs_s0_58():
    dm = DensityMatrix(np.eye(4) / 4)
    val = dm.expectation_value(Pauli('Z'), qargs=[0])
    assert np.isclose(val, 0.0)

def test_probabilities_full_s0_59():
    dm = DensityMatrix([[0.5, 0], [0, 0.5]])
    probs = dm.probabilities()
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_with_qargs_s0_60():
    dm = DensityMatrix(np.eye(4) / 4)
    probs = dm.probabilities(qargs=[0])
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_decimals_s0_61():
    dm = DensityMatrix([[0.3333333, 0], [0, 0.6666667]])
    probs = dm.probabilities(decimals=2)
    assert np.allclose(probs, [0.33, 0.67])

def test_probabilities_clipped_s0_62():
    dm = DensityMatrix([[1, 0], [0, 0]])
    probs = dm.probabilities()
    assert np.all(probs >= 0)
    assert np.all(probs <= 1)

def test_reset_full_s0_63():
    dm = DensityMatrix([[0, 0], [0, 1]])
    result = dm.reset()
    assert np.allclose(result.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_reset_with_qargs_s0_64():
    dm = DensityMatrix(np.eye(4) / 4)
    result = dm.reset(qargs=[0])
    assert result.data.shape == (4, 4)

def test_from_label_multi_s0_65():
    dm = DensityMatrix.from_label('01')
    assert dm.data.shape == (4, 4)

def test_from_label_plus_minus_s0_66():
    dm = DensityMatrix.from_label('+')
    assert np.allclose(dm.data, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    dm_minus = DensityMatrix.from_label('-')
    assert np.allclose(dm_minus.data, np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex))

def test_from_int_single_qubit_s0_67():
    dm = DensityMatrix.from_int(1, 2)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_int_dims_tuple_s0_68():
    dm = DensityMatrix.from_int(0, (2, 2))
    assert dm.data.shape == (4, 4)
    assert np.isclose(dm.data[0, 0], 1.0)

def test_from_int_dims_list_s0_69():
    dm = DensityMatrix.from_int(3, [2, 2])
    assert np.isclose(dm.data[3, 3], 1.0)

def test_from_instruction_gate_s0_70():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix.from_instruction(qc.to_instruction())
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_instruction_circuit_s0_71():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_instruction_reset_s0_72():
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.reset(0)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_from_instruction_barrier_s0_73():
    qc = QuantumCircuit(1)
    qc.barrier(0)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_to_dict_returns_dict_s0_74():
    dm = DensityMatrix([[1, 0], [0, 0]])
    d = dm.to_dict()
    assert isinstance(d, dict)

def test_to_dict_with_decimals_s0_75():
    dm = DensityMatrix([[0.3333333, 0], [0, 0.6666667]])
    d = dm.to_dict(decimals=2)
    assert isinstance(d, dict)

def test_to_statevector_pure_s0_76():
    dm = DensityMatrix([[1, 0], [0, 0]])
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(np.abs(sv.data), [1, 0])

def test_to_statevector_non_hermitian_raises_s0_77():
    dm = DensityMatrix([[1, 1], [0, 0]])
    with pytest.raises(QiskitError, match='Not a valid density matrix'):
        dm.to_statevector()

def test_to_statevector_mixed_raises_s0_78():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError, match='not a pure state'):
        dm.to_statevector()

def test_to_statevector_custom_tolerances_s0_79():
    dm = DensityMatrix([[1, 0], [0, 0]])
    sv = dm.to_statevector(atol=1e-08, rtol=1e-08)
    assert isinstance(sv, Statevector)

def test_partial_transpose_single_qubit_s0_80():
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm.partial_transpose([0])
    assert np.allclose(result.data, dm.data)

def test_partial_transpose_two_qubits_s0_81():
    dm = DensityMatrix(np.eye(4) / 4)
    result = dm.partial_transpose([0])
    assert result.data.shape == (4, 4)

def test_partial_transpose_returns_densitymatrix_s0_82():
    dm = DensityMatrix(np.eye(4) / 4)
    result = dm.partial_transpose([1])
    assert isinstance(result, DensityMatrix)

def test_draw_returns_string_s0_83():
    dm = DensityMatrix([[1, 0], [0, 0]])
    out = dm.draw()
    assert isinstance(out, str)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import HGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.operators import Operator, Pauli, SparsePauliOp

def _bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return DensityMatrix(qc)

def _x_instruction():
    qc = QuantumCircuit(1)
    qc.x(0)
    return qc.to_instruction()

def test_init_invalid_data_format_raises_s1_1():
    with pytest.raises(QiskitError):
        DensityMatrix(3.14)

def test_init_invalid_data_format_string_raises_s1_2():
    with pytest.raises(QiskitError):
        DensityMatrix('not a state')

def test_init_invalid_data_format_none_raises_s1_3():
    with pytest.raises(QiskitError):
        DensityMatrix(None)

def test_init_non_square_matrix_raises_s1_4():
    with pytest.raises(QiskitError):
        DensityMatrix(np.array([[1, 0, 0], [0, 1, 0]], dtype=complex))

def test_init_3d_array_raises_s1_5():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 2, 2), dtype=complex))

def test_init_1x1_matrix_s1_6():
    dm = DensityMatrix(np.array([[1.0 + 0j]]))
    assert dm.data.shape == (1, 1)
    assert np.allclose(dm.data, [[1.0]])

def test_init_single_qubit_s1_7():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.data.shape == (2, 2)
    assert dm.dims() == (2,)

def test_init_1d_vector_outer_product_s1_8():
    vec = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(vec)
    assert dm.data.shape == (2, 2)
    assert np.allclose(dm.data, [[1, 0], [0, 0]])

def test_init_1d_vector_superposition_s1_9():
    vec = np.array([1, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(vec)
    expected = np.outer(vec, np.conj(vec))
    assert np.allclose(dm.data, expected)

def test_init_nx1_column_vector_s1_10():
    col = np.array([[1], [0]], dtype=complex)
    dm = DensityMatrix(col)
    assert dm.data.shape == (2,)
    assert np.allclose(dm.data, [1, 0])

def test_init_nx1_column_vector_superposition_s1_11():
    col = np.array([[1], [1]], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(col)
    expected = col.reshape(-1)
    assert np.allclose(dm.data, expected)

def test_init_from_quantum_circuit_s1_12():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix(qc)
    assert np.allclose(dm.data, [[0, 0], [0, 1]])

def test_init_from_instruction_s1_13():
    inst = _x_instruction()
    dm = DensityMatrix(inst)
    assert dm.data.shape == (2, 2)

def test_init_from_operator_s1_14():
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    dm = DensityMatrix(op)
    assert dm.data.shape == (2, 2)

def test_init_from_statevector_s1_15():
    sv = Statevector([1, 0])
    dm = DensityMatrix(sv)
    assert np.allclose(dm.data, [[1, 0], [0, 0]])

def test_init_from_object_with_to_matrix_s1_16():

    class HasToMatrix:

        def to_matrix(self):
            return np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(HasToMatrix())
    assert np.allclose(dm.data, [[1, 0], [0, 0]])

def test_init_dims_tuple_s1_17():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert dm.dims() == (2, 2)

def test_init_dims_list_s1_18():
    dm = DensityMatrix(np.eye(4) / 4, dims=[2, 2])
    assert dm.dims() == (2, 2)

def test_is_valid_trace_not_one_s1_19():
    dm = DensityMatrix(np.array([[2, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_non_hermitian_s1_20():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_non_psd_s1_21():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    assert dm.is_valid() is True
    dm_neg = DensityMatrix(np.array([[1.5, 0], [0, -0.5]], dtype=complex))
    assert dm_neg.is_valid() is False

def test_is_valid_true_s1_22():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is True

def test_is_valid_custom_tolerances_s1_23():
    dm = DensityMatrix(np.array([[1 + 1e-09, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(atol=1e-06, rtol=1e-06) is True

def test_tensor_with_non_densitymatrix_s1_24():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.tensor(np.array([[1, 0], [0, 0]], dtype=complex))
    assert isinstance(result, DensityMatrix)
    assert result.data.shape == (4, 4)

def test_tensor_with_statevector_s1_25():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.tensor(Statevector([1, 0]))
    assert isinstance(result, DensityMatrix)
    assert result.data.shape == (4, 4)

def test_expand_with_non_densitymatrix_s1_26():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.expand(np.array([[1, 0], [0, 0]], dtype=complex))
    assert isinstance(result, DensityMatrix)
    assert result.data.shape == (4, 4)

def test_add_shape_mismatch_raises_s1_27():
    dm1 = DensityMatrix(np.eye(2) / 2)
    dm2 = DensityMatrix(np.eye(4) / 4)
    with pytest.raises(QiskitError):
        dm1._add(dm2)

def test_add_non_densitymatrix_converted_s1_28():
    dm1 = DensityMatrix(np.eye(2) / 2)
    dm2 = DensityMatrix(np.eye(2) / 2)
    result = dm1._add(dm2)
    assert isinstance(result, DensityMatrix)
    assert np.allclose(result.data, np.eye(2))

def test_multiply_non_number_raises_s1_29():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm._multiply('not a number')

def test_multiply_non_number_list_raises_s1_30():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm._multiply([1, 2])

def test_multiply_by_number_s1_31():
    dm = DensityMatrix(np.eye(2) / 2)
    result = dm._multiply(2)
    assert np.allclose(result.data, np.eye(2))

def test_multiply_by_complex_s1_32():
    dm = DensityMatrix(np.eye(2) / 2)
    result = dm._multiply(1j)
    assert np.allclose(result.data, 1j * np.eye(2) / 2)

def test_evolve_invalid_operator_raises_s1_33():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.evolve('not an operator')

def test_evolve_shape_mismatch_raises_s1_34():
    dm = DensityMatrix(np.eye(2) / 2)
    op = Operator(np.eye(4))
    with pytest.raises(QiskitError):
        dm.evolve(op)

def test_evolve_by_operator_s1_35():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    result = dm.evolve(op)
    assert np.allclose(result.data, [[0, 0], [0, 1]])

def test_evolve_by_instruction_s1_36():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.evolve(XGate())
    assert np.allclose(result.data, [[0, 0], [0, 1]])

def test_evolve_by_quantum_circuit_s1_37():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    qc = QuantumCircuit(1)
    qc.x(0)
    result = dm.evolve(qc)
    assert np.allclose(result.data, [[0, 0], [0, 1]])

def test_evolve_with_qargs_s1_38():
    dm = DensityMatrix(np.eye(4) / 4)
    op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    result = dm.evolve(op, qargs=[0])
    assert isinstance(result, DensityMatrix)

def test_expectation_value_pauli_s1_39():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.expectation_value(Pauli('Z')), 1)

def test_expectation_value_pauli_x_s1_40():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.expectation_value(Pauli('X')), 0)

def test_expectation_value_pauli_y_s1_41():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.expectation_value(Pauli('Y')), 0)

def test_expectation_value_pauli_identity_s1_42():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.expectation_value(Pauli('I')), 1)

def test_expectation_value_sparse_pauli_op_s1_43():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    spo = SparsePauliOp(['Z', 'X'], coeffs=[1.0, 0.0])
    assert np.isclose(dm.expectation_value(spo), 1)

def test_expectation_value_operator_s1_44():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    assert np.isclose(dm.expectation_value(op), 1)

def test_expectation_value_convertible_s1_45():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.expectation_value(np.array([[1, 0], [0, -1]], dtype=complex)), 1)

def test_expectation_value_with_qargs_s1_46():
    dm = DensityMatrix(np.eye(4) / 4)
    assert np.isclose(dm.expectation_value(Pauli('Z'), qargs=[0]), 0)

def test_probabilities_basic_s1_47():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    probs = dm.probabilities()
    assert np.allclose(probs, [1, 0])

def test_probabilities_decimals_s1_48():
    dm = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    probs = dm.probabilities(decimals=1)
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_qargs_s1_49():
    dm = DensityMatrix(np.eye(4) / 4)
    probs = dm.probabilities(qargs=[0])
    assert probs.shape == (2,)

def test_probabilities_clipped_s1_50():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    probs = dm.probabilities()
    assert np.all(probs >= 0)
    assert np.all(probs <= 1)

def test_reset_full_s1_51():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm.reset()
    assert np.allclose(result.data, [[1, 0], [0, 0]])

def test_reset_qargs_s1_52():
    dm = DensityMatrix(np.eye(4) / 4)
    result = dm.reset(qargs=[0])
    assert isinstance(result, DensityMatrix)
    assert result.data.shape == (4, 4)

def test_from_label_valid_s1_53():
    dm = DensityMatrix.from_label('0')
    assert np.allclose(dm.data, [[1, 0], [0, 0]])

def test_from_label_invalid_raises_s1_54():
    with pytest.raises(QiskitError):
        DensityMatrix.from_label('A')

def test_from_label_plus_s1_55():
    dm = DensityMatrix.from_label('+')
    assert np.allclose(dm.data, [[0.5, 0.5], [0.5, 0.5]])

def test_from_label_minus_s1_56():
    dm = DensityMatrix.from_label('-')
    assert np.allclose(dm.data, [[0.5, -0.5], [-0.5, 0.5]])

def test_from_label_multi_s1_57():
    dm = DensityMatrix.from_label('01')
    assert dm.data.shape == (4, 4)

def test_from_int_basic_s1_58():
    dm = DensityMatrix.from_int(0, 2)
    assert np.allclose(dm.data, [[1, 0], [0, 0]])

def test_from_int_out_of_range_raises_s1_59():
    with pytest.raises(IndexError):
        DensityMatrix.from_int(4, 2)

def test_from_int_dims_tuple_s1_60():
    dm = DensityMatrix.from_int(1, (2, 2))
    assert dm.data.shape == (4, 4)

def test_from_instruction_gate_s1_61():
    dm = DensityMatrix.from_instruction(XGate())
    assert np.allclose(dm.data, [[0, 0], [0, 1]])

def test_from_instruction_circuit_s1_62():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, [[0, 0], [0, 1]])

def test_from_instruction_with_classical_bits_raises_s1_63():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(QiskitError):
        DensityMatrix.from_instruction(qc)

def test_to_dict_basic_s1_64():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    d = dm.to_dict()
    assert isinstance(d, dict)

def test_to_dict_decimals_s1_65():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    d = dm.to_dict(decimals=2)
    assert isinstance(d, dict)

def test_to_statevector_pure_s1_66():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)

def test_to_statevector_non_hermitian_raises_s1_67():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_to_statevector_mixed_raises_s1_68():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_partial_transpose_basic_s1_69():
    dm = _bell()
    result = dm.partial_transpose([0])
    assert isinstance(result, DensityMatrix)
    assert result.data.shape == dm.data.shape

def test_partial_transpose_all_qargs_s1_70():
    dm = _bell()
    result = dm.partial_transpose([0, 1])
    assert isinstance(result, DensityMatrix)

def test_data_property_s1_71():
    arr = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(arr)
    assert np.allclose(dm.data, arr)

def test_settings_property_s1_72():
    dm = DensityMatrix(np.eye(2) / 2)
    s = dm.settings
    assert 'data' in s
    assert 'dims' in s

def test_array_dunder_s1_73():
    dm = DensityMatrix(np.eye(2) / 2)
    arr = np.array(dm)
    assert arr.shape == (2, 2)

def test_array_dunder_dtype_s1_74():
    dm = DensityMatrix(np.eye(2) / 2)
    arr = np.array(dm, dtype=complex)
    assert arr.dtype == complex

def test_eq_same_s1_75():
    dm1 = DensityMatrix(np.eye(2) / 2)
    dm2 = DensityMatrix(np.eye(2) / 2)
    assert dm1 == dm2

def test_eq_different_s1_76():
    dm1 = DensityMatrix(np.eye(2) / 2)
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm1 != dm2

def test_eq_non_densitymatrix_s1_77():
    dm = DensityMatrix(np.eye(2) / 2)
    assert dm != 'not a density matrix'

def test_repr_s1_78():
    dm = DensityMatrix(np.eye(2) / 2)
    r = repr(dm)
    assert 'DensityMatrix(' in r

def test_conjugate_s1_79():
    dm = DensityMatrix(np.array([[1, 1j], [-1j, 0]], dtype=complex))
    conj = dm.conjugate()
    assert np.allclose(conj.data, np.conj(dm.data))

def test_trace_s1_80():
    dm = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm.trace(), 1)

def test_purity_pure_s1_81():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.purity(), 1)

def test_purity_mixed_s1_82():
    dm = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm.purity(), 0.5)

def test_to_operator_s1_83():
    dm = DensityMatrix(np.eye(2) / 2)
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)

def test_reverse_qargs_s1_84():
    dm = _bell()
    result = dm.reverse_qargs()
    assert isinstance(result, DensityMatrix)
    assert result.data.shape == dm.data.shape

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Instruction
from qiskit.circuit.library import HGate, XGate, Reset, Barrier
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli, SparsePauliOp, Statevector, SuperOp, ScalarOp
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def _bell_dm():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return DensityMatrix(qc)

def _rand_pure_dm(n):
    rng = np.random.default_rng(1234 + n)
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi = psi / np.linalg.norm(psi)
    return DensityMatrix(psi)

def test_init_from_list_and_ndarray_s2_1():
    mat = [[1, 0], [0, 0]]
    dm1 = DensityMatrix(mat)
    assert dm1.data.dtype == complex
    assert np.allclose(dm1.data, np.array(mat, dtype=complex))
    arr = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    dm2 = DensityMatrix(arr)
    assert np.allclose(dm2.data, arr)

def test_init_from_1d_vector_outer_product_s2_2():
    vec = np.array([1, 1j]) / np.sqrt(2)
    dm = DensityMatrix(vec)
    expected = np.outer(vec, np.conj(vec))
    assert np.allclose(dm.data, expected)
    assert dm.is_valid()

def test_init_from_column_vector_s2_3():
    col = np.array([[1], [0]], dtype=complex)
    dm = DensityMatrix(col)
    assert dm.data.shape == (2,)
    assert np.allclose(dm.data, np.array([1, 0], dtype=complex))

def test_init_from_quantum_circuit_s2_4():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix(qc)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_init_from_instruction_s2_5():
    dm = DensityMatrix(XGate())
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_init_from_to_operator_object_s2_6():
    op = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    dm = DensityMatrix(op)
    assert np.allclose(dm.data, op.data)
    assert dm.dims() == op.output_dims()

def test_init_from_to_matrix_object_s2_7():

    class ToMatrix:

        def to_matrix(self):
            return np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    dm = DensityMatrix(ToMatrix())
    assert np.allclose(dm.data, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))

def test_init_invalid_format_raises_s2_8():
    with pytest.raises(QiskitError):
        DensityMatrix(42)

def test_init_non_square_raises_s2_9():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 3), dtype=complex))

def test_init_1x1_matrix_s2_10():
    dm = DensityMatrix(np.array([[1.0 + 0j]]))
    assert dm.data.shape == (1, 1)
    assert dm.is_valid()

def test_init_with_dims_s2_11():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert dm.dims() == (2, 2)

def test_array_interface_s2_12():
    dm = _bell_dm()
    arr = np.array(dm)
    assert np.allclose(arr, dm.data)
    arr2 = np.asarray(dm, dtype=float)
    assert arr2.dtype == float

def test_eq_uses_tolerances_s2_13():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2
    dm3 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert not dm1 == dm3

def test_repr_contains_dims_s2_14():
    dm = _bell_dm()
    r = repr(dm)
    assert 'DensityMatrix(' in r
    assert 'dims=' in r

def test_settings_and_data_s2_15():
    dm = _bell_dm()
    s = dm.settings
    assert set(s.keys()) == {'data', 'dims'}
    assert np.allclose(s['data'], dm.data)
    assert s['dims'] == dm.dims()
    assert dm.data is dm._data

def test_is_valid_true_s2_16():
    assert _bell_dm().is_valid()

def test_is_valid_bad_trace_s2_17():
    dm = DensityMatrix(np.array([[0.25, 0], [0, 0.25]], dtype=complex))
    assert not dm.is_valid()

def test_is_valid_non_hermitian_s2_18():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    assert not dm.is_valid()

def test_is_valid_non_psd_s2_19():
    dm = DensityMatrix(np.array([[1, 2], [2, 1]], dtype=complex))
    assert not dm.is_valid()

def test_to_operator_roundtrip_s2_20():
    dm = _bell_dm()
    op = dm.to_operator()
    assert np.allclose(op.data, dm.data)
    assert op.input_dims() == dm.dims()
    assert op.output_dims() == dm.dims()

def test_conjugate_s2_21():
    dm = DensityMatrix(np.array([[1, 1j], [-1j, 0]], dtype=complex))
    conj = dm.conjugate()
    assert np.allclose(conj.data, np.conj(dm.data))
    assert conj.dims() == dm.dims()

def test_trace_s2_22():
    dm = _bell_dm()
    assert np.isclose(dm.trace(), 1.0)

def test_purity_pure_and_mixed_s2_23():
    dm_pure = _bell_dm()
    assert np.isclose(dm_pure.purity(), 1.0)
    dm_mixed = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm_mixed.purity(), 0.5)

def test_tensor_and_expand_s2_24():
    a = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    b = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    t = a.tensor(b)
    assert np.allclose(t.data, np.kron(a.data, b.data))
    assert t.dims() == (2, 2)
    e = a.expand(b)
    assert np.allclose(e.data, np.kron(b.data, a.data))
    assert e.dims() == (2, 2)

def test_tensor_with_non_densitymatrix_s2_25():
    a = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    t = a.tensor(np.array([[0, 0], [0, 1]], dtype=complex))
    assert t.dims() == (2, 2)

def test_add_densitymatrices_s2_26():
    a = DensityMatrix(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    b = DensityMatrix(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    s = a._add(b)
    assert np.allclose(s.data, np.eye(2))

def test_add_shape_mismatch_raises_s2_27():
    a = DensityMatrix(np.eye(2) / 2)
    b = DensityMatrix(np.eye(4) / 4)
    with pytest.raises(QiskitError):
        a._add(b)

def test_multiply_by_number_s2_28():
    a = DensityMatrix(np.eye(2) / 2)
    m = a._multiply(2)
    assert np.allclose(m.data, np.eye(2))

def test_multiply_non_number_raises_s2_29():
    a = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        a._multiply('not a number')

def test_evolve_operator_full_s2_30():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(XGate())
    out = dm.evolve(op)
    assert np.allclose(out.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_operator_qargs_s2_31():
    dm = DensityMatrix(np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex), dims=(2, 2))
    op = Operator(XGate())
    out = dm.evolve(op, qargs=[1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1
    assert np.allclose(out.data, expected)

def test_evolve_instruction_and_circuit_s2_32():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = dm.evolve(XGate())
    assert np.allclose(out.data, np.array([[0, 0], [0, 1]], dtype=complex))
    qc = QuantumCircuit(1)
    qc.x(0)
    out2 = dm.evolve(qc)
    assert np.allclose(out2.data, out.data)

def test_evolve_quantum_channel_s2_33():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    chan = SuperOp(ScalarOp(2, coeff=0))
    out = dm.evolve(chan)
    assert np.allclose(out.data, np.zeros((2, 2), dtype=complex))

def test_evolve_to_quantumchannel_object_s2_34():

    class ToChannel:

        def __init__(self, chan):
            self._chan = chan

        def to_quantumchannel(self):
            return self._chan
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    chan = SuperOp(ScalarOp(2, coeff=0))
    out = dm.evolve(ToChannel(chan))
    assert np.allclose(out.data, np.zeros((2, 2), dtype=complex))

def test_evolve_convertible_operator_s2_35():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = dm.evolve(np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(out.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_reverse_qargs_roundtrip_s2_36():
    dm = _bell_dm()
    rev = dm.reverse_qargs()
    back = rev.reverse_qargs()
    assert np.allclose(back.data, dm.data)
    assert back.dims() == dm.dims()

def test_reverse_qargs_product_state_s2_37():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex)).tensor(DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex)))
    rev = dm.reverse_qargs()
    expected = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex)).tensor(DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex)))
    assert np.allclose(rev.data, expected.data)

def test_expectation_value_pauli_s2_38():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.expectation_value(Pauli('Z')), 1.0)
    assert np.isclose(dm.expectation_value(Pauli('X')), 0.0)

def test_expectation_value_pauli_identity_branch_s2_39():
    dm = _bell_dm()
    val = dm.expectation_value(Pauli('I'))
    assert np.isclose(val, 1.0)

def test_expectation_value_pauli_with_x_and_qargs_s2_40():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert np.isclose(dm.expectation_value(Pauli('X')), 0.0)
    assert np.isclose(dm.expectation_value(Pauli('Z')), -1.0)

def test_expectation_value_sparse_pauli_op_s2_41():
    dm = _bell_dm()
    spo = SparsePauliOp.from_list([('ZZ', 1.0), ('XX', 1.0)])
    val = dm.expectation_value(spo)
    assert np.isclose(val, 2.0)

def test_expectation_value_operator_s2_42():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    assert np.isclose(dm.expectation_value(op), 1.0)

def test_expectation_value_convertible_s2_43():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    val = dm.expectation_value(np.array([[1, 0], [0, -1]], dtype=complex))
    assert np.isclose(val, 1.0)

def test_probabilities_full_s2_44():
    dm = _bell_dm()
    probs = dm.probabilities()
    assert np.allclose(probs, [0.5, 0, 0, 0.5])

def test_probabilities_with_qargs_s2_45():
    dm = _bell_dm()
    probs = dm.probabilities(qargs=[0])
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_decimals_s2_46():
    dm = DensityMatrix(np.array([[0.3333333, 0], [0, 0.6666667]], dtype=complex))
    probs = dm.probabilities(decimals=2)
    assert np.allclose(probs, [0.33, 0.67])

def test_reset_full_s2_47():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    out = dm.reset()
    assert np.allclose(out.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_from_label_s2_48():
    dm = DensityMatrix.from_label('0')
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))
    dm_plus = DensityMatrix.from_label('+')
    assert np.allclose(dm_plus.data, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    dm_multi = DensityMatrix.from_label('01')
    assert dm_multi.dims() == (2, 2)

def test_from_int_s2_49():
    dm = DensityMatrix.from_int(2, dims=(2, 2))
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 2)

def test_from_instruction_circuit_s2_50():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    assert np.allclose(dm.data, _bell_dm().data)

def test_from_instruction_instruction_s2_51():
    inst = HGate()
    dm = DensityMatrix.from_instruction(inst)
    expected = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    assert np.allclose(dm.data, expected.data)

def test_to_statevector_pure_s2_52():
    dm = _bell_dm()
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.isclose(abs(sv.inner(Statevector.from_label('00'))), 1 / np.sqrt(2), atol=1e-06)

def test_to_statevector_non_hermitian_raises_s2_53():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_to_statevector_mixed_raises_s2_54():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_partial_transpose_bell_is_ppt_but_entangled_s2_55():
    dm = _bell_dm()
    pt = dm.partial_transpose([0])
    evals = np.linalg.eigvalsh(pt.data)
    assert np.min(evals) < 0

def test_partial_transpose_product_state_unchanged_s2_56():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex)).tensor(DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex)))
    pt = dm.partial_transpose([0])
    assert np.allclose(pt.data, dm.data)

def test_partial_transpose_dims_preserved_s2_57():
    dm = _bell_dm()
    pt = dm.partial_transpose([1])
    assert pt.dims() == dm.dims()

def test_append_reset_instruction_s2_58():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    out = dm._evolve_instruction(Reset())
    assert np.allclose(out.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_append_barrier_noop_s2_59():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = dm._evolve_instruction(Barrier(1))
    assert np.allclose(out.data, dm.data)

def test_append_instruction_with_definition_s2_60():
    qc = QuantumCircuit(1)
    qc.x(0)
    inst = qc.to_instruction()
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = dm._evolve_instruction(inst)
    assert np.allclose(out.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_append_instruction_no_definition_raises_s2_61():

    class BadInstruction(Instruction):

        def __init__(self):
            super().__init__('bad', 1, 0, [])
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm._evolve_instruction(BadInstruction())

def test_append_instruction_classical_bits_raises_s2_62():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    inst = qc.to_instruction()
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm._evolve_instruction(inst)

def test_roundtrip_tensor_expand_reverse_s2_63():
    a = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    b = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    t = a.tensor(b)
    e = b.expand(a)
    assert np.allclose(t.data, e.data)
    assert np.allclose(t.reverse_qargs().reverse_qargs().data, t.data)

def test_roundtrip_evolve_adjoint_s2_64():
    dm = _rand_pure_dm(1)
    op = Operator(HGate())
    out = dm.evolve(op)
    back = out.evolve(op.adjoint())
    assert np.allclose(back.data, dm.data, atol=1e-10)

def test_roundtrip_statevector_densitymatrix_s2_65():
    sv = Statevector([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])
    dm = DensityMatrix(sv)
    sv2 = dm.to_statevector()
    assert np.allclose(dm.data, DensityMatrix(sv2).data, atol=1e-10)

def test_roundtrip_to_operator_and_back_s2_66():
    dm = _rand_pure_dm(2)
    op = dm.to_operator()
    dm2 = DensityMatrix(op)
    assert np.allclose(dm.data, dm2.data)

def test_roundtrip_from_int_probabilities_s2_67():
    for i in range(4):
        dm = DensityMatrix.from_int(i, dims=(2, 2))
        probs = dm.probabilities()
        expected = np.zeros(4)
        expected[i] = 1
        assert np.allclose(probs, expected)

def test_draw_default_s2_68():
    dm = _bell_dm()
    out = dm.draw()
    assert isinstance(out, str)
