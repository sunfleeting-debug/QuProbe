# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate, CXGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli, SparsePauliOp, Statevector
from qiskit.quantum_info.states import DensityMatrix

def test_init_from_matrix_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    mat = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(mat)
    assert np.allclose(dm.data, mat)
    assert dm.dims() == (2,)

def test_init_from_list_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    dm = DensityMatrix([[1, 0], [0, 0]])
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_from_statevector_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    sv = Statevector([1, 0])
    dm = DensityMatrix(sv)
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_from_vector_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    dm = DensityMatrix(np.array([1, 0], dtype=complex))
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_from_column_vector_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    dm = DensityMatrix(np.array([[1], [0]], dtype=complex))
    assert np.allclose(dm.data, np.array([1, 0], dtype=complex))

def test_init_from_operator_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    op = Operator(np.array([[1, 0], [0, 0]], dtype=complex))
    dm = DensityMatrix(op)
    assert np.allclose(dm.data, op.data)

def test_init_invalid_raises_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 3)))

def test_init_invalid_type_raises_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    with pytest.raises(QiskitError):
        DensityMatrix('not a valid input')

def test_init_with_dims_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert dm.dims() == (2, 2)

def test_array_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    arr = np.array(dm)
    assert np.allclose(arr, dm.data)

def test_eq_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm1 == dm2

def test_eq_unequal_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert dm1 != dm2

def test_repr_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    r = repr(dm)
    assert 'DensityMatrix(' in r

def test_settings_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    settings = dm.settings
    assert 'data' in settings
    assert 'dims' in settings
    assert settings['dims'] == (2,)

def test_data_property_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    mat = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(mat)
    assert np.allclose(dm.data, mat)

def test_is_valid_true_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid()

def test_is_valid_false_trace_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    dm = DensityMatrix(np.array([[2, 0], [0, 0]], dtype=complex))
    assert not dm.is_valid()

def test_is_valid_false_non_hermitian_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    assert not dm.is_valid()

def test_to_operator_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)

def test_conjugate_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    dm = DensityMatrix(np.array([[1, 1j], [-1j, 0]], dtype=complex))
    conj = dm.conjugate()
    assert np.allclose(conj.data, np.conj(dm.data))

def test_trace_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.trace(), 1)

def test_purity_pure_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(dm.purity(), 1)

def test_purity_mixed_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    dm = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(dm.purity(), 0.5)

def test_tensor_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1.tensor(dm2)
    expected = np.kron(dm1.data, dm2.data)
    assert np.allclose(result.data, expected)
    assert result.dims() == (2, 2)

def test_expand_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1.expand(dm2)
    expected = np.kron(dm2.data, dm1.data)
    assert np.allclose(result.data, expected)

def test_add_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    dm1 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    dm2 = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm1 + dm2
    assert np.allclose(result.data, dm1.data + dm2.data)

def test_multiply_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = 2 * dm
    assert np.allclose(result.data, 2 * dm.data)

def test_multiply_invalid_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm._multiply('not a number')

def test_evolve_operator_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(XGate())
    result = dm.evolve(op)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.allclose(result.data, expected)

def test_evolve_circuit_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    qc = QuantumCircuit(1)
    qc.x(0)
    result = dm.evolve(qc)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.allclose(result.data, expected)

def test_evolve_with_qargs_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    op = Operator(XGate())
    result = dm.evolve(op, qargs=[0])
    assert result.dims() == (2, 2)

def test_reverse_qargs_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = dm.reverse_qargs()
    assert result.dims() == (2, 2)

def test_expectation_value_pauli_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    val = dm.expectation_value(Pauli('Z'))
    assert np.isclose(val, 1)

def test_expectation_value_pauli_x_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    val = dm.expectation_value(Pauli('X'))
    assert np.isclose(val, 0)

def test_expectation_value_sparse_pauli_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    spo = SparsePauliOp(['Z', 'X'], coeffs=[1.0, 0.0])
    val = dm.expectation_value(spo)
    assert np.isclose(val, 1)

def test_expectation_value_operator_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    op = Operator(Pauli('Z'))
    val = dm.expectation_value(op)
    assert np.isclose(val, 1)

def test_probabilities_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    probs = dm.probabilities()
    assert np.allclose(probs, [1, 0])

def test_probabilities_decimals_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    dm = DensityMatrix(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    probs = dm.probabilities(decimals=1)
    assert np.allclose(probs, [0.5, 0.5])

def test_reset_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = dm.reset()
    assert np.allclose(result.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_reset_qargs_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = dm.reset(qargs=[0])
    assert result.dims() == (2, 2)

def test_from_label_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    dm = DensityMatrix.from_label('0')
    assert np.allclose(dm.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_from_label_plus_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    dm = DensityMatrix.from_label('+')
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert np.allclose(dm.data, expected)

def test_from_int_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    dm = DensityMatrix.from_int(1, dims=2)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_int_dims_tuple_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    dm = DensityMatrix.from_int(0, dims=(2, 2))
    assert dm.dims() == (2, 2)
    assert np.isclose(dm.data[0, 0], 1)

def test_from_instruction_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix.from_instruction(qc)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.allclose(dm.data, expected)

def test_to_dict_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    d = dm.to_dict()
    assert isinstance(d, dict)

def test_to_statevector_pure_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(np.abs(sv.data), [1, 0])

def test_to_statevector_mixed_raises_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48():
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_to_statevector_non_hermitian_raises_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49():
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_partial_transpose_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50():
    dm = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = dm.partial_transpose([0])
    assert result.dims() == (2, 2)
    assert np.allclose(result.data, dm.data)

def test_partial_transpose_bell_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51():
    bell = np.zeros((4, 4), dtype=complex)
    bell[0, 0] = 0.5
    bell[0, 3] = 0.5
    bell[3, 0] = 0.5
    bell[3, 3] = 0.5
    dm = DensityMatrix(bell, dims=(2, 2))
    result = dm.partial_transpose([0])
    evals = np.linalg.eigvalsh(result.data)
    assert np.min(evals) < 0

def test_draw_returns_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    out = dm.draw(output='text')
    assert out is not None
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import HGate, XGate, Reset
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector, Pauli, SparsePauliOp
from qiskit.quantum_info.operators.channel import SuperOp
from qiskit.quantum_info.operators.scalar_op import ScalarOp

def _x_instruction():
    qc = QuantumCircuit(1)
    qc.x(0)
    return qc.to_instruction()

def test_init_from_1d_array_creates_pure_state_s1_1_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53():
    vec = np.array([1, 0], dtype=complex)
    rho = DensityMatrix(vec)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.allclose(rho.data, expected)

def test_init_invalid_non_square_raises_s1_2_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 3), dtype=complex))

def test_init_invalid_3d_raises_s1_3_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55():
    with pytest.raises(QiskitError):
        DensityMatrix(np.zeros((2, 2, 2), dtype=complex))

def test_init_invalid_type_raises_s1_4_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56():
    with pytest.raises(QiskitError):
        DensityMatrix('not a valid input')

def test_init_from_quantum_circuit_s1_5_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57():
    qc = QuantumCircuit(1)
    qc.x(0)
    rho = DensityMatrix(qc)
    assert np.allclose(rho.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_init_from_instruction_s1_6_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58():
    inst = _x_instruction()
    rho = DensityMatrix(inst)
    assert np.allclose(rho.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_init_from_operator_s1_7_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59():
    op = Operator(XGate())
    rho = DensityMatrix(op)
    assert np.allclose(rho.data, op.data)

def test_init_from_statevector_s1_8_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60():
    sv = Statevector([1, 0])
    rho = DensityMatrix(sv)
    assert np.allclose(rho.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_init_from_density_matrix_preserves_dims_s1_9_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    assert rho.dims() == (2, 2)

def test_array_returns_copy_with_dtype_s1_10_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62():
    rho = DensityMatrix(np.eye(2) / 2)
    arr = np.array(rho, dtype=np.complex64)
    assert arr.dtype == np.complex64
    assert np.allclose(arr, rho.data)

def test_eq_with_non_density_matrix_returns_false_s1_11_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63():
    rho = DensityMatrix(np.eye(2) / 2)
    assert (rho == 'not a density matrix') is False

def test_eq_with_different_data_returns_false_s1_12_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64():
    rho1 = DensityMatrix(np.eye(2) / 2)
    rho2 = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert (rho1 == rho2) is False

def test_repr_contains_dims_s1_13_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65():
    rho = DensityMatrix(np.eye(2) / 2, dims=(2,))
    text = repr(rho)
    assert 'DensityMatrix(' in text
    assert 'dims=(2,)' in text

def test_settings_roundtrip_s1_14_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    settings = rho.settings
    assert 'data' in settings
    assert settings['dims'] == (2, 2)
    rho2 = DensityMatrix(settings['data'], dims=settings['dims'])
    assert rho == rho2

def test_is_valid_false_for_non_normalized_s1_15_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67():
    rho = DensityMatrix(np.eye(2))
    assert rho.is_valid() is False

def test_is_valid_false_for_non_hermitian_s1_16_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68():
    data = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    assert rho.is_valid() is False

def test_is_valid_true_for_pure_state_s1_17_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert rho.is_valid() is True

def test_is_valid_with_custom_tolerances_s1_18_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70():
    rho = DensityMatrix(np.array([[1.0 + 1e-09, 0], [0, 0]], dtype=complex))
    assert rho.is_valid(atol=1e-06, rtol=1e-06) is True
    assert rho.is_valid(atol=1e-12, rtol=1e-12) is False

def test_to_operator_roundtrip_s1_19_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71():
    rho = DensityMatrix(np.eye(2) / 2)
    op = rho.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, rho.data)

def test_conjugate_returns_conjugate_s1_20_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72():
    data = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    conj = rho.conjugate()
    assert np.allclose(conj.data, np.conj(data))

def test_trace_returns_one_for_valid_state_s1_21_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73():
    rho = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(rho.trace(), 1.0)

def test_purity_of_pure_state_is_one_s1_22_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert np.isclose(rho.purity(), 1.0)

def test_purity_of_maximally_mixed_is_half_s1_23_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75():
    rho = DensityMatrix(np.eye(2) / 2)
    assert np.isclose(rho.purity(), 0.5)

def test_tensor_with_non_density_matrix_input_s1_24_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.tensor(np.array([[1, 0], [0, 0]], dtype=complex))
    assert result.dims() == (2, 2)
    assert np.isclose(result.trace(), 1.0)

def test_expand_with_non_density_matrix_input_s1_25_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.expand(np.array([[1, 0], [0, 0]], dtype=complex))
    assert result.dims() == (2, 2)

def test_add_with_non_density_matrix_input_s1_26_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78():
    rho = DensityMatrix(np.eye(2) / 2)
    result = rho._add(np.eye(2) / 2)
    assert np.allclose(result.data, np.eye(2))

def test_multiply_with_non_number_raises_s1_27_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79():
    rho = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        rho._multiply('not a number')

def test_multiply_by_scalar_s1_28_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80():
    rho = DensityMatrix(np.eye(2) / 2)
    result = rho._multiply(2)
    assert np.allclose(result.data, np.eye(2))

def test_evolve_with_operator_s1_29_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.evolve(Operator(XGate()))
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_with_quantum_circuit_s1_30_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    qc = QuantumCircuit(1)
    qc.x(0)
    result = rho.evolve(qc)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_with_instruction_s1_31_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.evolve(_x_instruction())
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_with_raw_matrix_s1_32_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.evolve(np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_with_qargs_s1_33_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = rho.evolve(Operator(XGate()), qargs=[0])
    assert result.dims() == (2, 2)
    assert np.isclose(result.trace(), 1.0)

def test_reverse_qargs_two_qubits_s1_34_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    reversed_rho = rho.reverse_qargs()
    assert reversed_rho.dims() == (2, 2)
    assert np.allclose(reversed_rho.data, rho.data)

def test_expectation_value_pauli_identity_s1_35_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87():
    rho = DensityMatrix(np.eye(2) / 2)
    val = rho.expectation_value(Pauli('I'))
    assert np.isclose(val, 1.0)

def test_expectation_value_pauli_z_s1_36_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    val = rho.expectation_value(Pauli('Z'))
    assert np.isclose(val, 1.0)

def test_expectation_value_pauli_x_s1_37_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89():
    rho = DensityMatrix(np.array([[1, 1], [1, 1]], dtype=complex) / 2)
    val = rho.expectation_value(Pauli('X'))
    assert np.isclose(val, 1.0)

def test_expectation_value_sparse_pauli_op_s1_38_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    spo = SparsePauliOp(['Z', 'I'], coeffs=[1.0, 0.5])
    val = rho.expectation_value(spo)
    assert np.isclose(val, 1.5)

def test_expectation_value_operator_s1_39_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    val = rho.expectation_value(Operator(Pauli('Z')))
    assert np.isclose(val, 1.0)

def test_expectation_value_with_qargs_s1_40_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    val = rho.expectation_value(Pauli('ZI'), qargs=[0, 1])
    assert np.isclose(val, 0.0)

def test_probabilities_full_system_s1_41_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    probs = rho.probabilities()
    assert np.allclose(probs, [1.0, 0.0])

def test_probabilities_with_decimals_s1_42_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94():
    rho = DensityMatrix(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    probs = rho.probabilities(decimals=1)
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_with_qargs_s1_43_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    probs = rho.probabilities(qargs=[0])
    assert np.allclose(probs, [0.5, 0.5])

def test_reset_full_system_s1_44_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96():
    rho = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    reset_rho = rho.reset()
    assert np.allclose(reset_rho.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_reset_subsystem_s1_45_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    reset_rho = rho.reset(qargs=[0])
    assert reset_rho.dims() == (2, 2)
    assert np.isclose(reset_rho.trace(), 1.0)

def test_from_label_plus_s1_46_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98():
    rho = DensityMatrix.from_label('+')
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert np.allclose(rho.data, expected)

def test_from_label_multi_qubit_s1_47_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99():
    rho = DensityMatrix.from_label('01')
    assert rho.dims() == (2, 2)
    assert np.isclose(rho.trace(), 1.0)

def test_from_int_basic_s1_48_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100():
    rho = DensityMatrix.from_int(1, dims=2)
    assert np.allclose(rho.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_int_multi_qubit_s1_49_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101():
    rho = DensityMatrix.from_int(2, dims=(2, 2))
    assert rho.dims() == (2, 2)
    assert np.isclose(rho.trace(), 1.0)

def test_from_instruction_quantum_circuit_s1_50_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102():
    qc = QuantumCircuit(1)
    qc.x(0)
    rho = DensityMatrix.from_instruction(qc)
    assert np.allclose(rho.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_instruction_instruction_s1_51_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103():
    rho = DensityMatrix.from_instruction(_x_instruction())
    assert np.allclose(rho.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_to_dict_returns_dict_s1_52_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104():
    rho = DensityMatrix(np.eye(2) / 2)
    d = rho.to_dict()
    assert isinstance(d, dict)

def test_to_dict_with_decimals_s1_53_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105():
    rho = DensityMatrix(np.eye(2) / 2)
    d = rho.to_dict(decimals=2)
    assert isinstance(d, dict)

def test_to_statevector_pure_state_s1_54_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = rho.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.isclose(abs(sv.data[0]), 1.0)

def test_to_statevector_non_hermitian_raises_s1_55_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107():
    data = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex)
    rho = DensityMatrix(data)
    with pytest.raises(QiskitError):
        rho.to_statevector()

def test_to_statevector_mixed_state_raises_s1_56_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108():
    rho = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        rho.to_statevector()

def test_to_statevector_with_custom_tolerances_s1_57_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    sv = rho.to_statevector(atol=1e-06, rtol=1e-06)
    assert isinstance(sv, Statevector)

def test_partial_transpose_single_qubit_s1_58_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    pt = rho.partial_transpose([0])
    assert pt.dims() == (2, 2)
    assert np.allclose(pt.data, rho.data)

def test_partial_transpose_bell_state_s1_59_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111():
    bell = np.zeros((4, 4), dtype=complex)
    bell[0, 0] = 0.5
    bell[0, 3] = 0.5
    bell[3, 0] = 0.5
    bell[3, 3] = 0.5
    rho = DensityMatrix(bell, dims=(2, 2))
    pt = rho.partial_transpose([1])
    evals = np.linalg.eigvalsh(pt.data)
    assert np.min(evals) < 0

def test_append_instruction_with_reset_s1_60_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112():
    rho = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    result = rho._evolve_instruction(Reset())
    assert np.allclose(result.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_append_instruction_with_barrier_s1_61_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113():
    from qiskit.circuit.barrier import Barrier
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho._evolve_instruction(Barrier(1))
    assert np.allclose(result.data, rho.data)

def test_append_instruction_with_unknown_raises_s1_62_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114():
    inst = Instruction('unknown', 1, 0, [])
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        rho._evolve_instruction(inst)

def test_evolve_with_superop_channel_s1_63_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    chan = SuperOp(ScalarOp(2, coeff=1))
    result = rho.evolve(chan)
    assert np.allclose(result.data, rho.data)

def test_evolve_with_scalar_op_s1_64_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.evolve(ScalarOp(2, coeff=1))
    assert np.allclose(result.data, rho.data)

def test_evolve_operator_with_qargs_s1_65_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = rho.evolve(Operator(XGate()), qargs=[1])
    assert result.dims() == (2, 2)
    assert np.isclose(result.trace(), 1.0)

def test_draw_returns_something_s1_66_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118():
    rho = DensityMatrix(np.eye(2) / 2)
    out = rho.draw()
    assert out is not None

def test_data_property_returns_ndarray_s1_67_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119():
    rho = DensityMatrix(np.eye(2) / 2)
    assert isinstance(rho.data, np.ndarray)

def test_tensor_preserves_dims_s1_68_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120():
    rho1 = DensityMatrix(np.eye(2) / 2, dims=(2,))
    rho2 = DensityMatrix(np.eye(2) / 2, dims=(2,))
    result = rho1.tensor(rho2)
    assert result.dims() == (2, 2)

def test_expand_preserves_dims_s1_69_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121():
    rho1 = DensityMatrix(np.eye(2) / 2, dims=(2,))
    rho2 = DensityMatrix(np.eye(2) / 2, dims=(2,))
    result = rho1.expand(rho2)
    assert result.dims() == (2, 2)

def test_add_mismatched_dims_raises_s1_70_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122():
    rho1 = DensityMatrix(np.eye(2) / 2, dims=(2,))
    rho2 = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    with pytest.raises(QiskitError):
        rho1._add(rho2)

def test_expectation_value_pauli_with_qargs_s1_71_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    val = rho.expectation_value(Pauli('X'), qargs=[0])
    assert np.isclose(val, 0.0)

def test_expectation_value_pauli_y_s1_72_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124():
    rho = DensityMatrix(np.array([[0.5, -0.5j], [0.5j, 0.5]], dtype=complex))
    val = rho.expectation_value(Pauli('Y'))
    assert np.isclose(val, 1.0)

def test_from_int_zero_s1_73_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125():
    rho = DensityMatrix.from_int(0, dims=2)
    assert np.allclose(rho.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_from_label_zero_s1_74_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126():
    rho = DensityMatrix.from_label('0')
    assert np.allclose(rho.data, np.array([[1, 0], [0, 0]], dtype=complex))

def test_from_label_one_s1_75_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127():
    rho = DensityMatrix.from_label('1')
    assert np.allclose(rho.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_from_label_minus_s1_76_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128():
    rho = DensityMatrix.from_label('-')
    expected = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)
    assert np.allclose(rho.data, expected)

def test_from_label_r_s1_77_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129():
    rho = DensityMatrix.from_label('r')
    expected = np.array([[0.5, -0.5j], [0.5j, 0.5]], dtype=complex)
    assert np.allclose(rho.data, expected)

def test_from_label_l_s1_78_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130():
    rho = DensityMatrix.from_label('l')
    expected = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    assert np.allclose(rho.data, expected)

def test_evolve_with_instruction_definition_s1_79_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131():
    qc = QuantumCircuit(1)
    qc.x(0)
    inst = qc.to_instruction()
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.evolve(inst)
    assert np.allclose(result.data, np.array([[0, 0], [0, 1]], dtype=complex))

def test_evolve_with_instruction_containing_classical_bits_raises_s1_80_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    inst = qc.to_instruction()
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        rho.evolve(inst)

def test_evolve_with_instruction_definition_not_circuit_raises_s1_81_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133():
    inst = Instruction('custom', 1, 0, [])
    inst.definition = 'not a circuit'
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(QiskitError):
        rho.evolve(inst)

def test_reverse_qargs_single_qubit_s1_82_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134():
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    reversed_rho = rho.reverse_qargs()
    assert np.allclose(reversed_rho.data, rho.data)

def test_reverse_qargs_three_qubits_s1_83_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135():
    rho = DensityMatrix(np.eye(8) / 8, dims=(2, 2, 2))
    reversed_rho = rho.reverse_qargs()
    assert reversed_rho.dims() == (2, 2, 2)
    assert np.allclose(reversed_rho.data, rho.data)

def test_partial_transpose_three_qubits_s1_84_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136():
    rho = DensityMatrix(np.eye(8) / 8, dims=(2, 2, 2))
    pt = rho.partial_transpose([0, 2])
    assert pt.dims() == (2, 2, 2)

def test_probabilities_three_qubits_s1_85_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137():
    rho = DensityMatrix(np.eye(8) / 8, dims=(2, 2, 2))
    probs = rho.probabilities()
    assert len(probs) == 8
    assert np.allclose(probs, np.ones(8) / 8)

def test_reset_three_qubits_s1_86_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138():
    rho = DensityMatrix(np.eye(8) / 8, dims=(2, 2, 2))
    reset_rho = rho.reset()
    assert np.isclose(reset_rho.trace(), 1.0)
    assert np.isclose(reset_rho.data[0, 0], 1.0)

def test_expectation_value_identity_operator_s1_87_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139():
    rho = DensityMatrix(np.eye(2) / 2)
    val = rho.expectation_value(Operator(np.eye(2)))
    assert np.isclose(val, 1.0)

def test_to_operator_preserves_dims_s1_88_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    op = rho.to_operator()
    assert op.input_dims() == (2, 2)
    assert op.output_dims() == (2, 2)

def test_conjugate_preserves_dims_s1_89_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    conj = rho.conjugate()
    assert conj.dims() == (2, 2)

def test_multiply_by_complex_scalar_s1_90_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142():
    rho = DensityMatrix(np.eye(2) / 2)
    result = rho._multiply(1j)
    assert np.allclose(result.data, 1j * np.eye(2) / 2)

def test_evolve_with_operator_and_qargs_three_qubits_s1_91_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143():
    rho = DensityMatrix(np.eye(8) / 8, dims=(2, 2, 2))
    result = rho.evolve(Operator(XGate()), qargs=[1])
    assert result.dims() == (2, 2, 2)
    assert np.isclose(result.trace(), 1.0)

def test_from_instruction_with_parameterized_gate_s1_92_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144():
    from qiskit.circuit.library import RXGate
    qc = QuantumCircuit(1)
    qc.append(RXGate(np.pi), [0])
    rho = DensityMatrix.from_instruction(qc)
    assert np.isclose(rho.trace(), 1.0)

def test_init_with_dims_as_list_s1_93_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145():
    rho = DensityMatrix(np.eye(4) / 4, dims=[2, 2])
    assert rho.dims() == (2, 2)

def test_expectation_value_sparse_pauli_op_with_qargs_s1_94_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    spo = SparsePauliOp(['ZI'], coeffs=[1.0])
    val = rho.expectation_value(spo, qargs=[0, 1])
    assert np.isclose(val, 0.0)

def test_evolve_with_quantum_channel_s1_95_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147():
    from qiskit.quantum_info.operators.channel import Kraus
    kraus = Kraus([np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)])
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = rho.evolve(kraus)
    assert np.isclose(result.trace(), 1.0)

def test_evolve_with_instruction_with_qargs_s1_96_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148():
    qc = QuantumCircuit(2)
    qc.x(0)
    inst = qc.to_instruction()
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    result = rho.evolve(inst, qargs=[0, 1])
    assert result.dims() == (2, 2)
    assert np.isclose(result.trace(), 1.0)

def test_to_dict_string_labels_s1_97_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149():
    rho = DensityMatrix(np.eye(2) / 2)
    d = rho.to_dict()
    for key in d:
        assert isinstance(key, str)

def test_probabilities_clipped_to_valid_range_s1_98_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150():
    rho = DensityMatrix(np.eye(2) / 2)
    probs = rho.probabilities()
    assert np.all(probs >= 0)
    assert np.all(probs <= 1)

def test_purity_of_bell_state_s1_99_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151():
    bell = np.zeros((4, 4), dtype=complex)
    bell[0, 0] = 0.5
    bell[0, 3] = 0.5
    bell[3, 0] = 0.5
    bell[3, 3] = 0.5
    rho = DensityMatrix(bell, dims=(2, 2))
    assert np.isclose(rho.purity(), 1.0)

def test_is_valid_bell_state_s1_100_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152():
    bell = np.zeros((4, 4), dtype=complex)
    bell[0, 0] = 0.5
    bell[0, 3] = 0.5
    bell[3, 0] = 0.5
    bell[3, 3] = 0.5
    rho = DensityMatrix(bell, dims=(2, 2))
    assert rho.is_valid() is True

def test_to_statevector_bell_state_s1_101_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153():
    bell = np.zeros((4, 4), dtype=complex)
    bell[0, 0] = 0.5
    bell[0, 3] = 0.5
    bell[3, 0] = 0.5
    bell[3, 3] = 0.5
    rho = DensityMatrix(bell, dims=(2, 2))
    sv = rho.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.isclose(sv.probabilities()[0], 0.5)
    assert np.isclose(sv.probabilities()[3], 0.5)
import numpy as np
from qiskit.quantum_info import DensityMatrix

def test_probabilities_no_renormalization_s1_new_s1_1_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154():
    data = np.diag([0.2, 0.3, 0.1, 0.0]).astype(complex)
    rho = DensityMatrix(data, dims=(2, 2))
    probs = rho.probabilities()
    assert np.isclose(np.sum(probs), 0.6), f'Expected raw probabilities summing to 0.6, got {probs} (sum={np.sum(probs)})'
    assert np.allclose(probs, [0.2, 0.3, 0.1, 0.0])

def test_probabilities_subsystem_no_renormalization_s1_new_s1_2_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155():
    data = np.diag([0.2, 0.3, 0.1, 0.0]).astype(complex)
    rho = DensityMatrix(data, dims=(2, 2))
    probs_q0 = rho.probabilities([0])
    assert np.allclose(probs_q0, [0.3, 0.3]), f'Expected [0.3, 0.3], got {probs_q0}'
import numpy as np
from qiskit.quantum_info import DensityMatrix

def test_to_dict_uses_left_dims_for_rectangular_operator_s1_1_s0_156_s0_156_s0_156_s0_156_s0_156():
    rho = DensityMatrix(np.eye(4) / 4, dims=(2, 2))
    op_shape = rho._op_shape
    op_shape._dims_l = (2, 2)
    op_shape._dims_r = (4,)
    d = rho.to_dict()
    for key in d:
        left, right = key.split('|')
        assert len(left) == 2, f'Expected 2-char left label from dims_l, got {key!r}'
        assert len(right) == 2, f'Expected 2-char right label from dims_l, got {key!r}'
import numpy as np
from qiskit.quantum_info import DensityMatrix

def test_densitymatrix_from_statevector_outer_product_order_s1_1_s0_157_s0_157_s0_157_s0_157():
    vec = np.array([1.0, 1j, 0.0, 0.0], dtype=complex)
    rho = DensityMatrix(vec, dims=(2, 2))
    expected = np.outer(vec, np.conj(vec))
    assert np.allclose(rho.data, expected), f'Expected outer(vec, conj(vec)) but got {rho.data}'
    assert np.isclose(rho.data[0, 1], -1j), f'Expected rho.data[0,1] == -1j, got {rho.data[0, 1]}'
    assert np.isclose(rho.data[1, 0], 1j), f'Expected rho.data[1,0] == 1j, got {rho.data[1, 0]}'
import numpy as np
from qiskit.quantum_info import DensityMatrix
from qiskit.visualization.state_visualization import state_drawer

def test_draw_passes_output_none_explicitly_s1_1_s0_158_s0_158_s0_158(monkeypatch):
    """The original always forwards output=output (even None) to state_drawer.

    The mutant omits the output kwarg when output is None, so state_drawer
    receives no 'output' key at all. We detect this by inspecting the kwargs
    that state_drawer actually receives.
    """
    captured = {}

    def fake_state_drawer(state, output=None, **kwargs):
        captured['output'] = output
        captured['has_output_kwarg'] = 'output' in kwargs or output is not None
        return 'ok'
    sentinel = object()

    def fake_state_drawer_sentinel(state, output=sentinel, **kwargs):
        captured['output_was_passed'] = output is not sentinel
        captured['output_value'] = None if output is sentinel else output
        return 'ok'
    import qiskit.quantum_info.states.densitymatrix as dm_module
    import qiskit.visualization.state_visualization as sv_module
    monkeypatch.setattr(sv_module, 'state_drawer', fake_state_drawer_sentinel)
    rho = DensityMatrix(np.eye(2) / 2)
    result = rho.draw()
    assert result == 'ok'
    assert captured['output_was_passed'] is True, 'draw() must forward output=None explicitly to state_drawer; mutant omits the output kwarg when output is None'
    assert captured['output_value'] is None

def test_draw_passes_output_none_explicitly_with_drawer_args_s1_2_s0_159_s0_159_s0_159(monkeypatch):
    """Same as above but with extra drawer_args to ensure they still flow through."""
    sentinel = object()
    captured = {}

    def fake_state_drawer_sentinel(state, output=sentinel, **kwargs):
        captured['output_was_passed'] = output is not sentinel
        captured['output_value'] = None if output is sentinel else output
        captured['kwargs'] = kwargs
        return 'ok'
    import qiskit.visualization.state_visualization as sv_module
    monkeypatch.setattr(sv_module, 'state_drawer', fake_state_drawer_sentinel)
    rho = DensityMatrix(np.eye(2) / 2)
    result = rho.draw(foo='bar')
    assert result == 'ok'
    assert captured['output_was_passed'] is True, 'draw() must forward output=None explicitly to state_drawer even with drawer_args'
    assert captured['output_value'] is None
    assert captured['kwargs'] == {'foo': 'bar'}
import numpy as np
from qiskit.quantum_info import DensityMatrix

def test_evolve_non_operator_preserves_dims_order_s1_1_s0_160_s0_160():
    """Evolving a DensityMatrix by a non-Operator (e.g. a raw matrix) must
    construct the Operator with output_dims equal to input_dims (not reversed).

    With dims=(2, 3), the mutant reverses output_dims to (3, 2), which makes
    Operator raise a QiskitError due to mismatched input/output dimensions.
    """
    rho = DensityMatrix(np.eye(6) / 6, dims=(2, 3))
    mat = np.eye(6, dtype=complex)
    result = rho.evolve(mat)
    assert isinstance(result, DensityMatrix)
    assert result.dims() == (2, 3)
    assert np.allclose(result.data, rho.data)

def test_evolve_non_operator_asymmetric_dims_s1_2_s0_161_s0_161():
    """Asymmetric dims make the reversed output_dims invalid in the mutant."""
    rho = DensityMatrix(np.eye(6) / 6, dims=(2, 3))
    mat = np.eye(6, dtype=complex)
    result = rho.evolve(mat)
    assert result.dims() == (2, 3)
import numpy as np
from qiskit.quantum_info import DensityMatrix
from qiskit.quantum_info.states import Statevector

def test_to_statevector_uses_atol_not_rtol_for_eigenvalue_filtering_s1_1_s0_162():
    """The eigenvalue filter must use the absolute tolerance `atol`, not `rtol`.

    We construct a pure density matrix whose single non-zero eigenvalue is 1,
    but we pass a large `rtol` and a small `atol`. With the correct code,
    `abs(evals) > atol` keeps exactly one eigenvalue (1.0), so the purity
    check passes and a Statevector is returned.

    With the mutant, `abs(evals) > rtol` is used. Since rtol is large (e.g. 0.5),
    the zero eigenvalues (0.0) are still filtered out, but the non-zero
    eigenvalue 1.0 is kept. However, if we choose rtol > 1, then even the
    eigenvalue 1.0 gets filtered out, leaving zero non-zero eigenvalues, which
    triggers the "Density matrix is not a pure state" error.

    To make the test robust and clearly distinguish atol vs rtol, we pick
    rtol = 2.0 (larger than the eigenvalue 1.0) and atol = 1e-8. The original
    code uses atol and succeeds; the mutant uses rtol and raises QiskitError.
    """
    from qiskit.exceptions import QiskitError
    psi = np.array([1.0, 0.0], dtype=complex)
    rho = DensityMatrix(np.outer(psi, psi.conj()))
    result = rho.to_statevector(atol=1e-08, rtol=2.0)
    assert isinstance(result, Statevector)
    assert np.allclose(np.abs(result.data), np.abs(psi), atol=1e-08)

def test_to_statevector_atol_rtol_independent_parameters_s1_2_s0_163():
    """atol and rtol are independent; the eigenvalue filter must use atol.

    Here we set atol large enough to filter out a small non-zero eigenvalue
    that would otherwise be considered "non-zero", and rtol small. The original
    code uses atol, so the small eigenvalue is filtered out and the state is
    treated as pure. The mutant uses rtol (small), so the small eigenvalue is
    kept, resulting in more than one non-zero eigenvalue and a QiskitError.
    """
    from qiskit.exceptions import QiskitError
    psi = np.array([1.0, 0.0], dtype=complex)
    rho_data = np.outer(psi, psi.conj())
    rho_data[1, 1] = 1e-06
    rho_data[0, 0] = 1.0 - 1e-06
    rho = DensityMatrix(rho_data)
    result = rho.to_statevector(atol=0.001, rtol=1e-12)
    assert isinstance(result, Statevector)
    assert np.allclose(np.abs(result.data), np.abs(psi), atol=0.01)

# === Segment 1 ===
import numpy as np
from qiskit.quantum_info import DensityMatrix, Operator

def test_expectation_value_non_pauli_operator_returns_real_trace_s1_1():
    """The non-Pauli/non-SparsePauliOp path must not conjugate the data.

    We build a density matrix and a non-Hermitian operator whose expectation
    value has a nonzero imaginary part. The original code returns the trace
    directly; the mutant returns its complex conjugate, flipping the sign of
    the imaginary part.
    """
    rho = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    op = Operator(np.array([[1j, 0.0], [0.0, 0.0]], dtype=complex))
    result = rho.expectation_value(op)
    assert np.isclose(result, 0.5j)
    assert np.isclose(result.imag, 0.5)
