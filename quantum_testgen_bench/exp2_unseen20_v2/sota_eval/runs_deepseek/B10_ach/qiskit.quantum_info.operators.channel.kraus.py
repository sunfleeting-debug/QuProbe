# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator
from qiskit.exceptions import QiskitError

def _identity_kraus():
    return [np.eye(2, dtype=complex)]

def _x_kraus():
    return [np.array([[0, 1], [1, 0]], dtype=complex)]

def _amplitude_damping_kraus(gamma=0.3):
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [k0, k1]

def test_init_from_single_matrix_s0_1_s0_1_s0_1_s0_1_s0_1():
    kraus = Kraus(np.eye(2, dtype=complex))
    assert isinstance(kraus, Kraus)
    assert len(kraus.data) == 1
    np.testing.assert_allclose(kraus.data[0], np.eye(2))

def test_init_from_list_of_matrices_s0_2_s0_2_s0_2_s0_2_s0_2():
    ops = _amplitude_damping_kraus()
    kraus = Kraus(ops)
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], ops[0])
    np.testing.assert_allclose(kraus.data[1], ops[1])

def test_init_from_tuple_left_right_s0_3_s0_3_s0_3_s0_3_s0_3():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, 1j]], dtype=complex)]
    kraus = Kraus((left, right))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_init_from_operator_s0_4_s0_4_s0_4_s0_4_s0_4():
    op = Operator(np.eye(2, dtype=complex))
    kraus = Kraus(op)
    assert isinstance(kraus, Kraus)
    assert len(kraus.data) == 1

def test_init_from_choi_s0_5_s0_5_s0_5_s0_5_s0_5():
    kraus = Kraus(_amplitude_damping_kraus())
    choi = Choi(kraus)
    kraus2 = Kraus(choi)
    assert isinstance(kraus2, Kraus)
    assert kraus2.is_cptp()

def test_init_from_superop_s0_6_s0_6_s0_6_s0_6_s0_6():
    superop = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(superop)
    assert isinstance(kraus, Kraus)
    assert kraus.is_cptp()

def test_init_from_quantum_circuit_s0_7_s0_7_s0_7_s0_7_s0_7():
    qc = QuantumCircuit(1)
    qc.x(0)
    kraus = Kraus(qc)
    assert isinstance(kraus, Kraus)
    assert kraus.is_cptp()

def test_init_with_input_output_dims_s0_8_s0_8_s0_8_s0_8_s0_8():
    kraus = Kraus(np.eye(2, dtype=complex), input_dims=(2,), output_dims=(2,))
    assert kraus.input_dims() == (2,)
    assert kraus.output_dims() == (2,)

def test_init_invalid_input_raises_s0_9_s0_9_s0_9_s0_9_s0_9():
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_init_mismatched_kraus_dimensions_raises_s0_10_s0_10_s0_10_s0_10_s0_10():
    with pytest.raises(QiskitError):
        Kraus([np.eye(2, dtype=complex), np.eye(4, dtype=complex)])

def test_data_returns_list_for_cptp_s0_11_s0_11_s0_11_s0_11_s0_11():
    kraus = Kraus(_amplitude_damping_kraus())
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 2

def test_data_returns_tuple_for_non_cptp_s0_12_s0_12_s0_12_s0_12_s0_12():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, 1j]], dtype=complex)]
    kraus = Kraus((left, right))
    data = kraus.data
    assert isinstance(data, tuple)

def test_is_cptp_true_for_identity_s0_13_s0_13_s0_13_s0_13_s0_13():
    kraus = Kraus(_identity_kraus())
    assert kraus.is_cptp() is True

def test_is_cptp_true_for_amplitude_damping_s0_14_s0_14_s0_14_s0_14_s0_14():
    kraus = Kraus(_amplitude_damping_kraus())
    assert kraus.is_cptp() is True

def test_is_cptp_false_for_non_cptp_s0_15_s0_15_s0_15_s0_15_s0_15():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, 1j]], dtype=complex)]
    kraus = Kraus((left, right))
    assert kraus.is_cptp() is False

def test_is_cptp_with_tolerances_s0_16_s0_16_s0_16_s0_16_s0_16():
    kraus = Kraus(_identity_kraus())
    assert kraus.is_cptp(atol=1e-08, rtol=1e-08) is True

def test_conjugate_s0_17_s0_17_s0_17_s0_17_s0_17():
    kraus = Kraus(_amplitude_damping_kraus())
    conj = kraus.conjugate()
    assert isinstance(conj, Kraus)
    for orig, new in zip(kraus.data, conj.data):
        np.testing.assert_allclose(new, np.conj(orig))

def test_transpose_s0_18_s0_18_s0_18_s0_18_s0_18():
    kraus = Kraus(_amplitude_damping_kraus())
    trans = kraus.transpose()
    assert isinstance(trans, Kraus)
    for orig, new in zip(kraus.data, trans.data):
        np.testing.assert_allclose(new, np.transpose(orig))

def test_adjoint_s0_19_s0_19_s0_19_s0_19_s0_19():
    kraus = Kraus(_amplitude_damping_kraus())
    adj = kraus.adjoint()
    assert isinstance(adj, Kraus)
    for orig, new in zip(kraus.data, adj.data):
        np.testing.assert_allclose(new, np.conj(np.transpose(orig)))

def test_adjoint_of_identity_is_identity_s0_20_s0_20_s0_20_s0_20_s0_20():
    kraus = Kraus(_identity_kraus())
    adj = kraus.adjoint()
    np.testing.assert_allclose(adj.data[0], np.eye(2))

def test_compose_with_kraus_s0_21_s0_21_s0_21_s0_21_s0_21():
    a = Kraus(_identity_kraus())
    b = Kraus(_x_kraus())
    result = a.compose(b)
    assert isinstance(result, Kraus)
    assert result.is_cptp()

def test_compose_with_matrix_s0_22_s0_22_s0_22_s0_22_s0_22():
    a = Kraus(_identity_kraus())
    result = a.compose(np.eye(2, dtype=complex))
    assert isinstance(result, Kraus)

def test_compose_front_s0_23_s0_23_s0_23_s0_23_s0_23():
    a = Kraus(_x_kraus())
    b = Kraus(_identity_kraus())
    result = a.compose(b, front=True)
    assert isinstance(result, Kraus)

def test_compose_with_qargs_s0_24_s0_24_s0_24_s0_24_s0_24():
    a = Kraus(np.eye(4, dtype=complex))
    b = Kraus(np.eye(2, dtype=complex))
    result = a.compose(b, qargs=[0])
    assert isinstance(result, Kraus)

def test_tensor_s0_25_s0_25_s0_25_s0_25_s0_25():
    a = Kraus(_identity_kraus())
    b = Kraus(_x_kraus())
    result = a.tensor(b)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

def test_tensor_with_matrix_s0_26_s0_26_s0_26_s0_26_s0_26():
    a = Kraus(_identity_kraus())
    result = a.tensor(np.eye(2, dtype=complex))
    assert isinstance(result, Kraus)

def test_expand_s0_27_s0_27_s0_27_s0_27_s0_27():
    a = Kraus(_identity_kraus())
    b = Kraus(_x_kraus())
    result = a.expand(b)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2, 2)

def test_add_s0_28_s0_28_s0_28_s0_28_s0_28():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a + b
    assert isinstance(result, Kraus)

def test_sub_s0_29_s0_29_s0_29_s0_29_s0_29():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a - b
    assert isinstance(result, Kraus)

def test_multiply_by_scalar_s0_30_s0_30_s0_30_s0_30_s0_30():
    a = Kraus(_identity_kraus())
    result = a * 0.5
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result.data[0], np.sqrt(0.5) * np.eye(2))

def test_multiply_by_negative_scalar_s0_31_s0_31_s0_31_s0_31_s0_31():
    a = Kraus(_identity_kraus())
    result = a * -1.0
    assert isinstance(result, Kraus)

def test_multiply_by_complex_scalar_s0_32_s0_32_s0_32_s0_32_s0_32():
    a = Kraus(_identity_kraus())
    result = a * 1j
    assert isinstance(result, Kraus)

def test_multiply_by_non_number_raises_s0_33_s0_33_s0_33_s0_33_s0_33():
    a = Kraus(_identity_kraus())
    with pytest.raises(QiskitError):
        a._multiply('not a number')

def test_evolve_statevector_s0_34_s0_34_s0_34_s0_34_s0_34():
    from qiskit.quantum_info.states import Statevector
    kraus = Kraus(_identity_kraus())
    state = Statevector([1, 0])
    result = kraus._evolve(state)
    assert result is not None

def test_evolve_density_matrix_s0_35_s0_35_s0_35_s0_35_s0_35():
    from qiskit.quantum_info.states import DensityMatrix
    kraus = Kraus(_amplitude_damping_kraus())
    state = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = kraus._evolve(state)
    assert result is not None

def test_roundtrip_choi_s0_36_s0_36_s0_36_s0_36_s0_36():
    kraus = Kraus(_amplitude_damping_kraus())
    choi = Choi(kraus)
    kraus2 = Kraus(choi)
    assert kraus2.is_cptp()
    assert len(kraus2.data) == len(kraus.data)

def test_roundtrip_superop_s0_37_s0_37_s0_37_s0_37_s0_37():
    kraus = Kraus(_amplitude_damping_kraus())
    superop = SuperOp(kraus)
    kraus2 = Kraus(superop)
    assert kraus2.is_cptp()

def test_roundtrip_operator_s0_38_s0_38_s0_38_s0_38_s0_38():
    kraus = Kraus(_x_kraus())
    op = Operator(kraus)
    kraus2 = Kraus(op)
    assert isinstance(kraus2, Kraus)
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator
from qiskit.exceptions import QiskitError

def _identity_kraus_s1():
    return Kraus([np.eye(2, dtype=complex)])

def test_init_single_matrix_ndarray_s1_1_s0_39_s0_39_s0_39_s0_39():
    kraus = Kraus(np.eye(2, dtype=complex))
    assert len(kraus.data) == 1
    assert np.allclose(kraus.data[0], np.eye(2))

def test_init_list_of_matrices_s1_2_s0_40_s0_40_s0_40_s0_40():
    mats = [np.eye(2, dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    kraus = Kraus(mats)
    assert len(kraus.data) == 2

def test_init_tuple_with_none_right_s1_3_s0_41_s0_41_s0_41_s0_41():
    mats = [np.eye(2, dtype=complex)]
    kraus = Kraus((mats, None))
    assert len(kraus.data) == 1

def test_init_tuple_with_right_operators_s1_4_s0_42_s0_42_s0_42_s0_42():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    assert isinstance(kraus.data, tuple)
    assert len(kraus.data) == 2

def test_init_mismatched_dimensions_raises_s1_5_s0_43_s0_43_s0_43_s0_43():
    mats = [np.eye(2, dtype=complex), np.eye(4, dtype=complex)]
    with pytest.raises(QiskitError):
        Kraus(mats)

def test_init_mismatched_right_dimensions_raises_s1_6_s0_44_s0_44_s0_44_s0_44():
    left = [np.eye(2, dtype=complex)]
    right = [np.eye(4, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((left, right))

def test_init_invalid_input_raises_s1_7_s0_45_s0_45_s0_45_s0_45():
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_init_empty_list_raises_s1_8_s0_46_s0_46_s0_46_s0_46():
    with pytest.raises(QiskitError):
        Kraus([])

def test_init_from_quantum_circuit_s1_9_s0_47_s0_47_s0_47_s0_47():
    qc = QuantumCircuit(1)
    qc.x(0)
    kraus = Kraus(qc)
    assert isinstance(kraus, Kraus)

def test_init_from_operator_s1_10_s0_48_s0_48_s0_48_s0_48():
    op = Operator(np.eye(2, dtype=complex))
    kraus = Kraus(op)
    assert len(kraus.data) == 1

def test_init_from_choi_s1_11_s0_49_s0_49_s0_49_s0_49():
    choi = Choi(np.eye(4, dtype=complex))
    kraus = Kraus(choi)
    assert isinstance(kraus, Kraus)

def test_init_from_superop_s1_12_s0_50_s0_50_s0_50_s0_50():
    superop = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(superop)
    assert isinstance(kraus, Kraus)

def test_init_with_input_output_dims_s1_13_s0_51_s0_51_s0_51_s0_51():
    kraus = Kraus([np.eye(4, dtype=complex)], input_dims=(2, 2), output_dims=(2, 2))
    assert kraus.input_dims() == (2, 2)
    assert kraus.output_dims() == (2, 2)

def test_data_property_returns_list_when_no_right_s1_14_s0_52_s0_52_s0_52_s0_52():
    kraus = _identity_kraus_s1()
    assert isinstance(kraus.data, list)

def test_data_property_returns_tuple_when_right_present_s1_15_s0_53_s0_53_s0_53_s0_53():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    assert isinstance(kraus.data, tuple)

def test_is_cptp_true_for_identity_s1_16_s0_54_s0_54_s0_54_s0_54():
    kraus = _identity_kraus_s1()
    assert kraus.is_cptp() is True

def test_is_cptp_false_for_non_tp_s1_17_s0_55_s0_55_s0_55_s0_55():
    kraus = Kraus([2 * np.eye(2, dtype=complex)])
    assert kraus.is_cptp() is False

def test_is_cptp_false_when_right_present_s1_18_s0_56_s0_56_s0_56_s0_56():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    assert kraus.is_cptp() is False

def test_is_cptp_with_custom_tolerances_s1_19_s0_57_s0_57_s0_57_s0_57():
    kraus = _identity_kraus_s1()
    assert kraus.is_cptp(atol=1e-08, rtol=1e-08) is True

def test_conjugate_returns_new_object_s1_20_s0_58_s0_58_s0_58_s0_58():
    kraus = _identity_kraus_s1()
    conj = kraus.conjugate()
    assert conj is not kraus
    assert np.allclose(conj.data[0], np.eye(2))

def test_conjugate_with_right_operators_s1_21_s0_59_s0_59_s0_59_s0_59():
    left = [np.array([[1j, 0], [0, 1]], dtype=complex)]
    right = [np.array([[1, 0], [0, 1j]], dtype=complex)]
    kraus = Kraus((left, right))
    conj = kraus.conjugate()
    assert isinstance(conj.data, tuple)
    assert np.allclose(conj.data[0][0], np.conj(left[0]))
    assert np.allclose(conj.data[1][0], np.conj(right[0]))

def test_transpose_swaps_op_shape_s1_22_s0_60_s0_60_s0_60_s0_60():
    kraus = _identity_kraus_s1()
    trans = kraus.transpose()
    assert trans is not kraus
    assert np.allclose(trans.data[0], np.eye(2))

def test_transpose_with_right_operators_s1_23_s0_61_s0_61_s0_61_s0_61():
    left = [np.array([[1, 2], [3, 4]], dtype=complex)]
    right = [np.array([[5, 6], [7, 8]], dtype=complex)]
    kraus = Kraus((left, right))
    trans = kraus.transpose()
    assert np.allclose(trans.data[0][0], left[0].T)
    assert np.allclose(trans.data[1][0], right[0].T)

def test_adjoint_returns_conjugate_transpose_s1_24_s0_62_s0_62_s0_62_s0_62():
    mat = np.array([[1, 1j], [0, 1]], dtype=complex)
    kraus = Kraus([mat])
    adj = kraus.adjoint()
    assert np.allclose(adj.data[0], mat.conj().T)

def test_adjoint_with_right_operators_s1_25_s0_63_s0_63_s0_63_s0_63():
    left = [np.array([[1, 1j], [0, 1]], dtype=complex)]
    right = [np.array([[2, 0], [1j, 1]], dtype=complex)]
    kraus = Kraus((left, right))
    adj = kraus.adjoint()
    assert np.allclose(adj.data[0][0], left[0].conj().T)
    assert np.allclose(adj.data[1][0], right[0].conj().T)

def test_compose_with_kraus_s1_26_s0_64_s0_64_s0_64_s0_64():
    kraus = _identity_kraus_s1()
    composed = kraus.compose(kraus)
    assert isinstance(composed, Kraus)

def test_compose_with_non_kraus_s1_27_s0_65_s0_65_s0_65_s0_65():
    kraus = _identity_kraus_s1()
    composed = kraus.compose(np.eye(2, dtype=complex))
    assert isinstance(composed, Kraus)

def test_compose_with_qargs_s1_28_s0_66_s0_66_s0_66_s0_66():
    kraus = Kraus([np.eye(4, dtype=complex)])
    other = _identity_kraus_s1()
    composed = kraus.compose(other, qargs=[0])
    assert isinstance(composed, Kraus)

def test_compose_front_true_s1_29_s0_67_s0_67_s0_67_s0_67():
    kraus = _identity_kraus_s1()
    composed = kraus.compose(kraus, front=True)
    assert isinstance(composed, Kraus)

def test_compose_with_right_operators_s1_30_s0_68_s0_68_s0_68_s0_68():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    composed = kraus.compose(kraus)
    assert isinstance(composed, Kraus)

def test_tensor_with_kraus_s1_31_s0_69_s0_69_s0_69_s0_69():
    kraus = _identity_kraus_s1()
    tensored = kraus.tensor(kraus)
    assert isinstance(tensored, Kraus)
    assert tensored.input_dims() == (2, 2)

def test_tensor_with_non_kraus_s1_32_s0_70_s0_70_s0_70_s0_70():
    kraus = _identity_kraus_s1()
    tensored = kraus.tensor(np.eye(2, dtype=complex))
    assert isinstance(tensored, Kraus)

def test_tensor_with_right_operators_s1_33_s0_71_s0_71_s0_71_s0_71():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    tensored = kraus.tensor(kraus)
    assert isinstance(tensored, Kraus)

def test_expand_with_kraus_s1_34_s0_72_s0_72_s0_72_s0_72():
    kraus = _identity_kraus_s1()
    expanded = kraus.expand(kraus)
    assert isinstance(expanded, Kraus)

def test_expand_with_non_kraus_s1_35_s0_73_s0_73_s0_73_s0_73():
    kraus = _identity_kraus_s1()
    expanded = kraus.expand(np.eye(2, dtype=complex))
    assert isinstance(expanded, Kraus)

def test_add_with_kraus_s1_36_s0_74_s0_74_s0_74_s0_74():
    kraus = _identity_kraus_s1()
    result = kraus + kraus
    assert isinstance(result, Kraus)

def test_sub_with_kraus_s1_37_s0_75_s0_75_s0_75_s0_75():
    kraus = _identity_kraus_s1()
    result = kraus - kraus
    assert isinstance(result, Kraus)

def test_multiply_by_positive_scalar_s1_38_s0_76_s0_76_s0_76_s0_76():
    kraus = _identity_kraus_s1()
    result = kraus._multiply(4.0)
    assert isinstance(result, Kraus)
    assert np.allclose(result.data[0], 2 * np.eye(2))

def test_multiply_by_zero_s1_39_s0_77_s0_77_s0_77_s0_77():
    kraus = _identity_kraus_s1()
    result = kraus._multiply(0.0)
    assert isinstance(result, Kraus)
    assert np.allclose(result.data[0], np.zeros((2, 2)))

def test_multiply_by_negative_scalar_s1_40_s0_78_s0_78_s0_78_s0_78():
    kraus = _identity_kraus_s1()
    result = kraus._multiply(-1.0)
    assert isinstance(result, Kraus)

def test_multiply_by_complex_scalar_s1_41_s0_79_s0_79_s0_79_s0_79():
    kraus = _identity_kraus_s1()
    result = kraus._multiply(1j)
    assert isinstance(result, Kraus)

def test_multiply_by_non_number_raises_s1_42_s0_80_s0_80_s0_80_s0_80():
    kraus = _identity_kraus_s1()
    with pytest.raises(QiskitError):
        kraus._multiply('not a number')

def test_multiply_with_right_operators_s1_43_s0_81_s0_81_s0_81_s0_81():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    result = kraus._multiply(4.0)
    assert isinstance(result.data, tuple)
    assert np.allclose(result.data[0][0], 2 * np.eye(2))
    assert np.allclose(result.data[1][0], 2 * right[0])

def test_evolve_returns_state_s1_44_s0_82_s0_82_s0_82_s0_82():
    kraus = _identity_kraus_s1()
    state = np.array([1, 0], dtype=complex)
    evolved = kraus._evolve(state)
    assert evolved is not None

def test_init_from_instruction_s1_45_s0_83_s0_83_s0_83_s0_83():
    qc = QuantumCircuit(1)
    qc.h(0)
    instr = qc.to_instruction()
    kraus = Kraus(instr)
    assert isinstance(kraus, Kraus)

def test_init_tuple_with_empty_left_raises_s1_46_s0_84_s0_84_s0_84_s0_84():
    with pytest.raises(QiskitError):
        Kraus(([], None))
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_transpose_with_complex_right_operators_s1_1_s0_85_s0_85_s0_85():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 1j], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    transposed = kraus.transpose()
    expected_right = np.transpose(right[0])
    assert np.allclose(transposed.data[1][0], expected_right)
    assert not np.allclose(transposed.data[1][0], np.conjugate(expected_right))
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_sub_with_kraus_nonzero_result_s1_37_s0_75_s1_1_s0_86_s0_86():
    kraus = Kraus([np.eye(2, dtype=complex)])
    result = kraus - kraus
    assert np.allclose(result.data[0], np.zeros((2, 2)))
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_tensor_order_matters_s1_tensor_mutant_s1_1_s0_87():
    a = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    b = Kraus([np.array([[0, 0], [0, 1]], dtype=complex)])
    result = a.tensor(b)
    expected = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex))
    swapped = np.kron(np.array([[0, 0], [0, 1]], dtype=complex), np.array([[1, 0], [0, 0]], dtype=complex))
    assert not np.allclose(expected, swapped)
    assert np.allclose(result.data[0], expected)
    assert not np.allclose(result.data[0], swapped)

# === Segment 1 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_expand_tensor_order_matters_s1_expand_mutant_s1_1_s1_1():
    a = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    b = Kraus([np.array([[0, 0], [0, 1]], dtype=complex)])
    result = a.expand(b)
    expected = np.kron(np.array([[0, 0], [0, 1]], dtype=complex), np.array([[1, 0], [0, 0]], dtype=complex))
    swapped = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex))
    assert not np.allclose(expected, swapped)
    assert np.allclose(result.data[0], expected)
    assert not np.allclose(result.data[0], swapped)
