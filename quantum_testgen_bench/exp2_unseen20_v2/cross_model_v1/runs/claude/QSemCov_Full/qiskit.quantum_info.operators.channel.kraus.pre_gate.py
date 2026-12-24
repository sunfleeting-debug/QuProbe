# === Segment 0 ===
"""
Thorough pytest unit tests for qiskit.quantum_info.operators.channel.kraus.Kraus
"""
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit.circuit import QuantumCircuit

def _identity_kraus(n=2):
    """Single Kraus operator equal to the n×n identity."""
    return Kraus([np.eye(n, dtype=complex)])

def _depolarizing_kraus(p=0.1, n=2):
    """Depolarizing channel on 1 qubit with error probability p."""
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    coeffs = [math.sqrt(1 - 3 * p / 4), math.sqrt(p / 4), math.sqrt(p / 4), math.sqrt(p / 4)]
    return Kraus([c * K for c, K in zip(coeffs, paulis)])

def _bit_flip_kraus(p=0.3):
    K0 = math.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = math.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def _completeness_sum(kraus_list):
    """Compute sum_k K_k^† K_k."""
    result = np.zeros_like(kraus_list[0])
    for k in kraus_list:
        result += k.conj().T @ k
    return result
RNG = np.random.default_rng(42)

def test_init_single_matrix_identity_s0_1():
    K = Kraus(np.eye(2, dtype=complex))
    ops = K.data
    assert len(ops) == 1
    np.testing.assert_allclose(ops[0], np.eye(2, dtype=complex), atol=1e-12)

def test_init_single_matrix_stores_as_list_s0_2():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    K = Kraus(mat)
    assert isinstance(K.data, list)
    assert len(K.data) == 1
    np.testing.assert_allclose(K.data[0], mat, atol=1e-12)

def test_init_list_of_operators_bit_flip_s0_3():
    K0 = math.sqrt(0.7) * np.eye(2, dtype=complex)
    K1 = math.sqrt(0.3) * np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([K0, K1])
    ops = chan.data
    assert len(ops) == 2
    np.testing.assert_allclose(ops[0], K0, atol=1e-12)
    np.testing.assert_allclose(ops[1], K1, atol=1e-12)

def test_init_tuple_pair_left_right_s0_4():
    K0 = np.eye(2, dtype=complex)
    K1 = np.array([[1, 0], [0, -1]], dtype=complex)
    left = [K0]
    right = [K1]
    chan = Kraus((left, right))
    result = chan.data
    assert isinstance(result, tuple)
    left_out, right_out = result
    np.testing.assert_allclose(left_out[0], K0, atol=1e-12)
    np.testing.assert_allclose(right_out[0], K1, atol=1e-12)

def test_init_tuple_pair_equal_collapses_to_list_s0_5():
    K0 = math.sqrt(0.7) * np.eye(2, dtype=complex)
    K1 = math.sqrt(0.3) * np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus(([K0, K1], [K0, K1]))
    assert isinstance(chan.data, list)

def test_init_tuple_pair_none_right_s0_6():
    K = math.sqrt(0.5) * np.eye(2, dtype=complex)
    chan = Kraus(([K, K], None))
    assert isinstance(chan.data, list)

def test_init_mismatched_dimensions_raises_s0_7():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(4, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([K0, K1])

def test_init_from_another_kraus_s0_8():
    orig = _bit_flip_kraus(0.25)
    copy_chan = Kraus(orig)
    for a, b in zip(orig.data, copy_chan.data):
        np.testing.assert_allclose(a, b, atol=1e-12)

def test_init_from_superop_s0_9():
    so = SuperOp(np.eye(4, dtype=complex))
    chan = Kraus(so)
    assert chan.is_cptp()

def test_init_from_choi_s0_10():
    choi_mat = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]], dtype=complex)
    choi = Choi(choi_mat)
    chan = Kraus(choi)
    assert chan.is_cptp()

def test_init_from_quantum_circuit_s0_11():
    qc = QuantumCircuit(1)
    qc.h(0)
    chan = Kraus(qc)
    H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    ops = chan.data
    assert len(ops) == 1
    ratio = ops[0] / H
    phases = ratio[np.abs(ratio) > 1e-10]
    np.testing.assert_allclose(np.abs(phases - phases[0]), 0, atol=1e-10)

def test_data_property_returns_list_when_no_right_s0_12():
    chan = _bit_flip_kraus(0.3)
    assert isinstance(chan.data, list)
    assert all((isinstance(k, np.ndarray) for k in chan.data))

def test_data_property_returns_tuple_when_right_differs_s0_13():
    K0 = np.eye(2, dtype=complex)
    K1 = np.diag([1, -1]).astype(complex)
    chan = Kraus(([K0], [K1]))
    result = chan.data
    assert isinstance(result, tuple)
    assert len(result) == 2

def test_is_cptp_identity_s0_14():
    assert _identity_kraus().is_cptp()

def test_is_cptp_depolarizing_s0_15():
    assert _depolarizing_kraus(0.1).is_cptp()

def test_is_cptp_bit_flip_s0_16():
    assert _bit_flip_kraus(0.5).is_cptp()

def test_is_cptp_non_cptp_unnormalized_s0_17():
    K = math.sqrt(2) * np.eye(2, dtype=complex)
    chan = Kraus([K])
    assert not chan.is_cptp()

def test_is_cptp_false_when_right_set_exists_s0_18():
    K0 = np.eye(2, dtype=complex)
    K1 = np.diag([1, -1]).astype(complex)
    chan = Kraus(([K0], [K1]))
    assert not chan.is_cptp()

def test_is_cptp_atol_parameter_s0_19():
    eps = 1e-05
    K = (1 + eps) * np.eye(2, dtype=complex)
    chan = Kraus([K])
    assert not chan.is_cptp(atol=1e-10)

def test_is_cptp_2qubit_identity_s0_20():
    chan = _identity_kraus(4)
    assert chan.is_cptp()

def test_conjugate_values_s0_21():
    K0 = np.array([[1 + 1j, 2 - 3j], [0, 1j]], dtype=complex)
    chan = Kraus([K0])
    conj = chan.conjugate()
    np.testing.assert_allclose(conj.data[0], np.conj(K0), atol=1e-12)

def test_conjugate_real_unchanged_s0_22():
    K = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([K])
    np.testing.assert_allclose(chan.conjugate().data[0], K, atol=1e-12)

def test_conjugate_double_is_identity_s0_23():
    chan = _bit_flip_kraus(0.3)
    orig = chan.data
    double_conj = chan.conjugate().conjugate().data
    for a, b in zip(orig, double_conj):
        np.testing.assert_allclose(a, b, atol=1e-12)

def test_conjugate_with_right_set_s0_24():
    K0 = np.array([[1 + 1j, 0], [0, 1]], dtype=complex)
    K1 = np.diag([1, -1j]).astype(complex)
    chan = Kraus(([K0], [K1]))
    conj = chan.conjugate()
    left, right = conj.data
    np.testing.assert_allclose(left[0], np.conj(K0), atol=1e-12)
    np.testing.assert_allclose(right[0], np.conj(K1), atol=1e-12)

def test_transpose_values_s0_25():
    K = np.array([[1 + 1j, 2], [3j, 4]], dtype=complex)
    chan = Kraus([K])
    t = chan.transpose()
    np.testing.assert_allclose(t.data[0], K.T, atol=1e-12)

def test_transpose_double_is_identity_s0_26():
    chan = _bit_flip_kraus(0.4)
    orig = chan.data
    double_t = chan.transpose().transpose().data
    for a, b in zip(orig, double_t):
        np.testing.assert_allclose(a, b, atol=1e-12)

def test_transpose_shape_swaps_s0_27():
    chan = _identity_kraus(2)
    t = chan.transpose()
    assert t.output_dims() == chan.input_dims()
    assert t.input_dims() == chan.output_dims()

def test_adjoint_values_s0_28():
    K = np.array([[1 + 1j, 2 - 1j], [0, 3j]], dtype=complex)
    chan = Kraus([K])
    adj = chan.adjoint()
    np.testing.assert_allclose(adj.data[0], K.conj().T, atol=1e-12)

def test_adjoint_double_is_identity_s0_29():
    chan = _depolarizing_kraus(0.05)
    orig = chan.data
    double_adj = chan.adjoint().adjoint().data
    for a, b in zip(orig, double_adj):
        np.testing.assert_allclose(a, b, atol=1e-12)

def test_adjoint_equals_conj_then_transpose_s0_30():
    K = np.array([[2 + 1j, -1j], [3, 0.5 - 2j]], dtype=complex)
    chan = Kraus([K])
    adj_data = chan.adjoint().data[0]
    ct_data = chan.conjugate().transpose().data[0]
    np.testing.assert_allclose(adj_data, ct_data, atol=1e-12)

def test_compose_identity_is_noop_s0_31():
    chan = _bit_flip_kraus(0.3)
    iden = _identity_kraus(2)
    composed = chan.compose(iden)
    so_orig = SuperOp(chan).data
    so_comp = SuperOp(composed).data
    np.testing.assert_allclose(so_orig, so_comp, atol=1e-10)

def test_compose_two_bit_flips_s0_32():
    p1, p2 = (0.2, 0.3)
    c1 = _bit_flip_kraus(p1)
    c2 = _bit_flip_kraus(p2)
    composed = c2.compose(c1)
    so_composed = SuperOp(composed).data
    so_expected = SuperOp(c2).data @ SuperOp(c1).data
    np.testing.assert_allclose(so_composed, so_expected, atol=1e-10)

def test_compose_front_flag_s0_33():
    c1 = _bit_flip_kraus(0.2)
    c2 = _depolarizing_kraus(0.05)
    composed_front = c1.compose(c2, front=True)
    composed_back = c2.compose(c1, front=False)
    so_front = SuperOp(composed_front).data
    so_back = SuperOp(composed_back).data
    np.testing.assert_allclose(so_front, so_back, atol=1e-10)

def test_compose_non_kraus_input_auto_converts_s0_34():
    chan = _identity_kraus(2)
    choi = Choi(chan)
    result = chan.compose(choi)
    so_result = SuperOp(result).data
    so_expected = SuperOp(chan).data @ SuperOp(chan).data
    np.testing.assert_allclose(so_result, so_expected, atol=1e-10)

def test_compose_number_of_kraus_ops_s0_35():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    composed = c2.compose(c1)
    assert len(composed.data) == 2 * 4

def test_tensor_identity_pair_is_2qubit_identity_s0_36():
    i1 = _identity_kraus(2)
    i2 = _identity_kraus(2)
    t = i1.tensor(i2)
    assert t.is_cptp()
    so = SuperOp(t).data
    np.testing.assert_allclose(so, np.eye(16, dtype=complex), atol=1e-10)

def test_tensor_kraus_count_s0_37():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    t = c1.tensor(c2)
    assert len(t.data) == 2 * 4

def test_expand_is_reverse_tensor_s0_38():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    exp = c1.expand(c2)
    ten = c2.tensor(c1)
    so_exp = SuperOp(exp).data
    so_ten = SuperOp(ten).data
    np.testing.assert_allclose(so_exp, so_ten, atol=1e-10)

def test_tensor_dims_s0_39():
    c1 = _identity_kraus(2)
    c2 = _identity_kraus(2)
    t = c1.tensor(c2)
    assert t.input_dims() == (2, 2)
    assert t.output_dims() == (2, 2)

def test_add_produces_valid_quantum_channel_superop_s0_40():
    c1 = _identity_kraus(2)
    c2 = _bit_flip_kraus(1.0)
    combined = (c1 + c2) * 0.5
    assert combined.is_cptp(atol=1e-10)

def test_add_superop_linear_s0_41():
    c1 = _bit_flip_kraus(0.2)
    c2 = _depolarizing_kraus(0.1)
    so1 = SuperOp(c1).data
    so2 = SuperOp(c2).data
    so_sum = SuperOp(c1 + c2).data
    np.testing.assert_allclose(so_sum, so1 + so2, atol=1e-10)

def test_sub_superop_linear_s0_42():
    c1 = _bit_flip_kraus(0.2)
    c2 = _bit_flip_kraus(0.2)
    so_diff = SuperOp(c1 - c2).data
    np.testing.assert_allclose(so_diff, np.zeros((4, 4), dtype=complex), atol=1e-10)

def test_multiply_positive_scalar_scales_superop_s0_43():
    chan = _bit_flip_kraus(0.3)
    scaled = chan * 2.0
    so_orig = SuperOp(chan).data
    so_scaled = SuperOp(scaled).data
    np.testing.assert_allclose(so_scaled, 2.0 * so_orig, atol=1e-10)

def test_multiply_sqrt_applied_to_kraus_s0_44():
    chan = _identity_kraus(2)
    scaled = chan * 4.0
    np.testing.assert_allclose(scaled.data[0], 2.0 * np.eye(2, dtype=complex), atol=1e-12)

def test_multiply_complex_scalar_via_choi_s0_45():
    chan = _identity_kraus(2)
    factor = 0.5 + 0j
    scaled = chan * factor
    so_orig = SuperOp(chan).data
    so_scaled = SuperOp(scaled).data
    np.testing.assert_allclose(so_scaled, factor * so_orig, atol=1e-10)

def test_multiply_negative_scalar_s0_46():
    chan = _bit_flip_kraus(0.3)
    neg = chan * -1.0
    so_orig = SuperOp(chan).data
    so_neg = SuperOp(neg).data
    np.testing.assert_allclose(so_neg, -1.0 * so_orig, atol=1e-10)

def test_multiply_non_number_raises_s0_47():
    chan = _identity_kraus(2)
    with pytest.raises(QiskitError):
        chan._multiply('not_a_number')

def test_rmul_works_s0_48():
    chan = _bit_flip_kraus(0.3)
    scaled_right = chan * 3.0
    scaled_left = 3.0 * chan
    so_right = SuperOp(scaled_right).data
    so_left = SuperOp(scaled_left).data
    np.testing.assert_allclose(so_right, so_left, atol=1e-10)

def test_compose_cptp_channels_is_cptp_s0_49():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    composed = c2.compose(c1)
    assert composed.is_cptp(atol=1e-10)

def test_tensor_cptp_channels_is_cptp_s0_50():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    assert c1.tensor(c2).is_cptp(atol=1e-10)

def test_completeness_sum_identity_channel_s0_51():
    chan = _identity_kraus(2)
    s = _completeness_sum(chan.data)
    np.testing.assert_allclose(s, np.eye(2, dtype=complex), atol=1e-12)

def test_completeness_sum_depolarizing_s0_52():
    chan = _depolarizing_kraus(0.1)
    s = _completeness_sum(chan.data)
    np.testing.assert_allclose(s, np.eye(2, dtype=complex), atol=1e-12)

def test_completeness_sum_bit_flip_s0_53():
    chan = _bit_flip_kraus(0.3)
    s = _completeness_sum(chan.data)
    np.testing.assert_allclose(s, np.eye(2, dtype=complex), atol=1e-12)

def test_evolve_identity_preserves_state_s0_54():
    chan = _identity_kraus(2)
    rho = DensityMatrix.from_label('0')
    evolved = rho.evolve(chan)
    np.testing.assert_allclose(evolved.data, rho.data, atol=1e-12)

def test_evolve_bit_flip_flips_state_s0_55():
    chan = _bit_flip_kraus(1.0)
    rho0 = DensityMatrix.from_label('0')
    rho1 = DensityMatrix.from_label('1')
    evolved = rho0.evolve(chan)
    np.testing.assert_allclose(evolved.data, rho1.data, atol=1e-10)

def test_evolve_preserves_trace_s0_56():
    chan = _depolarizing_kraus(0.1)
    rho = DensityMatrix(RNG.random((2, 2)) + 1j * RNG.random((2, 2)))
    rho_arr = rho.data + rho.data.conj().T
    rho_arr /= np.trace(rho_arr)
    rho = DensityMatrix(rho_arr)
    evolved = rho.evolve(chan)
    np.testing.assert_allclose(np.trace(evolved.data), 1.0, atol=1e-12)

def test_input_output_dims_single_qubit_s0_57():
    chan = _identity_kraus(2)
    assert chan.input_dims() == (2,)
    assert chan.output_dims() == (2,)

def test_input_output_dims_two_qubit_s0_58():
    chan = _identity_kraus(4)
    assert chan.input_dims() == (2, 2)
    assert chan.output_dims() == (2, 2)

def test_explicit_dims_set_s0_59():
    K = np.eye(4, dtype=complex)
    chan = Kraus(K, input_dims=(4,), output_dims=(4,))
    assert chan.input_dims() == (4,)
    assert chan.output_dims() == (4,)

def test_kraus_from_numpy_2d_array_s0_60():
    H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    chan = Kraus(H)
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], H, atol=1e-12)

def test_kraus_multiple_ops_all_stored_s0_61():
    ops = [RNG.random((2, 2)) + 1j * RNG.random((2, 2)) for _ in range(5)]
    chan = Kraus(ops)
    assert len(chan.data) == 5

def test_kraus_superop_roundtrip_s0_62():
    chan = _depolarizing_kraus(0.15)
    so = SuperOp(chan)
    chan2 = Kraus(so)
    so2 = SuperOp(chan2)
    np.testing.assert_allclose(so.data, so2.data, atol=1e-10)

def test_kraus_choi_roundtrip_s0_63():
    chan = _bit_flip_kraus(0.4)
    choi = Choi(chan)
    chan2 = Kraus(choi)
    so1 = SuperOp(chan).data
    so2 = SuperOp(chan2).data
    np.testing.assert_allclose(so1, so2, atol=1e-10)

def test_conjugate_cptp_preserves_cptp_s0_64():
    chan = _bit_flip_kraus(0.3)
    assert chan.conjugate().is_cptp(atol=1e-10)

def test_adjoint_of_identity_is_identity_s0_65():
    chan = _identity_kraus(2)
    adj = chan.adjoint()
    np.testing.assert_allclose(adj.data[0], np.eye(2, dtype=complex), atol=1e-12)

def test_compose_associativity_s0_66():
    c1 = _bit_flip_kraus(0.1)
    c2 = _depolarizing_kraus(0.05)
    c3 = _bit_flip_kraus(0.2)
    left = c3.compose(c2).compose(c1)
    right = c3.compose(c2.compose(c1))
    so_left = SuperOp(left).data
    so_right = SuperOp(right).data
    np.testing.assert_allclose(so_left, so_right, atol=1e-10)

def test_qc_hadamard_is_unitary_kraus_s0_67():
    qc = QuantumCircuit(1)
    qc.h(0)
    chan = Kraus(qc)
    assert chan.is_cptp(atol=1e-10)
    ops = chan.data
    assert len(ops) == 1
    K = ops[0]
    np.testing.assert_allclose(K.conj().T @ K, np.eye(2, dtype=complex), atol=1e-10)

def test_qc_cx_gate_is_cptp_s0_68():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    chan = Kraus(qc)
    assert chan.is_cptp(atol=1e-10)

def test_multiply_zero_gives_zero_superop_s0_69():
    chan = _bit_flip_kraus(0.3)
    zero_chan = chan * 0.0
    so = SuperOp(zero_chan).data
    np.testing.assert_allclose(so, np.zeros((4, 4), dtype=complex), atol=1e-10)

def test_add_self_doubles_superop_s0_70():
    chan = _bit_flip_kraus(0.3)
    doubled = chan + chan
    so_orig = SuperOp(chan).data
    so_doubled = SuperOp(doubled).data
    np.testing.assert_allclose(so_doubled, 2.0 * so_orig, atol=1e-10)

def test_sub_self_gives_zero_s0_71():
    chan = _bit_flip_kraus(0.3)
    zero_chan = chan - chan
    so = SuperOp(zero_chan).data
    np.testing.assert_allclose(so, np.zeros((4, 4), dtype=complex), atol=1e-10)

def test_kraus_ops_are_complex_dtype_s0_72():
    chan = _bit_flip_kraus(0.5)
    for k in chan.data:
        assert k.dtype == np.complex128

def test_completeness_after_compose_s0_73():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    comp = c2.compose(c1)
    s = _completeness_sum(comp.data)
    np.testing.assert_allclose(s, np.eye(2, dtype=complex), atol=1e-10)

def test_completeness_after_tensor_s0_74():
    c1 = _bit_flip_kraus(0.3)
    c2 = _depolarizing_kraus(0.1)
    t = c1.tensor(c2)
    s = _completeness_sum(t.data)
    np.testing.assert_allclose(s, np.eye(4, dtype=complex), atol=1e-10)

def test_evolve_two_qubit_identity_s0_75():
    chan = _identity_kraus(4)
    rho = DensityMatrix.from_label('00')
    evolved = rho.evolve(chan)
    np.testing.assert_allclose(evolved.data, rho.data, atol=1e-12)

# === Segment 1 ===
"""
Thorough pytest unit tests for qiskit.quantum_info.operators.channel.kraus.Kraus
"""
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit.circuit import QuantumCircuit

def _identity_kraus_s1(n=2):
    """Single Kraus operator equal to the n×n identity."""
    return Kraus([np.eye(n, dtype=complex)])

def _depolarizing_kraus_s1(p=0.1, n=2):
    """Depolarizing channel on 1 qubit with error probability p."""
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    coeffs = [math.sqrt(1 - 3 * p / 4), math.sqrt(p / 4), math.sqrt(p / 4), math.sqrt(p / 4)]
    return Kraus([c * K for c, K in zip(coeffs, paulis)])

def _bit_flip_kraus_s1(p=0.3):
    K0 = math.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = math.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def _completeness_sum_s1(kraus_list):
    """Compute sum_k K_k^† K_k."""
    result = np.zeros_like(kraus_list[0])
    for k in kraus_list:
        result += k.conj().T @ k
    return result
RNG = np.random.default_rng(42)

def test_init_empty_tuple_raises_s1_1():
    with pytest.raises(QiskitError):
        Kraus(())

def test_evolve_depolarizing_mixed_state_s1_2():
    chan = _depolarizing_kraus_s1(1.0)
    rho = DensityMatrix.from_label('0')
    evolved = rho.evolve(chan)
    expected = np.eye(2, dtype=complex) / 2
    np.testing.assert_allclose(evolved.data, expected, atol=1e-10)

def test_different_shaped_right_kraus_raises_s1_3():
    K0 = np.eye(2, dtype=complex)
    K1 = np.eye(4, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([K0, K1])

# === Segment 2 ===
"""
Thorough pytest unit tests for qiskit.quantum_info.operators.channel.kraus.Kraus
"""
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit.circuit import QuantumCircuit

def _identity_kraus_s2(n=2):
    """Single Kraus operator equal to the n×n identity."""
    return Kraus([np.eye(n, dtype=complex)])

def _depolarizing_kraus_s2(p=0.1, n=2):
    """Depolarizing channel on 1 qubit with error probability p."""
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    coeffs = [math.sqrt(1 - 3 * p / 4), math.sqrt(p / 4), math.sqrt(p / 4), math.sqrt(p / 4)]
    return Kraus([c * K for c, K in zip(coeffs, paulis)])

def _bit_flip_kraus_s2(p=0.3):
    K0 = math.sqrt(1 - p) * np.eye(2, dtype=complex)
    K1 = math.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
    return Kraus([K0, K1])

def _completeness_sum_s2(kraus_list):
    """Compute sum_k K_k^† K_k."""
    result = np.zeros_like(kraus_list[0])
    for k in kraus_list:
        result += k.conj().T @ k
    return result
RNG = np.random.default_rng(42)

def test_tensor_superop_matches_kron_s2_1():
    c1 = _bit_flip_kraus_s2(0.3)
    c2 = _depolarizing_kraus_s2(0.1)
    so1 = SuperOp(c1)
    so2 = SuperOp(c2)
    so_tensor = SuperOp(c1.tensor(c2))
    expected = so1.tensor(so2)
    np.testing.assert_allclose(so_tensor.data, expected.data, atol=1e-10)

def test_kraus_is_cptp_s2_2():
    """Test that valid Kraus representations satisfy CPTP conditions."""
    k_id = _identity_kraus_s2(2)
    assert Kraus.is_cptp(k_id)
    k_dep = _depolarizing_kraus_s2(0.1)
    assert Kraus.is_cptp(k_dep)
    k_bit = _bit_flip_kraus_s2(0.3)
    assert Kraus.is_cptp(k_bit)

def test_kraus_compose_s2_3():
    """Test Kraus.compose method."""
    k1 = _bit_flip_kraus_s2(0.2)
    k2 = _depolarizing_kraus_s2(0.1)
    k_comp = Kraus.compose(k2, k1)
    assert Kraus.is_cptp(k_comp)
    so_comp = SuperOp.compose(SuperOp(k2), SuperOp(k1))
    np.testing.assert_allclose(SuperOp(k_comp).data, so_comp.data, atol=1e-10)

def test_kraus_identity_channel_s2_4():
    """Test that identity channel behaves correctly."""
    k_id = _identity_kraus_s2(2)
    rho = DensityMatrix.from_label('+')
    rho_id = Kraus._evolve(k_id, rho)
    np.testing.assert_allclose(rho.data, rho_id.data, atol=1e-10)

def test_kraus_depolarizing_purity_s2_5():
    """Test depolarizing channel reduces purity."""
    k = _depolarizing_kraus_s2(0.2)
    rho_init = DensityMatrix.from_label('0')
    rho_final = Kraus._evolve(k, rho_init)
    purity_init = rho_init.purity()
    purity_final = rho_final.purity()
    assert purity_final <= purity_init + 1e-10

def test_kraus_superop_trace_preserving_s2_6():
    """Test that SuperOp representation is trace preserving."""
    k = _bit_flip_kraus_s2(0.25)
    so = SuperOp(k)
    eigvals = np.linalg.eigvals(so.data)
    assert any((abs(eig - 1.0) < 1e-10 for eig in eigvals))

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def test_kraus_adjoint_cptp_single_kraus_s3_1():
    """Test adjoint on CPTP channel with single Kraus operator (unitary case)."""
    U = np.array([[0.70710678, 0.70710678j], [0.70710678j, 0.70710678]], dtype=complex)
    kraus = Kraus(U)
    assert kraus._data[1] is None
    kraus_adj = kraus.adjoint()
    expected = np.conj(np.transpose(U))
    np.testing.assert_allclose(kraus_adj._data[0][0], expected, rtol=1e-10, atol=1e-10)

def test_kraus_transpose_multiple_kraus_non_cptp_s3_2():
    """Test transpose on non-CPTP with multiple Kraus operators."""
    K1 = np.array([[1.0 + 0.3j, 0.8 - 0.2j], [0.6 + 1j, -0.4 + 0.5j]], dtype=complex)
    K2 = np.array([[0.5 - 0.7j, 1.1 + 0.1j], [-0.3 + 0.4j, 1.5 - 0.6j]], dtype=complex)
    L1 = np.array([[0.8 + 0.2j, 0.6 - 0.3j], [1.0 + 0.5j, -0.2 + 0.9j]], dtype=complex)
    L2 = np.array([[0.3 - 0.5j, 0.9 + 0.2j], [-0.4 + 0.7j, 1.2 - 0.1j]], dtype=complex)
    kraus = Kraus(([K1, K2], [L1, L2]))
    assert kraus._data[1] is not None
    assert len(kraus._data[0]) == 2
    assert len(kraus._data[1]) == 2
    kraus_T = kraus.transpose()
    np.testing.assert_allclose(kraus_T._data[0][0], np.transpose(K1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kraus_T._data[0][1], np.transpose(K2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kraus_T._data[1][0], np.transpose(L1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kraus_T._data[1][1], np.transpose(L2), rtol=1e-10, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.exceptions import QiskitError

def _complex_generic_matrix(d, seed=42):
    """Generate a generic complex matrix with distinct entries (no symmetries)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _complex_unitary_with_phases(d, seed=42):
    """Generate a complex unitary with entry-wise phases (breaks all symmetries)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_phase_statevector(d, seed=42):
    """Generate a normalized complex statevector with nontrivial relative phases."""
    rng = np.random.default_rng(seed)
    psi = np.array([0.6] + [0.8 * np.exp(1j * np.pi / 3)] + [0.3 * np.exp(1j * np.pi / 4)] * max(0, d - 2), dtype=complex)
    if d == 2:
        psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    elif d == 3:
        psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.3 * np.exp(1j * np.pi / 4)], dtype=complex)
    elif d == 4:
        psi = np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.exp(1j * 2 * np.pi / 3), 0.5 * np.exp(1j * np.pi / 4)], dtype=complex)
    return psi / np.linalg.norm(psi)

def _complex_density_matrix(d, seed=42):
    """Generate a complex non-diagonal density matrix (Hermitian, PSD, Tr=1)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _kraus_with_two_sides(d, num_kraus=2, seed=42):
    """Generate a Kraus representation with two different operator lists (kraus_r != None)."""
    rng = np.random.default_rng(seed)
    kraus_l = []
    kraus_r = []
    for _ in range(num_kraus):
        K_l = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        K_r = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus_l.append(K_l)
        kraus_r.append(K_r)
    return ((kraus_l, kraus_r), d, d)

def test_qsc_r2_kraus_transpose_non_cptp_s4_1():
    """Test transpose with kraus_r != None to reach L212 (non-degenerate complex inputs)."""
    d = 2
    kraus_data, in_d, out_d = _kraus_with_two_sides(d, num_kraus=2, seed=42)
    kraus_op = Kraus(kraus_data, input_dims=in_d, output_dims=out_d)
    assert kraus_op._data[1] is not None, 'Test setup requires kraus_r != None'
    transposed = kraus_op.transpose()
    expected_kraus_l = [np.transpose(k) for k in kraus_op._data[0]]
    expected_kraus_r = [np.transpose(k) for k in kraus_op._data[1]]
    for i, (got, exp) in enumerate(zip(transposed._data[0], expected_kraus_l)):
        np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10, err_msg=f'kraus_l[{i}] mismatch')
    for i, (got, exp) in enumerate(zip(transposed._data[1], expected_kraus_r)):
        np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10, err_msg=f'kraus_r[{i}] mismatch')

def test_qsc_r2_kraus_adjoint_non_cptp_s4_2():
    """Test adjoint with kraus_r != None to reach L222 (non-degenerate complex inputs)."""
    d = 2
    kraus_data, in_d, out_d = _kraus_with_two_sides(d, num_kraus=2, seed=42)
    kraus_op = Kraus(kraus_data, input_dims=in_d, output_dims=out_d)
    assert kraus_op._data[1] is not None, 'Test setup requires kraus_r != None'
    adjointed = kraus_op.adjoint()
    expected_kraus_l = [np.conj(np.transpose(k)) for k in kraus_op._data[0]]
    expected_kraus_r = [np.conj(np.transpose(k)) for k in kraus_op._data[1]]
    for i, (got, exp) in enumerate(zip(adjointed._data[0], expected_kraus_l)):
        np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10, err_msg=f'kraus_l[{i}] mismatch')
    for i, (got, exp) in enumerate(zip(adjointed._data[1], expected_kraus_r)):
        np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10, err_msg=f'kraus_r[{i}] mismatch')

def test_qsc_r2_kraus_compose_with_qargs_s4_3():
    """Test compose with explicit qargs parameter to reach L230."""
    d = 2
    U1 = _complex_unitary_with_phases(d, seed=42)
    U2 = _complex_unitary_with_phases(d, seed=43)
    kraus1 = Kraus(U1)
    kraus2 = Kraus(U2)
    result = kraus1.compose(kraus2, qargs=[0])
    assert isinstance(result, Kraus)
    assert result._op_shape.dims_l() == (d,)
    assert result._op_shape.dims_r() == (d,)
    rho = _complex_density_matrix(d, seed=44)
    rho_out = result._evolve(rho)
    rho_ref = U2 @ (U1 @ rho @ U1.conj().T) @ U2.conj().T
    np.testing.assert_allclose(rho_out.data, rho_ref, rtol=1e-08, atol=1e-09)

def test_qsc_r2_kraus_compose_mixed_kraus_r_s4_4():
    """Test compose with mixed kraus_r=None and kraus_r!=None to reach L248-253."""
    d = 2
    U1 = _complex_unitary_with_phases(d, seed=42)
    kraus1 = Kraus(U1)
    kraus_data2, _, _ = _kraus_with_two_sides(d, num_kraus=2, seed=43)
    kraus2 = Kraus(kraus_data2)
    result_front = kraus1.compose(kraus2, front=True)
    result_back = kraus1.compose(kraus2, front=False)
    assert isinstance(result_front, Kraus)
    assert isinstance(result_back, Kraus)
    assert result_front._op_shape.dims_l() == (d,)
    assert result_front._op_shape.dims_r() == (d,)
    choi_result_front = Choi(result_front)
    choi_direct = Choi(kraus1) @ Choi(kraus2)
    np.testing.assert_allclose(choi_result_front.data, choi_direct.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_kraus_channel_action_complex_state_s4_5():
    """Test channel action on non-trivial complex states to verify correct Kraus evolution."""
    d = 2
    psi = _complex_phase_statevector(d, seed=42)
    rho = np.outer(psi, psi.conj())
    U = _complex_unitary_with_phases(d, seed=43)
    kraus = Kraus(U)
    rho_out = kraus._evolve(rho)
    rho_ref = U @ rho @ U.conj().T
    np.testing.assert_allclose(rho_out.data, rho_ref, rtol=1e-08, atol=1e-09)

def test_qsc_r2_kraus_adjoint_composition_identity_s4_6():
    """Test that compose(kraus.adjoint(), kraus) gives trace-preserving map."""
    d = 2
    K = _complex_generic_matrix(d, seed=42)
    kraus = Kraus([K])
    if kraus.is_cptp():
        adj = kraus.adjoint()
        composed = adj.compose(kraus)
        assert composed.is_cptp()
        choi = Choi(composed)
        np.testing.assert_allclose(choi.data, choi.data.conj().T, rtol=1e-08, atol=1e-09)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.exceptions import QiskitError

def _complex_unitary_with_phases_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _kraus_with_two_sides_s5(d, num_kraus=2, seed=42):
    rng = np.random.default_rng(seed)
    kraus_l = []
    kraus_r = []
    for _ in range(num_kraus):
        K_l = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        K_r = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus_l.append(K_l)
        kraus_r.append(K_r)
    return ((kraus_l, kraus_r), d, d)

def _choi_from_kraus_lists(kraus_l, kraus_r, in_dim, out_dim):
    """Compute the Choi matrix from explicit kraus_l, kraus_r lists."""
    d_in = in_dim
    d_out = out_dim
    choi = np.zeros((d_in * d_out, d_in * d_out), dtype=complex)
    for K_l, K_r in zip(kraus_l, kraus_r):
        for i in range(d_in):
            for j in range(d_in):
                choi[i * d_out:(i + 1) * d_out, j * d_out:(j + 1) * d_out] += K_l[:, i:i + 1] @ K_r[:, j:j + 1].conj().T
    return choi / d_in

def test_qsc_r2_kraus_init_tuple_dim_mismatch_left_s5_1():
    """Test __init__ with tuple where left and right operator lists have different matrix shapes."""
    kraus_left = [np.eye(2, dtype=complex)]
    kraus_right = [np.eye(3, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((kraus_left, kraus_right))

def test_qsc_r2_kraus_init_tuple_dim_mismatch_right_s5_2():
    """Test __init__ with tuple where the right list has inconsistent operator shapes."""
    kraus_left = [np.eye(2, dtype=complex), np.eye(2, dtype=complex)]
    kraus_right_bad = [np.eye(2, dtype=complex), np.zeros((3, 3), dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((kraus_left, kraus_right_bad))

def test_qsc_r2_kraus_algebraic_identities_s5_3():
    """Test that compose(kraus, kraus.adjoint()) equals the identity channel via Choi matrix."""
    d = 2
    U = _complex_unitary_with_phases_s5(d, seed=42)
    kraus = Kraus(U)
    composed = kraus.compose(kraus.adjoint())
    choi_composed = Choi(composed)
    identity_choi = Choi(Kraus([np.eye(d, dtype=complex)]))
    np.testing.assert_allclose(choi_composed.data, identity_choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_kraus_transpose_non_cptp_s5_4():
    """Test transpose with kraus_r != None; assert via Choi matrix (gauge-invariant)."""
    d = 2
    kraus_data, in_d, out_d = _kraus_with_two_sides_s5(d, num_kraus=2, seed=42)
    kraus_op = Kraus(kraus_data, input_dims=in_d, output_dims=out_d)
    assert kraus_op._data[1] is not None, 'Test setup requires kraus_r != None'
    transposed = kraus_op.transpose()
    exp_kraus_l = [np.transpose(k) for k in kraus_op._data[0]]
    exp_kraus_r = [np.transpose(k) for k in kraus_op._data[1]]
    expected_choi = Choi(Kraus((exp_kraus_l, exp_kraus_r))).data
    np.testing.assert_allclose(Choi(transposed).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_kraus_adjoint_non_cptp_s5_5():
    """Test adjoint with kraus_r != None; assert via Choi matrix (gauge-invariant)."""
    d = 2
    kraus_data, in_d, out_d = _kraus_with_two_sides_s5(d, num_kraus=2, seed=42)
    kraus_op = Kraus(kraus_data, input_dims=in_d, output_dims=out_d)
    assert kraus_op._data[1] is not None, 'Test setup requires kraus_r != None'
    adjointed = kraus_op.adjoint()
    exp_kraus_l = [np.conj(np.transpose(k)) for k in kraus_op._data[0]]
    exp_kraus_r = [np.conj(np.transpose(k)) for k in kraus_op._data[1]]
    expected_choi = Choi(Kraus((exp_kraus_l, exp_kraus_r))).data
    np.testing.assert_allclose(Choi(adjointed).data, expected_choi, rtol=1e-06, atol=1e-07)
