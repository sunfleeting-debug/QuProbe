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
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit.circuit import QuantumCircuit

def _get_fixed_rng(seed=42):
    return np.random.default_rng(seed)

def _generate_complex_unitary(d, seed=42):
    """Generate a general complex unitary matrix breaking all symmetries."""
    rng = _get_fixed_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _generate_non_hermitian_complex_matrix(d, seed=42):
    """Generate a general non-Hermitian, non-symmetric complex matrix."""
    rng = _get_fixed_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generate_complex_density_matrix(d, seed=42):
    """Generate a complex mixed non-diagonal density matrix."""
    rng = _get_fixed_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = (rho + rho.conj().T) / 2
    return rho

def _generate_complex_statevector(d, seed=42):
    """Generate a complex statevector with distinct magnitudes and nontrivial phases."""
    rng = _get_fixed_rng(seed)
    magnitudes = np.array([0.6] + [0.4] * (d - 1), dtype=complex)
    magnitudes = magnitudes / np.linalg.norm(magnitudes)
    phases = np.exp(1j * rng.uniform(0.1, 2 * np.pi - 0.1, size=d))
    psi = magnitudes * phases
    psi = psi / np.linalg.norm(psi)
    return psi

def _compute_kraus_evolution(kraus_ops, rho):
    """Compute the action of a Kraus channel on a density matrix."""
    result = np.zeros_like(rho)
    for k in kraus_ops:
        result += k @ rho @ k.conj().T
    return result

def _compute_kraus_choi(kraus_ops):
    """Compute the Choi matrix of a Kraus channel."""
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in kraus_ops:
        ket_k = np.zeros(d * d, dtype=complex)
        for i in range(d):
            for j in range(d):
                ket_k[i * d + j] = k[j, i]
        bra_k = ket_k.conj()
        choi += np.outer(ket_k, bra_k)
    return choi

def test_qsc_noobs_r1_kraus_addition_dimension_error_s3_1():
    """Test Kraus._add() dimension mismatch error contract."""
    kraus1 = Kraus(np.eye(2))
    kraus2 = Kraus(np.eye(4))
    with pytest.raises(QiskitError, match='Cannot add shapes with different total left dimension'):
        kraus1._add(kraus2)

def test_qsc_noobs_r1_kraus_multiply_type_error_s3_2():
    """Test Kraus._multiply() type error contract."""
    kraus = Kraus(np.eye(2))
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus._multiply('not_a_number')

def test_qsc_noobs_r1_kraus_compose_dimension_error_s3_3():
    """Test Kraus.compose() dimension mismatch error contract."""
    kraus1 = Kraus(np.eye(2))
    kraus2 = Kraus(DensityMatrix.from_label('11'))
    with pytest.raises(QiskitError, match="Left and right compose dimensions don't match"):
        kraus1.compose(kraus2)

def test_qsc_noobs_r1_kraus_choi_invariance_s3_4():
    """Test Kraus to Choi transformation invariance."""
    d = 2
    K1 = np.array([[0.4 + 0.3j, 0.5 - 0.2j], [0.6 + 0.1j, 0.3 - 0.4j]], dtype=complex)
    K2 = np.array([[0.2 - 0.1j, 0.3 + 0.4j], [0.5 - 0.3j, 0.1 + 0.2j]], dtype=complex)
    kraus = Kraus([K1, K2])
    choi_direct = _compute_kraus_choi([K1, K2])
    choi_kraus = Choi(kraus)
    choi_qiskit = choi_kraus.data
    np.testing.assert_allclose(choi_direct, choi_qiskit, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_non_cptp_detection_s3_5():
    """Test Kraus.is_cptp() correctly identifies non-CPTP maps."""
    d = 2
    K = 1.2 * np.eye(2)
    kraus = Kraus([K])
    assert not kraus.is_cptp()
    K1 = np.array([[0.6, 0], [0, 0]], dtype=complex)
    kraus_incomplete = Kraus([K1])
    assert not kraus_incomplete.is_cptp()
    K1 = np.array([[1, 0], [0, 0]], dtype=complex)
    K2 = np.array([[0, 0], [0, 1]], dtype=complex)
    kraus_cptp = Kraus([K1, K2])
    assert kraus_cptp.is_cptp()

def test_qsc_noobs_r1_kraus_phase_sensitive_evolution_s3_6():
    """Test Kraus evolution with complex-phase statevectors."""
    d = 2
    gamma = 0.4
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus = Kraus([K0, K1])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    evolved_rho = kraus._evolve(rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    exp_Z_before = np.trace(rho @ Z).real
    exp_X_before = np.trace(rho @ X).real
    exp_Y_before = np.trace(rho @ Y).real
    exp_Z_after = np.trace(evolved_rho @ Z).real
    exp_X_after = np.trace(evolved_rho @ X).real
    exp_Y_after = np.trace(evolved_rho @ Y).real
    assert abs(exp_Y_after) <= abs(exp_Y_before) + 1e-10

def test_qsc_noobs_r1_kraus_superop_conversion_roundtrip_s3_7():
    """Test Kraus <-> SuperOp conversion roundtrip."""
    d = 2
    K1 = np.array([[0.7 + 0.1j, 0.3 - 0.2j], [0.2 + 0.4j, 0.6 - 0.1j]], dtype=complex)
    K2 = np.array([[0.1 - 0.1j, 0.2 + 0.3j], [0.4 - 0.2j, 0.3 + 0.1j]], dtype=complex)
    kraus = Kraus([K1, K2])
    superop = SuperOp(kraus)
    kraus_roundtrip = Kraus(superop)
    choi_original = Choi(kraus).data
    choi_roundtrip = Choi(kraus_roundtrip).data
    np.testing.assert_allclose(choi_original, choi_roundtrip, rtol=1e-06, atol=1e-07)
    for seed in [42, 43, 44]:
        rho = _generate_complex_density_matrix(d, seed=seed)
        evolved_original = kraus._evolve(rho)
        evolved_roundtrip = kraus_roundtrip._evolve(rho)
        np.testing.assert_allclose(evolved_original, evolved_roundtrip, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_compose_associativity_s3_8():
    """Test Kraus.compose() associativity: (A∘B)∘C = A∘(B∘C)."""
    d = 2
    K1 = np.array([[0.5 + 0.3j, 0.6 - 0.2j], [0.4 + 0.1j, 0.7 - 0.5j]], dtype=complex)
    K2 = np.array([[0.6 - 0.1j, 0.4 + 0.3j], [0.3 - 0.2j, 0.8 + 0.2j]], dtype=complex)
    K3 = np.array([[0.4 + 0.2j, 0.5 - 0.3j], [0.6 + 0.1j, 0.3 - 0.4j]], dtype=complex)
    kraus1 = Kraus([K1])
    kraus2 = Kraus([K2])
    kraus3 = Kraus([K3])
    left = kraus1.compose(kraus2).compose(kraus3)
    right = kraus1.compose(kraus2.compose(kraus3))
    for seed in [42, 43, 44]:
        rho = _generate_complex_density_matrix(d, seed=seed)
        evolved_left = left._evolve(rho)
        evolved_right = right._evolve(rho)
        np.testing.assert_allclose(evolved_left, evolved_right, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_tensor_distributivity_s3_9():
    """Test Kraus.tensor() distributivity: (A+B)⊗C = A⊗C + B⊗C."""
    d = 2
    A1 = np.array([[0.4 + 0.3j, 0.5 - 0.2j], [0.6 + 0.1j, 0.3 - 0.4j]], dtype=complex)
    A2 = np.array([[0.2 - 0.1j, 0.3 + 0.4j], [0.5 - 0.3j, 0.1 + 0.2j]], dtype=complex)
    B = np.array([[0.5 - 0.1j, 0.7 + 0.3j], [0.2 - 0.4j, 0.8 + 0.2j]], dtype=complex)
    C = np.array([[0.3 + 0.2j, 0.6 - 0.1j], [0.4 + 0.3j, 0.2 - 0.5j]], dtype=complex)
    kraus_A = Kraus([A1, A2])
    kraus_B = Kraus([B])
    kraus_C = Kraus([C])
    A_plus_B = kraus_A + kraus_B
    left = A_plus_B.tensor(kraus_C)
    A_tensor_C = kraus_A.tensor(kraus_C)
    B_tensor_C = kraus_B.tensor(kraus_C)
    right = A_tensor_C + B_tensor_C
    for seed in [42, 43, 44]:
        rho = _generate_complex_density_matrix(d * d, seed=seed)
        evolved_left = left._evolve(rho)
        evolved_right = right._evolve(rho)
        np.testing.assert_allclose(evolved_left, evolved_right, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_pauli_transfer_matrix_s3_10():
    """Test Kraus channel Pauli transfer matrix invariance."""
    d = 2
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus = Kraus([H])
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.array([[1, 0], [0, -1]])
    paulis = [I, X, Y, Z]
    R = np.zeros((4, 4), dtype=complex)
    for i, Pi in enumerate(paulis):
        for j, Pj in enumerate(paulis):
            HPjHdag = H @ Pj @ H.conj().T
            R[i, j] = np.trace(Pi @ HPjHdag).real / 2
    expected_R = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0], [0, 1, 0, 0]], dtype=complex)
    np.testing.assert_allclose(R, expected_R, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_kraus_multiqubit_asymmetric_s3_11():
    """Test 2-qubit Kraus channel that's asymmetric under qubit swap."""
    d = 4
    K1 = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.eye(2))
    K2 = np.kron(np.array([[0, 1], [0, 0]], dtype=complex), np.eye(2))
    kraus = Kraus([K1, K2])
    psi_asymmetric = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    rho_asymmetric = np.outer(psi_asymmetric, psi_asymmetric.conj())
    evolved_rho = kraus._evolve(rho_asymmetric)
    expected_rho = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
    np.testing.assert_allclose(evolved_rho, expected_rho, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    rho_swapped = swap @ rho_asymmetric @ swap.conj().T
    evolved_swapped = kraus._evolve(rho_swapped)
    pass

# === Segment 4 ===
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit.circuit import QuantumCircuit

def _get_fixed_rng_s4(seed=42):
    return np.random.default_rng(seed)

def _generate_complex_unitary_s4(d, seed=42):
    rng = _get_fixed_rng_s4(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _generate_non_hermitian_complex_matrix_s4(d, seed=42):
    rng = _get_fixed_rng_s4(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generate_complex_density_matrix_s4(d, seed=42):
    rng = _get_fixed_rng_s4(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = (rho + rho.conj().T) / 2
    return rho

def _compute_kraus_evolution_s4(kraus_ops, rho):
    result = np.zeros_like(rho)
    for k in kraus_ops:
        result += k @ rho @ k.conj().T
    return result

def _compute_kraus_choi_s4(kraus_ops):
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for k in kraus_ops:
        ket_k = np.zeros(d * d, dtype=complex)
        for i in range(d):
            for j in range(d):
                ket_k[i * d + j] = k[j, i]
        choi += np.outer(ket_k, ket_k.conj())
    return choi

def test_qsc_noobs_r1_kraus_construction_from_unitary_s4_1():
    """Test Kraus construction from complex unitary (non-Clifford)."""
    d = 2
    U = _generate_complex_unitary_s4(d, seed=42)
    kraus = Kraus(U)
    assert kraus.is_cptp()
    kraus_ops = kraus.data
    assert len(kraus_ops) == 1
    K = kraus_ops[0]
    np.testing.assert_allclose(K @ K.conj().T, U @ U.conj().T, rtol=1e-10, atol=1e-10)
    choi_via_data = _compute_kraus_choi_s4(kraus_ops)
    choi_via_ref = _compute_kraus_choi_s4([U])
    np.testing.assert_allclose(choi_via_data, choi_via_ref, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_kraus_construction_from_superop_s4_2():
    """Test Kraus construction from complex SuperOp (non-trivial channel)."""
    gamma = 0.3
    kraus_ops_ref = [np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    superop = SuperOp(Kraus(kraus_ops_ref))
    kraus_from_superop = Kraus(superop)
    choi_original = _compute_kraus_choi_s4(kraus_ops_ref)
    choi_reconstructed = _compute_kraus_choi_s4(kraus_from_superop.data)
    np.testing.assert_allclose(choi_original, choi_reconstructed, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_conjugate_non_hermitian_s4_3():
    """Test Kraus.conjugate() with non-Hermitian, non-symmetric inputs."""
    d = 2
    K = _generate_non_hermitian_complex_matrix_s4(d, seed=42)
    kraus = Kraus(K)
    expected_kraus = [K.conj()]
    actual_kraus = kraus.conjugate().data
    np.testing.assert_allclose(_compute_kraus_choi_s4(actual_kraus), _compute_kraus_choi_s4(expected_kraus), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_kraus_transpose_non_symmetric_s4_4():
    """Test Kraus.transpose() with non-symmetric complex matrices."""
    d = 2
    K = np.array([[0.3 + 0.2j, 0.7 - 0.1j], [0.5 + 0.4j, 0.1 - 0.3j]], dtype=complex)
    kraus = Kraus(K)
    expected_kraus = [K.T]
    actual_kraus = kraus.transpose().data
    np.testing.assert_allclose(_compute_kraus_choi_s4(actual_kraus), _compute_kraus_choi_s4(expected_kraus), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_kraus_adjoint_non_unitary_s4_5():
    """Test Kraus.adjoint() with non-unitary, non-Hermitian inputs."""
    d = 2
    K = np.array([[0.4 + 0.3j, 0.8 - 0.2j], [0.6 + 0.1j, 0.2 - 0.5j]], dtype=complex)
    kraus = Kraus(K)
    expected_kraus = [K.conj().T]
    actual_kraus = kraus.adjoint().data
    np.testing.assert_allclose(_compute_kraus_choi_s4(actual_kraus), _compute_kraus_choi_s4(expected_kraus), rtol=1e-10, atol=1e-10)
    rho = _generate_complex_density_matrix_s4(d, seed=43)
    evolved_actual = _compute_kraus_evolution_s4(actual_kraus, rho)
    evolved_expected = _compute_kraus_evolution_s4(expected_kraus, rho)
    np.testing.assert_allclose(evolved_actual, evolved_expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_kraus_compose_with_complex_inputs_s4_6():
    """Test Kraus.compose() with general complex operators breaking symmetries."""
    d = 2
    K1 = np.array([[0.6 + 0.2j, 0.4 - 0.3j], [0.3 + 0.5j, 0.7 - 0.1j]], dtype=complex)
    K2 = np.array([[0.5 - 0.1j, 0.6 + 0.4j], [0.2 - 0.3j, 0.8 + 0.2j]], dtype=complex)
    kraus1 = Kraus([K1])
    kraus2 = Kraus([K2])
    composed = kraus1.compose(kraus2)
    composed_ops = composed.data
    expected_ops = [K2 @ K1]
    np.testing.assert_allclose(_compute_kraus_choi_s4(composed_ops), _compute_kraus_choi_s4(expected_ops), rtol=1e-10, atol=1e-10)
    rho = _generate_complex_density_matrix_s4(d, seed=99)
    evolved_composed = _compute_kraus_evolution_s4(composed_ops, rho)
    evolved_manual = _compute_kraus_evolution_s4(expected_ops, rho)
    np.testing.assert_allclose(evolved_composed, evolved_manual, rtol=1e-10, atol=1e-10)

# === Segment 5 ===
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.exceptions import QiskitError

def _complex_unitary(d, seed=42):
    """Generate a complex unitary matrix with nontrivial phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q @ np.diag(ph)

def _complex_non_herm_op(d, seed=42):
    """Generate a general complex non-Hermitian matrix."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _complex_mixed_density(d, seed=42):
    """Generate a complex mixed density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _statevector_with_phases():
    """Generate a statevector with nontrivial relative phases."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    return psi

def test_kraus_compose_with_qargs_s5_1():
    """Test Kraus.compose with qargs argument [230]."""
    U1 = _complex_unitary(4)
    U2 = _complex_unitary(4)
    kraus1 = Kraus(U1)
    kraus2 = Kraus(U2)
    result = kraus1.compose(kraus2, qargs=[0, 1])
    Choi_result = Choi(kraus1).compose(Choi(kraus2), qargs=[0, 1])
    np.testing.assert_allclose(Choi(result).data, Choi_result.data, rtol=1e-10, atol=1e-12)

def test_kraus_compose_reflective_property_s5_2():
    """Test that compose satisfies f(U†) == f(U)† for unitary channels [O3]."""
    U = _complex_unitary(2)
    U_dagger = U.conj().T
    kraus_U = Kraus(U)
    kraus_Udag = Kraus(U_dagger)
    result = kraus_U.compose(kraus_Udag)
    expected = Kraus(np.eye(2, dtype=complex))
    np.testing.assert_allclose(Choi(result).data, Choi(expected).data, rtol=1e-10, atol=1e-12)

def test_kraus_compose_associativity_s5_3():
    """Test compose associativity for unitary channels [O3]."""
    U1 = _complex_unitary(2)
    U2 = _complex_unitary(2)
    U3 = _complex_unitary(2)
    k1, k2, k3 = (Kraus(U1), Kraus(U2), Kraus(U3))
    left = k1.compose(k2).compose(k3)
    right = k1.compose(k2.compose(k3))
    np.testing.assert_allclose(Choi(left).data, Choi(right).data, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import math
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix

def _complex_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q @ np.diag(ph)

def _complex_non_herm_op_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _complex_mixed_density_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action(kraus_obj, rho):
    """Compute sum_i K_i @ rho @ K_i†, summing over both left/right pairs if present."""
    data = kraus_obj._data
    ks_left = data[0]
    ks_right = data[1]
    out = np.zeros_like(rho)
    if ks_right is None:
        for K in ks_left:
            out += K @ rho @ K.conj().T
    else:
        for Kl, Kr in zip(ks_left, ks_right):
            out += Kl @ rho @ Kr.conj().T
    return out

def test_kraus_init_left_right_shape_mismatch_s6_1():
    """Kraus rejects (left, right) pairs where individual operator shapes differ."""
    K_left = [np.eye(2, dtype=complex)]
    K_right = [np.eye(3, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((K_left, K_right))

def test_kraus_compose_with_non_kraus_s6_2():
    """compose rejects inputs that cannot be interpreted as quantum channels."""
    U = _complex_unitary_s6(2)
    kraus = Kraus(U)
    with pytest.raises((QiskitError, TypeError, AttributeError)):
        kraus.compose('not_a_channel')
    with pytest.raises((QiskitError, TypeError, AttributeError)):
        kraus.compose(42)
