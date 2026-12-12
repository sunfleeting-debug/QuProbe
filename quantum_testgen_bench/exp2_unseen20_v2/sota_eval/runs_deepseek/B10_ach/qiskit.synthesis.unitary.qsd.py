# === Segment 0 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _random_unitary(dim, seed=None):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    d = np.diagonal(r)
    return q * (d / np.abs(d))

def _assert_circuit_equivalent(circuit, mat, atol=1e-08):
    op = Operator(circuit)
    assert op.num_qubits == int(np.log2(mat.shape[0]))
    assert np.allclose(op.data, mat, atol=atol)

def test_qs_decomposition_identity_1q_s0_1_s0_1_s0_1_s0_1():
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_identity_2q_s0_2_s0_2_s0_2_s0_2():
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_identity_3q_s0_3_s0_3_s0_3_s0_3():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_1q_random_s0_4_s0_4_s0_4_s0_4():
    mat = _random_unitary(2, seed=1)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_2q_random_s0_5_s0_5_s0_5_s0_5():
    mat = _random_unitary(4, seed=2)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_3q_random_s0_6_s0_6_s0_6_s0_6():
    mat = _random_unitary(8, seed=3)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_4q_random_s0_7_s0_7_s0_7_s0_7():
    mat = _random_unitary(16, seed=4)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 4
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a1_false_s0_8_s0_8_s0_8_s0_8():
    mat = _random_unitary(8, seed=5)
    circ = qs_decomposition(mat, opt_a1=False)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a2_false_s0_9_s0_9_s0_9_s0_9():
    mat = _random_unitary(8, seed=6)
    circ = qs_decomposition(mat, opt_a2=False)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a1_a2_false_s0_10_s0_10_s0_10_s0_10():
    mat = _random_unitary(8, seed=7)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_with_1q_decomposer_s0_11_s0_11_s0_11_s0_11():
    mat = _random_unitary(8, seed=8)
    decomposer = OneQubitEulerDecomposer()
    circ = qs_decomposition(mat, decomposer_1q=decomposer)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_with_2q_decomposer_s0_12_s0_12_s0_12_s0_12():
    mat = _random_unitary(8, seed=9)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=decomposer)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_with_both_decomposers_s0_13_s0_13_s0_13_s0_13():
    mat = _random_unitary(8, seed=10)
    circ = qs_decomposition(mat, decomposer_1q=OneQubitEulerDecomposer(), decomposer_2q=TwoQubitBasisDecomposer(CXGate()))
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_2q_with_2q_decomposer_s0_14_s0_14_s0_14_s0_14():
    mat = _random_unitary(4, seed=11)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=decomposer)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_1q_with_1q_decomposer_s0_15_s0_15_s0_15_s0_15():
    mat = _random_unitary(2, seed=12)
    decomposer = OneQubitEulerDecomposer()
    circ = qs_decomposition(mat, decomposer_1q=decomposer)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_deprecated_opt_a1_s0_16_s0_16_s0_16_s0_16():
    mat = _random_unitary(4, seed=13)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(mat, opt_a1=True)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qs_decomposition_deprecated_opt_a2_s0_17_s0_17_s0_17_s0_17():
    mat = _random_unitary(4, seed=14)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(mat, opt_a2=True)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qs_decomposition_deprecated_custom_callable_1q_s0_18_s0_18_s0_18_s0_18():
    mat = _random_unitary(4, seed=15)

    def custom_decomposer(m):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(mat, decomposer_1q=custom_decomposer)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qs_decomposition_deprecated_custom_callable_2q_s0_19_s0_19_s0_19_s0_19():
    mat = _random_unitary(4, seed=16)

    def custom_decomposer(m):
        return QuantumCircuit(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(mat, decomposer_2q=custom_decomposer)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qs_decomposition_diagonal_matrix_s0_20_s0_20_s0_20_s0_20():
    diag = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    mat = np.diag(diag)
    circ = qs_decomposition(mat)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_block_diagonal_s0_21_s0_21_s0_21_s0_21():
    u1 = _random_unitary(4, seed=17)
    u2 = _random_unitary(4, seed=18)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_returns_quantum_circuit_s0_22_s0_22_s0_22_s0_22():
    mat = _random_unitary(4, seed=19)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)

def test_block_zxz_decomp_shapes_s0_23_s0_23_s0_23_s0_23():
    mat = _random_unitary(8, seed=20)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_2q_s0_24_s0_24_s0_24_s0_24():
    mat = _random_unitary(4, seed=21)
    A1, A2, B, C = _block_zxz_decomp(mat)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)

def test_block_zxz_decomp_identity_s0_25_s0_25_s0_25_s0_25():
    mat = np.eye(4, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(mat)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)

def test_closest_unitary_returns_unitary_s0_26_s0_26_s0_26_s0_26():
    rng = np.random.default_rng(22)
    mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(4), atol=1e-10)

def test_closest_unitary_on_unitary_is_identity_s0_27_s0_27_s0_27_s0_27():
    mat = _random_unitary(4, seed=23)
    result = _closest_unitary(mat)
    assert np.allclose(result, mat, atol=1e-10)

def test_closest_unitary_2x2_s0_28_s0_28_s0_28_s0_28():
    rng = np.random.default_rng(24)
    mat = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(2), atol=1e-10)

def test_demultiplex_returns_circuit_and_matrices_s0_29_s0_29_s0_29_s0_29():
    um0 = _random_unitary(2, seed=25)
    um1 = _random_unitary(2, seed=26)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_only_w_s0_30_s0_30_s0_30_s0_30():
    um0 = _random_unitary(2, seed=27)
    um1 = _random_unitary(2, seed=28)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_only_v_s0_31_s0_31_s0_31_s0_31():
    um0 = _random_unitary(2, seed=29)
    um1 = _random_unitary(2, seed=30)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_4x4_s0_32_s0_32_s0_32_s0_32():
    um0 = _random_unitary(4, seed=31)
    um1 = _random_unitary(4, seed=32)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)

def test_demultiplex_with_ctrl_index_s0_33_s0_33_s0_33_s0_33():
    um0 = _random_unitary(4, seed=33)
    um1 = _random_unitary(4, seed=34)
    circ, vmat, wmat = _demultiplex(um0, um1, _ctrl_index=0)
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_opt_a1_s0_34_s0_34_s0_34_s0_34():
    um0 = _random_unitary(4, seed=35)
    um1 = _random_unitary(4, seed=36)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True)
    assert isinstance(circ, QuantumCircuit)

def test_get_ucrz_basic_s0_35_s0_35_s0_35_s0_35():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_get_ucrz_all_type_s0_36_s0_36_s0_36_s0_36():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_get_ucrz_zero_angles_s0_37_s0_37_s0_37_s0_37():
    angles = [0.0, 0.0, 0.0, 0.0]
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_get_ucrz_single_control_s0_38_s0_38_s0_38_s0_38():
    angles = [0.5, 0.5]
    circ = _get_ucrz(2, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2

def test_extract_multiplex_blocks_shapes_s0_39_s0_39_s0_39_s0_39():
    mat = _random_unitary(4, seed=37)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_3q_s0_40_s0_40_s0_40_s0_40():
    mat = _random_unitary(8, seed=38)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_identity_s0_41_s0_41_s0_41_s0_41():
    mat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, np.eye(2))
    assert np.allclose(um01, np.zeros((2, 2)))
    assert np.allclose(um10, np.zeros((2, 2)))

def test_extract_multiplex_blocks_different_k_s0_42_s0_42_s0_42_s0_42():
    mat = _random_unitary(8, seed=39)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)

def test_off_diagonals_are_zero_true_s0_43_s0_43_s0_43_s0_43():
    um01 = np.zeros((2, 2), dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10)

def test_off_diagonals_are_zero_false_s0_44_s0_44_s0_44_s0_44():
    um01 = np.eye(2, dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert not _off_diagonals_are_zero(um01, um10)

def test_off_diagonals_are_zero_both_nonzero_s0_45_s0_45_s0_45_s0_45():
    um01 = np.eye(2, dtype=complex)
    um10 = np.eye(2, dtype=complex)
    assert not _off_diagonals_are_zero(um01, um10)

def test_off_diagonals_are_zero_small_values_s0_46_s0_46_s0_46_s0_46():
    um01 = np.full((2, 2), 1e-15, dtype=complex)
    um10 = np.full((2, 2), 1e-15, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10)

def test_off_diagonals_are_zero_custom_atol_s0_47_s0_47_s0_47_s0_47():
    um01 = np.full((2, 2), 1e-05, dtype=complex)
    um10 = np.full((2, 2), 1e-05, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10, atol=0.0001)
    assert not _off_diagonals_are_zero(um01, um10, atol=1e-06)
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _extract_multiplex_blocks, _off_diagonals_are_zero

def _random_unitary_s1(dim, seed=0):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(mat)
    return q

def _assert_equivalent(circ, mat, atol=1e-08):
    op = Operator(circ)
    assert op.num_qubits == int(np.log2(mat.shape[0]))
    assert np.allclose(op.data, mat, atol=atol)

def test_identity_2x2_returns_empty_circuit_s1_1_s0_48_s0_48_s0_48():
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_identity_4x4_returns_empty_circuit_s1_2_s0_49_s0_49_s0_49():
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_identity_8x8_returns_empty_circuit_s1_3_s0_50_s0_50_s0_50():
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_identity_16x16_returns_empty_circuit_s1_4_s0_51_s0_51_s0_51():
    circ = qs_decomposition(np.eye(16, dtype=complex))
    assert circ.num_qubits == 4
    assert len(circ.data) == 0

def test_single_qubit_matches_input_s1_5_s0_52_s0_52_s0_52():
    mat = _random_unitary_s1(2, seed=1)
    circ = qs_decomposition(mat)
    _assert_equivalent(circ, mat)

def test_single_qubit_with_custom_decomposer_s1_6_s0_53_s0_53_s0_53():
    mat = _random_unitary_s1(2, seed=2)
    calls = []

    def my_decomposer(m):
        calls.append(m)
        return OneQubitEulerDecomposer()(m)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=my_decomposer)
    assert len(calls) == 1
    _assert_equivalent(circ, mat)

def test_single_qubit_with_one_qubit_euler_decomposer_instance_s1_7_s0_54_s0_54_s0_54():
    mat = _random_unitary_s1(2, seed=3)
    dec = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=dec)
    _assert_equivalent(circ, mat)

def test_two_qubit_default_decomposer_s1_8_s0_55_s0_55_s0_55():
    mat = _random_unitary_s1(4, seed=4)
    circ = qs_decomposition(mat)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_two_qubit_with_custom_decomposer_s1_9_s0_56_s0_56_s0_56():
    mat = _random_unitary_s1(4, seed=5)
    calls = []

    def my_decomposer(m):
        calls.append(m)
        return TwoQubitBasisDecomposer(CXGate())(m)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_2q=my_decomposer)
    assert len(calls) == 1
    _assert_equivalent(circ, mat, atol=1e-06)

def test_two_qubit_with_two_qubit_basis_decomposer_instance_s1_10_s0_57_s0_57_s0_57():
    mat = _random_unitary_s1(4, seed=6)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=dec)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_three_qubit_random_unitary_s1_11_s0_58_s0_58_s0_58():
    mat = _random_unitary_s1(8, seed=7)
    circ = qs_decomposition(mat)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_four_qubit_random_unitary_s1_12_s0_59_s0_59_s0_59():
    mat = _random_unitary_s1(16, seed=8)
    circ = qs_decomposition(mat)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_three_qubit_opt_a1_false_s1_13_s0_60_s0_60_s0_60():
    mat = _random_unitary_s1(8, seed=9)
    circ = qs_decomposition(mat, opt_a1=False)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_three_qubit_opt_a2_false_s1_14_s0_61_s0_61_s0_61():
    mat = _random_unitary_s1(8, seed=10)
    circ = qs_decomposition(mat, opt_a2=False)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_three_qubit_opt_a1_and_a2_false_s1_15_s0_62_s0_62_s0_62():
    mat = _random_unitary_s1(8, seed=11)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_three_qubit_block_diagonal_uses_demultiplex_shortcut_s1_16_s0_63_s0_63_s0_63():
    u1 = _random_unitary_s1(4, seed=12)
    u2 = _random_unitary_s1(4, seed=13)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_three_qubit_opt_a2_none_autodetects_block_diagonal_s1_17_s0_64_s0_64_s0_64():
    u1 = _random_unitary_s1(4, seed=14)
    u2 = _random_unitary_s1(4, seed=15)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = u1
    mat[4:, 4:] = u2
    circ = qs_decomposition(mat, opt_a2=None)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_opt_a1_deprecation_warning_s1_18_s0_65_s0_65_s0_65():
    mat = _random_unitary_s1(4, seed=16)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, opt_a1=True)

def test_opt_a2_deprecation_warning_s1_19_s0_66_s0_66_s0_66():
    mat = _random_unitary_s1(4, seed=17)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, opt_a2=True)

def test_arbitrary_callable_1q_deprecation_warning_s1_20_s0_67_s0_67_s0_67():
    mat = _random_unitary_s1(2, seed=20)

    def my_decomposer(m):
        return OneQubitEulerDecomposer()(m)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, decomposer_1q=my_decomposer)

def test_arbitrary_callable_2q_deprecation_warning_s1_21_s0_68_s0_68_s0_68():
    mat = _random_unitary_s1(4, seed=21)

    def my_decomposer(m):
        return TwoQubitBasisDecomposer(CXGate())(m)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, decomposer_2q=my_decomposer)

def test_one_qubit_euler_decomposer_no_deprecation_warning_s1_22_s0_69_s0_69_s0_69():
    mat = _random_unitary_s1(2, seed=22)
    dec = OneQubitEulerDecomposer()
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        qs_decomposition(mat, decomposer_1q=dec)

def test_two_qubit_basis_decomposer_no_deprecation_warning_s1_23_s0_70_s0_70_s0_70():
    mat = _random_unitary_s1(4, seed=23)
    dec = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        qs_decomposition(mat, decomposer_2q=dec)

def test_block_zxz_decomp_returns_four_matrices_s1_24_s0_71_s0_71_s0_71():
    mat = _random_unitary_s1(8, seed=24)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = mat.shape[0] // 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_closest_unitary_of_unitary_is_itself_s1_25_s0_72_s0_72_s0_72():
    mat = _random_unitary_s1(4, seed=26)
    result = _closest_unitary(mat)
    assert np.allclose(result, mat, atol=1e-08)

def test_closest_unitary_of_scaled_identity_s1_26_s0_73_s0_73_s0_73():
    mat = 3.0 * np.eye(4, dtype=complex)
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(4), atol=1e-08)

def test_closest_unitary_of_zero_matrix_s1_27_s0_74_s0_74_s0_74():
    mat = np.zeros((4, 4), dtype=complex)
    result = _closest_unitary(mat)
    assert result.shape == (4, 4)

def test_closest_unitary_of_diagonal_scaled_s1_28_s0_75_s0_75_s0_75():
    mat = np.diag([1.0, 2.0, 3.0, 4.0]).astype(complex)
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(4), atol=1e-08)

def test_demultiplex_returns_circuit_and_matrices_s1_29_s0_76_s0_76_s0_76():
    um0 = _random_unitary_s1(4, seed=27)
    um1 = _random_unitary_s1(4, seed=28)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)

def test_demultiplex_only_w_s1_30_s0_77_s0_77_s0_77():
    um0 = _random_unitary_s1(4, seed=29)
    um1 = _random_unitary_s1(4, seed=30)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_only_v_s1_31_s0_78_s0_78_s0_78():
    um0 = _random_unitary_s1(4, seed=31)
    um1 = _random_unitary_s1(4, seed=32)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_with_ctrl_index_s1_32_s0_79_s0_79_s0_79():
    um0 = _random_unitary_s1(4, seed=33)
    um1 = _random_unitary_s1(4, seed=34)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=0)
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_hermitian_product_uses_eigh_s1_33_s0_80_s0_80_s0_80():
    um = _random_unitary_s1(4, seed=35)
    circ, _, _ = _demultiplex(um, um)
    assert isinstance(circ, QuantumCircuit)

def test_get_ucrz_basic_s1_34_s0_81_s0_81_s0_81():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_get_ucrz_vw_type_all_s1_35_s0_82_s0_82_s0_82():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)

def test_get_ucrz_zero_angles_skips_rz_s1_36_s0_83_s0_83_s0_83():
    angles = [0.0, 0.0, 0.0, 0.0]
    circ = _get_ucrz(3, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_get_ucrz_small_angles_below_eps_skipped_s1_37_s0_84_s0_84_s0_84():
    angles = [1e-15, 1e-15, 1e-15, 1e-15]
    circ = _get_ucrz(3, angles)
    rz_count = sum((1 for inst in circ.data if inst.operation.name == 'rz'))
    assert rz_count == 0

def test_extract_multiplex_blocks_shapes_s1_38_s0_85_s0_85_s0_85():
    mat = _random_unitary_s1(8, seed=36)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_ctrl_index_1_s1_39_s0_86_s0_86_s0_86():
    mat = _random_unitary_s1(8, seed=37)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)

def test_extract_multiplex_blocks_ctrl_index_2_s1_40_s0_87_s0_87_s0_87():
    mat = _random_unitary_s1(8, seed=38)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 2)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)

def test_extract_multiplex_blocks_identity_s1_41_s0_88_s0_88_s0_88():
    mat = np.eye(8, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(4))
    assert np.allclose(um11, np.eye(4))
    assert np.allclose(um01, 0)
    assert np.allclose(um10, 0)

def test_off_diagonals_are_zero_true_s1_42_s0_89_s0_89_s0_89():
    um01 = np.zeros((4, 4), dtype=complex)
    um10 = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_false_s1_43_s0_90_s0_90_s0_90():
    um01 = np.eye(4, dtype=complex)
    um10 = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_both_nonzero_s1_44_s0_91_s0_91_s0_91():
    um01 = np.eye(4, dtype=complex)
    um10 = np.eye(4, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_custom_atol_s1_45_s0_92_s0_92_s0_92():
    um01 = 1e-10 * np.eye(4, dtype=complex)
    um10 = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10, atol=1e-12) is False
    assert _off_diagonals_are_zero(um01, um10, atol=1e-08) is True

def test_depth_parameter_affects_2q_path_s1_46_s0_93_s0_93_s0_93():
    mat = _random_unitary_s1(4, seed=39)
    circ = qs_decomposition(mat, _depth=1)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_depth_parameter_affects_3q_path_s1_47_s0_94_s0_94_s0_94():
    mat = _random_unitary_s1(8, seed=40)
    circ = qs_decomposition(mat, _depth=1)
    _assert_equivalent(circ, mat, atol=1e-06)

def test_input_as_nested_list_s1_48_s0_95_s0_95_s0_95():
    mat = np.eye(4, dtype=complex).tolist()
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2

def test_five_qubit_random_unitary_s1_49_s0_96_s0_96_s0_96():
    mat = _random_unitary_s1(32, seed=41)
    circ = qs_decomposition(mat)
    _assert_equivalent(circ, mat, atol=1e-05)
import numpy as np
import scipy.linalg
from qiskit.synthesis.unitary.qsd import _demultiplex
from qiskit.quantum_info import Operator

def _assert_equivalent_s1(circ, mat, atol=1e-06):
    assert np.allclose(Operator(circ).data, mat, atol=atol)

def test_demultiplex_wmat_uses_um1_not_um0_s1_1_s0_97_s0_97():
    """wmat must be built from um1, not um0. With um0 != um1, the returned
    wmat and the decomposed circuit must reflect um1."""
    rng = np.random.default_rng(12345)

    def rand_unitary(n):
        z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        q, r = np.linalg.qr(z)
        d = np.diagonal(r)
        return q * (d / np.abs(d))
    um0 = rand_unitary(2)
    um1 = rand_unitary(2)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='all')
    um0um1 = um0 @ um1.T.conjugate()
    if np.allclose(um0um1, um0um1.T.conjugate()):
        eigvals, vmat_ref = scipy.linalg.eigh(um0um1)
    else:
        evals, vmat_ref = scipy.linalg.schur(um0um1, output='complex')
        eigvals = evals.diagonal()
    dvals = np.emath.sqrt(eigvals)
    dmat = np.diag(dvals)
    wmat_ref = dmat @ vmat_ref.T.conjugate() @ um1
    assert np.allclose(wmat, wmat_ref, atol=1e-08), 'wmat does not match dmat @ vmat^H @ um1; likely built from um0'
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    _assert_equivalent_s1(circ, expected, atol=1e-06)
import numpy as np
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks

def test_extract_multiplex_blocks_offdiagonal_placement_s1_1_s0_98():
    """um01 must be the upper-right block (ud4[0,:,1,:]) and um10 the
    lower-left block (ud4[1,:,0,:]). The mutant swaps them."""
    um00 = np.array([[1, 0], [0, 1]], dtype=complex)
    um11 = np.array([[0, 1], [1, 0]], dtype=complex)
    um01 = np.array([[1, 1], [0, 1]], dtype=complex)
    um10 = np.array([[1, 0], [1, 1]], dtype=complex)
    umat = np.zeros((4, 4), dtype=complex)
    umat[:2, :2] = um00
    umat[:2, 2:] = um01
    umat[2:, :2] = um10
    umat[2:, 2:] = um11
    r00, r11, r01, r10 = _extract_multiplex_blocks(umat, 0)
    assert np.allclose(r00, um00)
    assert np.allclose(r11, um11)
    assert np.allclose(r01, um01), 'um01 should be the upper-right block'
    assert np.allclose(r10, um10), 'um10 should be the lower-left block'

# === Segment 1 ===
import numpy as np
from qiskit.synthesis.unitary.qsd import _block_zxz_decomp

def test_block_zxz_decomp_B_sign_s1_1():
    """B must equal 2*(A1^dag @ X) - I, not + I."""
    rng = np.random.default_rng(2024)
    n = 2
    dim = 2 * n
    z = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    Umat = q * (d / np.abs(d))
    A1, A2, B, C = _block_zxz_decomp(Umat)
    X = Umat[:n, :n]
    A1dg = A1.conj().T
    expected_B = 2 * (A1dg @ X) - np.eye(n)
    assert np.allclose(B, expected_B, atol=1e-08), 'B does not match 2*(A1^dag @ X) - I; sign of identity term is wrong'
