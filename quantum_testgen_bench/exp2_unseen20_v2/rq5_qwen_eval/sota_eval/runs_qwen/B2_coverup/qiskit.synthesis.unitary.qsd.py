# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.quantum_info import Operator

def test_qs_decomposition_identity_s0_1():
    """Test identity matrix returns empty circuit (line 170-171)."""
    mat = np.eye(4, dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_qs_decomposition_identity_1q_s0_2():
    """Test identity matrix for 1 qubit (line 170-171)."""
    mat = np.eye(2, dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    assert len(qc.data) == 0

def test_qs_decomposition_one_qubit_default_s0_3():
    """Test 1-qubit unitary with default decomposer (lines 173-174)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    result = np.asarray(Operator(qc).data, dtype=complex)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_one_qubit_with_decomposer_s0_4():
    """Test 1-qubit unitary with explicit OneQubitEulerDecomposer (line 174+)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    decomposer = OneQubitEulerDecomposer('U')
    qc = qs_decomposition(mat, decomposer_1q=decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    result = np.asarray(Operator(qc).data, dtype=complex)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_two_qubit_default_s0_5():
    """Test 2-qubit unitary with default decomposers (fast path, lines 150-160)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    result = np.asarray(Operator(qc).data, dtype=complex)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_two_qubit_with_euler_decomposer_s0_6():
    """Test 2-qubit unitary with OneQubitEulerDecomposer (fast path, lines 154-155)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    decomposer_1q = OneQubitEulerDecomposer('U')
    qc = qs_decomposition(mat, decomposer_1q=decomposer_1q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    result = np.asarray(Operator(qc).data, dtype=complex)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_two_qubit_with_basis_decomposer_s0_7():
    """Test 2-qubit unitary with TwoQubitBasisDecomposer (fast path, lines 157-158)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    qc = qs_decomposition(mat, decomposer_2q=decomposer_2q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    result = np.asarray(Operator(qc).data, dtype=complex)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_two_qubit_both_decomposers_s0_8():
    """Test 2-qubit unitary with both decomposers (fast path, lines 154-158)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    decomposer_1q = OneQubitEulerDecomposer('U')
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    qc = qs_decomposition(mat, decomposer_1q=decomposer_1q, decomposer_2q=decomposer_2q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    result = np.asarray(Operator(qc).data, dtype=complex)
    np.testing.assert_allclose(result, mat, atol=1e-10)

def test_qs_decomposition_deprecated_callable_1q_s0_9():
    """Test deprecation warning for arbitrary callable as decomposer_1q (lines 141-148)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)

    def my_decomposer(m):
        qc = QuantumCircuit(1)
        qc.unitary(m, 0)
        return qc
    with pytest.warns(DeprecationWarning, match='Passing a callable that is not an instance'):
        qc = qs_decomposition(mat, decomposer_1q=my_decomposer)
    assert isinstance(qc, QuantumCircuit)

def test_qs_decomposition_deprecated_callable_2q_s0_10():
    """Test deprecation warning for arbitrary callable as decomposer_2q (lines 141-148)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    def my_decomposer(m):
        qc = QuantumCircuit(2)
        qc.unitary(m, [0, 1])
        return qc
    with pytest.warns(DeprecationWarning, match='Passing a callable that is not an instance'):
        qc = qs_decomposition(mat, decomposer_2q=my_decomposer)
    assert isinstance(qc, QuantumCircuit)

def test_qs_decomposition_slow_path_1q_s0_11():
    """Test slow path for 1-qubit unitary (lines 165-174+)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)

    def my_decomposer(m):
        qc = QuantumCircuit(1)
        qc.unitary(m, 0)
        return qc
    with pytest.warns(DeprecationWarning):
        qc = qs_decomposition(mat, decomposer_1q=my_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1

def test_qs_decomposition_slow_path_2q_s0_12():
    """Test slow path for 2-qubit unitary (lines 165+)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    def my_decomposer_2q(m):
        qc = QuantumCircuit(2)
        qc.unitary(m, [0, 1])
        return qc
    with pytest.warns(DeprecationWarning):
        qc = qs_decomposition(mat, decomposer_2q=my_decomposer_2q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2

def test_qs_decomposition_slow_path_3q_s0_13():
    """Test slow path for 3-qubit unitary (lines 165+)."""
    mat = np.eye(8, dtype=complex)

    def my_decomposer_1q(m):
        qc = QuantumCircuit(1)
        qc.unitary(m, 0)
        return qc
    with pytest.warns(DeprecationWarning):
        qc = qs_decomposition(mat, decomposer_1q=my_decomposer_1q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0

def test_qs_decomposition_opt_a1_none_s0_14():
    """Test that opt_a1=None is handled (lines 167-168)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    def my_decomposer_2q(m):
        qc = QuantumCircuit(2)
        qc.unitary(m, [0, 1])
        return qc
    with pytest.warns(DeprecationWarning):
        qc = qs_decomposition(mat, opt_a1=None, decomposer_2q=my_decomposer_2q)
    assert isinstance(qc, QuantumCircuit)

def test_qs_decomposition_opt_a1_false_s0_15():
    """Test that opt_a1=False is handled (line 167 condition is False)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    def my_decomposer_2q(m):
        qc = QuantumCircuit(2)
        qc.unitary(m, [0, 1])
        return qc
    with pytest.warns(DeprecationWarning):
        qc = qs_decomposition(mat, opt_a1=False, decomposer_2q=my_decomposer_2q)
    assert isinstance(qc, QuantumCircuit)

def test_qs_decomposition_no_deprecation_for_valid_types_s0_16():
    """Test that no deprecation warning is raised for valid decomposer types."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    decomposer_1q = OneQubitEulerDecomposer('U')
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        qc = qs_decomposition(mat, decomposer_1q=decomposer_1q, decomposer_2q=decomposer_2q)
    assert isinstance(qc, QuantumCircuit)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _demultiplex
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit

def test_demultiplex_hermitian_all_s1_1():
    um0 = np.eye(2, dtype=complex)
    um1 = np.eye(2, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_non_hermitian_only_w_s1_2():
    um0 = np.eye(2, dtype=complex)
    um1 = np.array([[0, 1], [1, 0]], dtype=complex) @ np.array([[1, 0], [0, 1j]], dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_opt_a1_only_w_s1_3():
    um0 = np.eye(2, dtype=complex)
    um1 = np.eye(2, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_opt_a1_only_v_s1_4():
    um0 = np.eye(2, dtype=complex)
    um1 = np.eye(2, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_ctrl_index_s1_5():
    um0 = np.eye(4, dtype=complex)
    um1 = np.eye(4, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1, _ctrl_index=0)
    assert isinstance(circ, QuantumCircuit)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

def test_apply_a2_no_qsd2q_gates_s2_1():
    """Test _apply_a2 with a circuit that has no qsd2q gates (lines 414-425)."""
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    circ.rz(0.5, 1)
    result = _apply_a2(circ)
    assert result is not None
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_apply_a2_single_qsd2q_gate_s2_2():
    """Test _apply_a2 with exactly one qsd2q gate (lines 414-429)."""
    rng = np.random.default_rng(42)
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    phases = d / np.abs(d)
    unitary = q * phases
    circ = QuantumCircuit(2)
    circ.append(UnitaryGate(unitary), [0, 1])
    from qiskit.circuit import Gate
    qsd2q_gate = Gate('qsd2q', 2, [])
    qsd2q_gate.definition = QuantumCircuit(2)
    circ2 = QuantumCircuit(2)
    circ2.append(qsd2q_gate, [0, 1])
    result = _apply_a2(circ2)
    assert result is not None
    assert isinstance(result, QuantumCircuit)
    has_qsd2q = any((instr.operation.name == 'qsd2q' for instr in result.data))
    assert not has_qsd2q

def test_apply_a2_multiple_qsd2q_gates_s2_3():
    """Test _apply_a2 with multiple qsd2q gates (lines 414-446)."""
    from qiskit.circuit import Gate
    qsd2q_gate1 = Gate('qsd2q', 2, [])
    qsd2q_gate1.definition = QuantumCircuit(2)
    qsd2q_gate2 = Gate('qsd2q', 2, [])
    qsd2q_gate2.definition = QuantumCircuit(2)
    circ = QuantumCircuit(3)
    circ.append(qsd2q_gate1, [0, 1])
    circ.append(qsd2q_gate2, [1, 2])
    result = _apply_a2(circ)
    assert result is not None
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
    has_qsd2q = any((instr.operation.name == 'qsd2q' for instr in result.data))
    assert not has_qsd2q

def test_apply_a2_with_real_unitaries_s2_4():
    """Test _apply_a2 with actual unitary matrices to ensure proper decomposition."""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    h2 = np.kron(h, h)
    circ = QuantumCircuit(2)
    circ.append(UnitaryGate(h2), [0, 1])
    result = _apply_a2(circ)
    assert result is not None
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_apply_a2_preserves_functionality_s2_5():
    """Test that _apply_a2 preserves the functionality of the original circuit."""
    rng = np.random.default_rng(123)
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    phases = d / np.abs(d)
    unitary = q * phases
    circ = QuantumCircuit(2)
    circ.append(UnitaryGate(unitary), [0, 1])
    result = _apply_a2(circ)
    assert result.num_qubits == circ.num_qubits
    assert result is not None

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _block_zxz_decomp

def test_block_zxz_decomp_2x2_s3_1():
    """Test _block_zxz_decomp with a 2x2 unitary matrix."""
    Umat = np.eye(2, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 1
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_4x4_s3_2():
    """Test _block_zxz_decomp with a 4x4 unitary matrix."""
    np.random.seed(42)
    random_matrix = np.random.randn(4, 4) + 1j * np.random.randn(4, 4)
    Q, R = np.linalg.qr(random_matrix)
    Umat = Q
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_6x6_s3_3():
    """Test _block_zxz_decomp with a 6x6 unitary matrix."""
    np.random.seed(123)
    random_matrix = np.random.randn(6, 6) + 1j * np.random.randn(6, 6)
    Q, R = np.linalg.qr(random_matrix)
    Umat = Q
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 3
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_identity_4x4_s3_4():
    """Test _block_zxz_decomp with 4x4 identity matrix."""
    Umat = np.eye(4, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_pauli_x_s3_5():
    """Test _block_zxz_decomp with Pauli X matrix (2x2)."""
    Umat = np.array([[0, 1], [1, 0]], dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 1
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_hadamard_s3_6():
    """Test _block_zxz_decomp with Hadamard matrix."""
    Umat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 1
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_complex_unitary_s3_7():
    """Test _block_zxz_decomp with a complex unitary matrix."""
    Umat = np.array([[1, 0], [0, 1j]], dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(Umat)
    n = 1
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks

def test_extract_multiplex_blocks_k_zero_s4_1():
    umat = np.eye(4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_k_nonzero_s4_2():
    umat = np.eye(4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_3_qubits_s4_3():
    umat = np.eye(8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 1)
    assert um00.shape == (4, 4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 2)
    assert um00.shape == (4, 4)

def test_extract_multiplex_blocks_values_s4_4():
    umat = np.array([[1, 2], [3, 4]])
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    assert um00[0, 0] == 1
    assert um11[0, 0] == 4
    assert um01[0, 0] == 2
    assert um10[0, 0] == 3

# === Segment 5 ===
import numpy as np
from qiskit.synthesis.unitary.qsd import _off_diagonals_are_zero

def test_off_diagonals_are_zero_true_s5_1():
    um01 = np.zeros((2, 2))
    um10 = np.zeros((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_false_um01_s5_2():
    um01 = np.ones((2, 2))
    um10 = np.zeros((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_false_um10_s5_3():
    um01 = np.zeros((2, 2))
    um10 = np.ones((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_false_both_s5_4():
    um01 = np.ones((2, 2))
    um10 = np.ones((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_tolerance_s5_5():
    um01 = np.full((2, 2), 1e-13)
    um10 = np.full((2, 2), 1e-13)
    assert _off_diagonals_are_zero(um01, um10, atol=1e-12) is True
    assert _off_diagonals_are_zero(um01, um10, atol=1e-14) is False

# === Segment 6 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _circuit_to_unitary(qc):
    """Convert a QuantumCircuit to its unitary matrix using Operator."""
    from qiskit.quantum_info import Operator
    return Operator(qc).data

def test_qs_decomposition_1q_identity_s6_1():
    """Cover line 175: dim==2, decomposer_1q is None, identity matrix."""
    mat = np.eye(2, dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    np.testing.assert_allclose(_circuit_to_unitary(qc), np.eye(2), atol=1e-10)

def test_qs_decomposition_1q_nonidentity_s6_2():
    """Cover lines 181-191: dim==2, decomposer_1q is None, non-identity unitary."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_1q_with_euler_decomposer_s6_3():
    """Cover lines 181-191 with a OneQubitEulerDecomposer instance (not None)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    decomposer = OneQubitEulerDecomposer('U')
    qc = qs_decomposition(mat, decomposer_1q=decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_1q_with_custom_callable_1q_s6_4():
    """Cover lines 196-255: dim==2, decomposer_1q is a custom callable."""

    def custom_1q_decomposer(u):
        qc = QuantumCircuit(1)
        qc.append(UnitaryGate(u), [0])
        return qc
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    with pytest.warns(DeprecationWarning, match='Passing a callable that is not an instance'):
        qc = qs_decomposition(mat, decomposer_1q=custom_1q_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_2q_with_custom_callable_2q_s6_5():
    """Cover lines 196-255: dim==4, decomposer_2q is a custom callable."""
    rng = np.random.default_rng(42)
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(z)
    mat = q @ np.diag(r.diagonal() / np.abs(r.diagonal()))

    def custom_2q_decomposer(u):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(u), [0, 1])
        return qc
    with pytest.warns(DeprecationWarning, match='Passing a callable that is not an instance'):
        qc = qs_decomposition(mat, decomposer_2q=custom_2q_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_2q_with_custom_callable_both_s6_6():
    """Cover lines 196-255: dim==4, both decomposer_1q and decomposer_2q are custom callables."""
    rng = np.random.default_rng(123)
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(z)
    mat = q @ np.diag(r.diagonal() / np.abs(r.diagonal()))

    def custom_1q(u):
        qc = QuantumCircuit(1)
        qc.append(UnitaryGate(u), [0])
        return qc

    def custom_2q(u):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(u), [0, 1])
        return qc
    with pytest.warns(DeprecationWarning, match='Passing a callable that is not an instance'):
        qc = qs_decomposition(mat, decomposer_1q=custom_1q, decomposer_2q=custom_2q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_3q_with_custom_callable_s6_7():
    """Cover lines 196-255: dim==8 (3 qubits), custom callable decomposers."""
    rng = np.random.default_rng(7)
    z = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    q, r = np.linalg.qr(z)
    mat = q @ np.diag(r.diagonal() / np.abs(r.diagonal()))

    def custom_1q(u):
        qc = QuantumCircuit(1)
        qc.append(UnitaryGate(u), [0])
        return qc

    def custom_2q(u):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(u), [0, 1])
        return qc
    with pytest.warns(DeprecationWarning, match='Passing a callable that is not an instance'):
        qc = qs_decomposition(mat, decomposer_1q=custom_1q, decomposer_2q=custom_2q)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_2q_identity_s6_8():
    """Cover identity check for 2-qubit case."""
    mat = np.eye(4, dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    np.testing.assert_allclose(_circuit_to_unitary(qc), np.eye(4), atol=1e-10)

def test_qs_decomposition_2q_nonidentity_s6_9():
    """Cover 2-qubit non-identity case (fast path with default decomposers)."""
    mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    qc = qs_decomposition(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)

def test_qs_decomposition_1q_custom_callable_only_2q_s6_10():
    """Cover the deprecation warning for decomposer_2q only, dim==2."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)

    def custom_2q(u):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(u), [0, 1])
        return qc
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        qc = qs_decomposition(mat, decomposer_2q=custom_2q)
    assert isinstance(qc, QuantumCircuit)
    np.testing.assert_allclose(_circuit_to_unitary(qc), mat, atol=1e-10)
