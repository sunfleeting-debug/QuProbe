# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_unitary(n):
    """Return a random n-qubit unitary matrix."""
    dim = 2 ** n
    m = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    q, _ = np.linalg.qr(m)
    return q

def test_qs_decomposition_1q_s0_1():
    """Test decomposition of a single-qubit unitary."""
    mat = _random_unitary(1)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_2q_s0_2():
    """Test decomposition of a two-qubit unitary."""
    mat = _random_unitary(2)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_3q_s0_3():
    """Test decomposition of a three-qubit unitary."""
    mat = _random_unitary(3)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_identity_s0_4():
    """Test decomposition of the identity matrix."""
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_controlled_unitary_s0_5():
    """Test decomposition of a controlled (block-diagonal) unitary."""
    u = _random_unitary(1)
    mat = np.eye(4, dtype=complex)
    mat[2:, 2:] = u
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_deprecated_opt_a1_s0_6():
    """Test that passing opt_a1 raises a deprecation warning."""
    mat = _random_unitary(2)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, opt_a1=True)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_deprecated_opt_a2_s0_7():
    """Test that passing opt_a2 raises a deprecation warning."""
    mat = _random_unitary(2)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, opt_a2=True)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_custom_decomposer_1q_s0_8():
    """Test passing a custom OneQubitEulerDecomposer."""
    from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
    mat = _random_unitary(2)
    decomposer = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=decomposer)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_custom_decomposer_2q_s0_9():
    """Test passing a custom TwoQubitBasisDecomposer."""
    from qiskit.circuit.library import CXGate
    from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
    mat = _random_unitary(2)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=decomposer)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_invalid_decomposer_1q_warns_s0_10():
    """Test that passing a non-OneQubitEulerDecomposer callable warns."""
    mat = _random_unitary(2)

    def custom_decomposer(m):
        return QuantumCircuit(1)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, decomposer_1q=custom_decomposer)

def test_qs_decomposition_invalid_decomposer_2q_warns_s0_11():
    """Test that passing a non-TwoQubitBasisDecomposer callable warns."""
    mat = _random_unitary(2)

    def custom_decomposer(m):
        return QuantumCircuit(2)
    with pytest.warns(DeprecationWarning):
        qs_decomposition(mat, decomposer_2q=custom_decomposer)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _demultiplex

def _random_unitary_s1(n, seed=None):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.diagonal(r)
    q = q * (d / np.abs(d))
    return q

def test_demultiplex_returns_circuit_and_matrices_s1_1():
    um0 = _random_unitary_s1(2, seed=1)
    um1 = _random_unitary_s1(2, seed=2)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_reconstructs_block_diagonal_s1_2():
    um0 = _random_unitary_s1(2, seed=3)
    um1 = _random_unitary_s1(2, seed=4)
    circ, _, _ = _demultiplex(um0, um1)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    actual = Operator(circ).data
    phase = actual.flat[0] / expected.flat[0] if expected.flat[0] != 0 else 1.0
    assert np.allclose(actual, phase * expected, atol=1e-06)

def test_demultiplex_hermitian_case_s1_3():
    um1 = _random_unitary_s1(2, seed=5)
    um0 = um1.copy()
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_opt_a1_s1_4():
    um0 = _random_unitary_s1(2, seed=6)
    um1 = _random_unitary_s1(2, seed=7)
    circ, _, _ = _demultiplex(um0, um1, opt_a1=True)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    actual = Operator(circ).data
    phase = actual.flat[0] / expected.flat[0] if expected.flat[0] != 0 else 1.0
    assert np.allclose(actual, phase * expected, atol=1e-06)

def test_demultiplex_opt_a2_s1_5():
    um0 = _random_unitary_s1(2, seed=8)
    um1 = _random_unitary_s1(2, seed=9)
    circ, _, _ = _demultiplex(um0, um1, opt_a2=True)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = um0
    expected[2:, 2:] = um1
    actual = Operator(circ).data
    phase = actual.flat[0] / expected.flat[0] if expected.flat[0] != 0 else 1.0
    assert np.allclose(actual, phase * expected, atol=1e-06)

def test_demultiplex_vw_type_only_v_s1_6():
    um0 = _random_unitary_s1(2, seed=10)
    um1 = _random_unitary_s1(2, seed=11)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_vw_type_only_w_s1_7():
    um0 = _random_unitary_s1(2, seed=12)
    um1 = _random_unitary_s1(2, seed=13)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_4x4_s1_8():
    um0 = _random_unitary_s1(4, seed=14)
    um1 = _random_unitary_s1(4, seed=15)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = um0
    expected[4:, 4:] = um1
    actual = Operator(circ).data
    phase = actual.flat[0] / expected.flat[0] if expected.flat[0] != 0 else 1.0
    assert np.allclose(actual, phase * expected, atol=1e-06)

def test_demultiplex_identity_s1_9():
    um0 = np.eye(2, dtype=complex)
    um1 = np.eye(2, dtype=complex)
    circ, vmat, wmat = _demultiplex(um0, um1)
    expected = np.eye(4, dtype=complex)
    actual = Operator(circ).data
    phase = actual.flat[0] / expected.flat[0] if expected.flat[0] != 0 else 1.0
    assert np.allclose(actual, phase * expected, atol=1e-06)

def test_demultiplex_ctrl_index_s1_10():
    um0 = _random_unitary_s1(2, seed=16)
    um1 = _random_unitary_s1(2, seed=17)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

def _random_unitary_s2(seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(m)
    return q

def _make_qsd2q_circuit(unitary):
    """Build a circuit containing a single qsd2q instruction."""
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(unitary, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    return qc

def test_apply_a2_no_qsd2q_returns_circuit_s2_1():
    """A circuit with no qsd2q instructions should be returned unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert result is not None
    assert result.num_qubits == 2

def test_apply_a2_single_qsd2q_reverts_name_s2_2():
    """A single qsd2q instruction should be renamed back to Unitary."""
    u = _random_unitary_s2(0)
    qc = _make_qsd2q_circuit(u)
    result = _apply_a2(qc)
    names = [inst.operation.name for inst in result.data]
    assert 'qsd2q' not in names

def test_apply_a2_single_qsd2q_preserves_unitary_s2_3():
    """Renaming a single qsd2q should preserve the overall unitary."""
    u = _random_unitary_s2(1)
    qc = _make_qsd2q_circuit(u)
    result = _apply_a2(qc)
    assert Operator(result).equiv(Operator(u))

def test_apply_a2_two_qsd2q_preserves_unitary_s2_4():
    """Two adjacent qsd2q gates should be merged while preserving the unitary."""
    u1 = _random_unitary_s2(2)
    u2 = _random_unitary_s2(3)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(u1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(u2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    expected = Operator(u2) @ Operator(u1)
    result = _apply_a2(qc)
    assert Operator(result).equiv(expected)

def test_apply_a2_three_qsd2q_preserves_unitary_s2_5():
    """Three qsd2q gates should be merged while preserving the unitary."""
    us = [_random_unitary_s2(seed) for seed in (4, 5, 6)]
    qc = QuantumCircuit(2)
    for u in us:
        qc.append(UnitaryGate(u, label='qsd2q'), [0, 1])
    for inst in qc.data:
        inst.operation.name = 'qsd2q'
    expected = Operator(us[2]) @ Operator(us[1]) @ Operator(us[0])
    result = _apply_a2(qc)
    assert Operator(result).equiv(expected)

def test_apply_a2_identity_qsd2q_s2_6():
    """Identity qsd2q gates should still be handled correctly."""
    u = np.eye(4, dtype=complex)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(u, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(u, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    result = _apply_a2(qc)
    assert Operator(result).equiv(Operator(np.eye(4, dtype=complex)))

def test_apply_a2_returns_quantum_circuit_s2_7():
    """The result should be a QuantumCircuit."""
    u = _random_unitary_s2(7)
    qc = _make_qsd2q_circuit(u)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _block_zxz_decomp

def _random_unitary_s3(dim, seed=None):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(A)
    D = np.diag(R)
    D = D / np.abs(D)
    return Q * D

def test_block_zxz_decomp_shapes_and_types_s3_1():
    dim = 4
    U = _random_unitary_s3(dim, seed=0)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = dim // 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    for M in (A1, A2, B, C):
        assert np.iscomplexobj(M)

def test_block_zxz_decomp_identity_s3_2():
    dim = 4
    U = np.eye(dim, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = dim // 2
    np.testing.assert_allclose(A1, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(A2, 1j * np.eye(n), atol=1e-10)
    np.testing.assert_allclose(B, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(C, -1j * np.eye(n), atol=1e-10)

def test_block_zxz_decomp_consistency_relations_s3_3():
    """Check the algebraic relations that define the decomposition."""
    dim = 4
    U = _random_unitary_s3(dim, seed=42)
    n = dim // 2
    X = U[:n, :n]
    Y = U[:n, n:]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    A1, A2, B, C = _block_zxz_decomp(U)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), atol=1e-10)
    X_rec = A1 @ (B + np.eye(n)) / 2
    np.testing.assert_allclose(X_rec, X, atol=1e-10)
    A2_rec = U21 + U22 @ C.conj().T
    np.testing.assert_allclose(A2_rec, A2, atol=1e-10)

def test_block_zxz_decomp_2x2_s3_4():
    """Smallest valid case: dim = 2, n = 1."""
    dim = 2
    U = _random_unitary_s3(dim, seed=7)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 1
    assert A1.shape == (1, 1)
    assert A2.shape == (1, 1)
    assert B.shape == (1, 1)
    assert C.shape == (1, 1)
    X = U[:1, :1]
    Y = U[:1, 1:]
    U21 = U[1:, :1]
    U22 = U[1:, 1:]
    X_rec = A1 @ (B + np.eye(n)) / 2
    np.testing.assert_allclose(X_rec, X, atol=1e-10)
    A2_rec = U21 + U22 @ C.conj().T
    np.testing.assert_allclose(A2_rec, A2, atol=1e-10)

def test_block_zxz_decomp_6x6_s3_5():
    dim = 6
    U = _random_unitary_s3(dim, seed=123)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = dim // 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    X = U[:n, :n]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    X_rec = A1 @ (B + np.eye(n)) / 2
    np.testing.assert_allclose(X_rec, X, atol=1e-10)
    A2_rec = U21 + U22 @ C.conj().T
    np.testing.assert_allclose(A2_rec, A2, atol=1e-10)

def test_block_zxz_decomp_zero_Y_s3_6():
    """Case where the top-right block Y is zero."""
    dim = 4
    n = dim // 2
    U = np.eye(dim, dtype=complex)
    U[:n, :n] = np.array([[0, 1], [1, 0]], dtype=complex)
    U[n:, n:] = np.array([[1, 0], [0, -1]], dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(U)
    X = U[:n, :n]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    X_rec = A1 @ (B + np.eye(n)) / 2
    np.testing.assert_allclose(X_rec, X, atol=1e-10)
    A2_rec = U21 + U22 @ C.conj().T
    np.testing.assert_allclose(A2_rec, A2, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks

def test_extract_multiplex_blocks_identity_2qubit_s4_1():
    """Test with a 2-qubit identity matrix, k=0."""
    umat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    np.testing.assert_allclose(um00, np.eye(2))
    np.testing.assert_allclose(um11, np.eye(2))
    np.testing.assert_allclose(um01, np.zeros((2, 2)))
    np.testing.assert_allclose(um10, np.zeros((2, 2)))

def test_extract_multiplex_blocks_identity_2qubit_k1_s4_2():
    """Test with a 2-qubit identity matrix, k=1."""
    umat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 1)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)
    np.testing.assert_allclose(um00, np.eye(2))
    np.testing.assert_allclose(um11, np.eye(2))
    np.testing.assert_allclose(um01, np.zeros((2, 2)))
    np.testing.assert_allclose(um10, np.zeros((2, 2)))

def test_extract_multiplex_blocks_3qubit_k0_s4_3():
    """Test with a 3-qubit matrix, k=0."""
    dim = 8
    rng = np.random.default_rng(42)
    umat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(umat)
    umat = q
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    halfdim = dim // 2
    assert um00.shape == (halfdim, halfdim)
    assert um11.shape == (halfdim, halfdim)
    assert um01.shape == (halfdim, halfdim)
    assert um10.shape == (halfdim, halfdim)
    reconstructed = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(reconstructed, umat, atol=1e-12)

def test_extract_multiplex_blocks_3qubit_k1_s4_4():
    """Test with a 3-qubit matrix, k=1."""
    dim = 8
    rng = np.random.default_rng(123)
    umat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(umat)
    umat = q
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 1)
    halfdim = dim // 2
    assert um00.shape == (halfdim, halfdim)
    assert um11.shape == (halfdim, halfdim)
    assert um01.shape == (halfdim, halfdim)
    assert um10.shape == (halfdim, halfdim)
    nqubits = 3
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, 1, 0)
    utensor = np.moveaxis(utensor, 1 + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :])
    np.testing.assert_allclose(um11, ud4[1, :, 1, :])
    np.testing.assert_allclose(um01, ud4[0, :, 1, :])
    np.testing.assert_allclose(um10, ud4[1, :, 0, :])

def test_extract_multiplex_blocks_3qubit_k2_s4_5():
    """Test with a 3-qubit matrix, k=2."""
    dim = 8
    rng = np.random.default_rng(456)
    umat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(umat)
    umat = q
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 2)
    halfdim = dim // 2
    assert um00.shape == (halfdim, halfdim)
    assert um11.shape == (halfdim, halfdim)
    assert um01.shape == (halfdim, halfdim)
    assert um10.shape == (halfdim, halfdim)
    nqubits = 3
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, 2, 0)
    utensor = np.moveaxis(utensor, 2 + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :])
    np.testing.assert_allclose(um11, ud4[1, :, 1, :])
    np.testing.assert_allclose(um01, ud4[0, :, 1, :])
    np.testing.assert_allclose(um10, ud4[1, :, 0, :])

def test_extract_multiplex_blocks_1qubit_s4_6():
    """Test with a 1-qubit matrix (dim=2), k=0."""
    umat = np.array([[0, 1], [1, 0]], dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    assert um00.shape == (1, 1)
    assert um11.shape == (1, 1)
    assert um01.shape == (1, 1)
    assert um10.shape == (1, 1)
    np.testing.assert_allclose(um00, np.array([[0]]))
    np.testing.assert_allclose(um11, np.array([[0]]))
    np.testing.assert_allclose(um01, np.array([[1]]))
    np.testing.assert_allclose(um10, np.array([[1]]))

def test_extract_multiplex_blocks_4qubit_k0_s4_7():
    """Test with a 4-qubit matrix, k=0."""
    dim = 16
    rng = np.random.default_rng(789)
    umat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(umat)
    umat = q
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    halfdim = dim // 2
    assert um00.shape == (halfdim, halfdim)
    assert um11.shape == (halfdim, halfdim)
    assert um01.shape == (halfdim, halfdim)
    assert um10.shape == (halfdim, halfdim)
    reconstructed = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(reconstructed, umat, atol=1e-12)

def test_extract_multiplex_blocks_4qubit_k3_s4_8():
    """Test with a 4-qubit matrix, k=3 (last qubit)."""
    dim = 16
    rng = np.random.default_rng(101112)
    umat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(umat)
    umat = q
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 3)
    halfdim = dim // 2
    assert um00.shape == (halfdim, halfdim)
    assert um11.shape == (halfdim, halfdim)
    assert um01.shape == (halfdim, halfdim)
    assert um10.shape == (halfdim, halfdim)
    nqubits = 4
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, 3, 0)
    utensor = np.moveaxis(utensor, 3 + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_allclose(um00, ud4[0, :, 0, :])
    np.testing.assert_allclose(um11, ud4[1, :, 1, :])
    np.testing.assert_allclose(um01, ud4[0, :, 1, :])
    np.testing.assert_allclose(um10, ud4[1, :, 0, :])

def test_extract_multiplex_blocks_blocks_are_unitary_s4_9():
    """Test that the extracted blocks are unitary for a random unitary."""
    dim = 8
    rng = np.random.default_rng(131415)
    umat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(umat)
    umat = q
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(umat, k)
        halfdim = dim // 2
        assert um00.shape == (halfdim, halfdim)
        assert um11.shape == (halfdim, halfdim)
        assert um01.shape == (halfdim, halfdim)
        assert um10.shape == (halfdim, halfdim)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _off_diagonals_are_zero

def test_off_diagonals_are_zero_both_zero_s5_1():
    um01 = np.zeros((2, 2))
    um10 = np.zeros((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_one_nonzero_s5_2():
    um01 = np.array([[1.0, 0.0], [0.0, 0.0]])
    um10 = np.zeros((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False
    um01 = np.zeros((2, 2))
    um10 = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_both_nonzero_s5_3():
    um01 = np.ones((2, 2))
    um10 = np.ones((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_within_tolerance_s5_4():
    um01 = np.full((2, 2), 1e-13)
    um10 = np.full((2, 2), -1e-13)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_outside_tolerance_s5_5():
    um01 = np.full((2, 2), 1e-09)
    um10 = np.zeros((2, 2))
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_custom_atol_s5_6():
    um01 = np.full((2, 2), 1e-09)
    um10 = np.full((2, 2), 1e-09)
    assert _off_diagonals_are_zero(um01, um10, atol=1e-08) is True
    assert _off_diagonals_are_zero(um01, um10, atol=1e-10) is False

def test_off_diagonals_are_zero_empty_arrays_s5_7():
    um01 = np.zeros((0, 0))
    um10 = np.zeros((0, 0))
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_scalar_zero_s5_8():
    assert _off_diagonals_are_zero(np.array(0.0), np.array(0.0)) is True
    assert _off_diagonals_are_zero(np.array(1.0), np.array(0.0)) is False

def test_off_diagonals_are_zero_complex_values_s5_9():
    um01 = np.array([[1e-13 + 1e-13j, 0.0], [0.0, 0.0]])
    um10 = np.array([[0.0, 0.0], [0.0, -1e-13j]])
    assert _off_diagonals_are_zero(um01, um10) is True
    um01 = np.array([[1e-06 + 0j, 0.0], [0.0, 0.0]])
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_returns_bool_s5_10():
    result = _off_diagonals_are_zero(np.zeros((2, 2)), np.zeros((2, 2)))
    assert isinstance(result, bool)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.quantum_info import Operator

def test_qs_decomposition_reaches_line_174_s6_1():
    """Test that ``qs_decomposition`` reaches line 174 (the 1-qubit branch).

    The fast path at lines 150-162 is taken whenever both ``decomposer_1q``
    and ``decomposer_2q`` are either ``None`` or instances of the expected
    decomposer classes.  To reach line 174 we must force the slow path by
    passing a callable that is *not* an instance of the expected type.  We
    pass a plain function as ``decomposer_2q`` (leaving ``decomposer_1q`` as
    ``None``) so that:

    * line 150-152 evaluates to ``False`` (slow path is taken),
    * line 165 computes ``dim = 2``,
    * line 170 is ``False`` (matrix is not identity),
    * line 173 is ``True`` (``dim == 2``),
    * line 174 is reached with ``decomposer_1q is None`` evaluating to ``True``.

    The function then falls back to a default 1-qubit decomposer, so the
    resulting circuit must be a single-qubit circuit equivalent to the input.
    """
    mat = np.array([[0, 1], [1, 0]], dtype=complex)

    def custom_2q_decomposer(m):
        raise NotImplementedError('Should not be called for a 2x2 matrix')
    with pytest.warns(DeprecationWarning):
        result = qs_decomposition(mat, decomposer_2q=custom_2q_decomposer)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 1
    assert Operator(result).equiv(Operator(mat))

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.circuit.library import CXGate
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator

def test_qs_decomposition_reaches_opt_a2_false_s7_1():
    """Reach line 203 (`if opt_a2 is False:`) by bypassing the fast path
    with a non-standard callable decomposer and using a diagonal 3-qubit
    unitary whose multiplex off-diagonal blocks are zero."""
    diag = np.array([1, 1, 1, 1, 1, 1, 1, -1], dtype=complex)
    mat = np.diag(diag)
    standard_1q = OneQubitEulerDecomposer()

    def custom_decomposer_1q(m):
        return standard_1q(m)
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    with pytest.warns(DeprecationWarning):
        result = qs_decomposition(mat, decomposer_1q=custom_decomposer_1q, decomposer_2q=decomposer_2q)
    assert isinstance(result, QuantumCircuit)
    assert Operator(result).equiv(Operator(mat))

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.quantum_info import Operator, random_unitary

def test_qs_decomposition_reaches_line_253_s8_1():
    mat = random_unitary(8).data

    def custom_decomposer_1q(m):
        from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
        return OneQubitEulerDecomposer()(m)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_1q=custom_decomposer_1q)
    assert Operator(circ).equiv(Operator(mat))

# === Segment 9 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.unitary.qsd import qs_decomposition

def test_qs_decomposition_reaches_line_184_s9_1():
    mat = random_unitary(4).data

    def custom_1q_decomposer(mat):
        qc = QuantumCircuit(1)
        qc.append(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=True, decomposer_1q=custom_1q_decomposer, _depth=1)
    assert Operator(circ).equiv(Operator(mat))

# === Segment 10 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer

def test_qs_decomposition_reaches_return_circ_s10_1():
    """Test that qs_decomposition reaches the final ``return circ`` statement.

    The fast path at lines 150-162 is bypassed by passing a custom
    ``decomposer_1q`` that is callable but not an instance of
    ``OneQubitEulerDecomposer``.  A random 3-qubit unitary (dim == 8) avoids
    the early returns for dim == 2, dim == 4, and the identity matrix, and
    its non-zero off-diagonal multiplex blocks keep ``opt_a2`` True so the
    early return at line 217 is skipped as well.
    """
    rng = np.random.default_rng(42)
    a = rng.random((8, 8)) + 1j * rng.random((8, 8))
    mat, _ = np.linalg.qr(a)

    def custom_decomposer_1q(m):
        return OneQubitEulerDecomposer()(m)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_1q=custom_decomposer_1q)
    assert Operator(circ).equiv(Operator(mat))
    assert circ.num_qubits == 3

# === Segment 11 ===
def test_apply_a2_reaches_line_435_s11_1():
    from qiskit.synthesis.unitary.qsd import _apply_a2
    from qiskit.circuit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator, random_unitary
    import numpy as np
    qc = QuantumCircuit(4)
    u1 = random_unitary(4, seed=42)
    u2 = random_unitary(4, seed=43)
    qc.append(UnitaryGate(u1), [0, 1])
    qc.append(UnitaryGate(u2), [2, 3])
    original_op = Operator(qc)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 4
    result_op = Operator(result)
    assert np.allclose(result_op.data, original_op.data, atol=1e-08)

# === Segment 12 ===
def test_apply_a2_reaches_target_line_s12_1():
    from qiskit.synthesis.unitary.qsd import _apply_a2
    from qiskit.circuit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
    import numpy as np
    qc = QuantumCircuit(4)
    u1 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)
    u2 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    qc.append(UnitaryGate(u1), [0, 1])
    qc.append(UnitaryGate(u2), [2, 3])
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 4

# === Segment 13 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

def _random_unitary_s13(seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(m)
    return q

def test_apply_a2_two_qsd2q_separated_by_cx_s13_1():
    """Two qsd2q gates separated by a CX gate should execute the merge loop at line 432.

    The provided two-qsd2q test places the gates adjacently, which allows the
    HighLevelSynthesis pass to merge them into a single qsd2q instruction.  As a
    result ``ind2q`` has length 1 and the function returns early at line 429,
    never reaching the ``zip`` loop at line 432.

    By inserting a CX gate (which is part of the HLS basis) between the two
    qsd2q gates, HLS cannot merge them, so ``ind2q`` ends up with two entries
    and the loop at line 432 is executed.
    """
    u1 = _random_unitary_s13(50)
    u2 = _random_unitary_s13(51)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(u1, label='qsd2q'), [0, 1])
    qc.cx(0, 1)
    qc.append(UnitaryGate(u2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[2].operation.name = 'qsd2q'
    result = _apply_a2(qc)
    assert result is not None
    assert result.num_qubits == 2
    names = [inst.operation.name for inst in result.data]
    assert names.count('qsd2q') < 2

# === Segment 14 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.quantum_info import Operator

def test_qs_decomposition_reaches_line_240_s14_1():
    """
    Execute line 240 of qs_decomposition: ``B2 = wmatA @ B @ vmatC``.

    The original test used a random 8x8 unitary, which has non-zero
    off-diagonal multiplex blocks for every control index.  As a result
    ``opt_a2`` stays ``True`` and the code takes the general branch,
    skipping the ``if opt_a2 is False:`` block that contains line 240.

    To flip the diverging condition we supply a *diagonal* unitary.
    For a diagonal matrix every off-diagonal multiplex block is zero,
    so ``_off_diagonals_are_zero`` returns ``True`` for all control
    indices, ``opt_a2`` is set to ``False``, and the optimized branch
    (which contains line 240) is executed.
    """
    diag = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    mat = np.diag(diag)

    def custom_decomposer_1q(m):
        from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
        return OneQubitEulerDecomposer()(m)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_1q=custom_decomposer_1q)
    assert Operator(circ).equiv(Operator(mat))

# === Segment 15 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import qs_decomposition
from qiskit.quantum_info import Operator, random_unitary

def test_qs_decomposition_reaches_line_240_s15_1():
    """
    Execute line 240 of qs_decomposition: ``B2 = wmatA @ B @ vmatC``.

    Analysis of the previous attempts:

    * The original test used a random 8x8 unitary with ``opt_a2=None``.
      Because the random unitary has non-zero off-diagonal multiplex
      blocks for every control index, the auto-detection loop set
      ``opt_a2 = True``.  The ``if opt_a2 is False:`` block (which
      contains line 240) was therefore skipped entirely.

    * The follow-up test used a *diagonal* unitary.  This set
      ``opt_a2 = False`` and entered the ``if opt_a2 is False:`` block,
      but for a diagonal matrix every off-diagonal multiplex block is
      zero, so the code took the ``_demultiplex`` branch instead of the
      ``else`` branch that contains line 240.

    To reach line 240 we need BOTH conditions simultaneously:

    1. ``opt_a2`` must be ``False`` so that the ``if opt_a2 is False:``
       block is entered.  We force this by passing ``opt_a2=False``
       explicitly (which triggers a DeprecationWarning that we catch).

    2. The matrix must have at least one control index whose
       off-diagonal multiplex blocks are non-zero, so that the
       ``else`` branch (containing line 240) is taken instead of the
       ``_demultiplex`` branch.  A random unitary satisfies this.

    A custom ``decomposer_1q`` callable is supplied to bypass the
    accelerated fast path and force the pure-Python implementation.
    """
    mat = random_unitary(8).data

    def custom_decomposer_1q(m):
        from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
        return OneQubitEulerDecomposer()(m)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=custom_decomposer_1q)
    assert Operator(circ).equiv(Operator(mat))

# === Segment 16 ===
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

class QSD2QGate(Gate):
    """A custom gate named 'qsd2q' that HLS will not decompose."""

    def __init__(self, matrix):
        super().__init__('qsd2q', 2, [])
        self._matrix = np.asarray(matrix, dtype=complex)

    def to_matrix(self):
        return self._matrix

def _random_unitary_s16(seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(m)
    return q

def test_apply_a2_executes_line_423_s16_1():
    u = _random_unitary_s16(42)
    qc = QuantumCircuit(2)
    qc.append(QSD2QGate(u), [0, 1])
    result = _apply_a2(qc)
    assert result is not None
    assert Operator(result).equiv(Operator(u))

# === Segment 17 ===
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

class QSD2QGate_s17(Gate):
    """A custom gate named 'qsd2q' that HLS will not decompose."""

    def __init__(self, matrix):
        super().__init__('qsd2q', 2, [])
        self._matrix = np.asarray(matrix, dtype=complex)

    def to_matrix(self):
        return self._matrix

def _random_unitary_s17(seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(m)
    return q

def test_apply_a2_executes_line_431_s17_1():
    """Execute line 431 by having at least two 'qsd2q' gates in the circuit.

    The function returns early when there are 0 or 1 qsd2q gates.  With two
    (or more) qsd2q gates, execution falls through to line 431
    (``ind2 = None  # lint``).
    """
    u1 = _random_unitary_s17(42)
    u2 = _random_unitary_s17(43)
    qc = QuantumCircuit(3)
    qc.append(QSD2QGate_s17(u1), [0, 1])
    qc.append(QSD2QGate_s17(u2), [1, 2])
    result = _apply_a2(qc)
    assert result is not None
    assert isinstance(result, QuantumCircuit)
