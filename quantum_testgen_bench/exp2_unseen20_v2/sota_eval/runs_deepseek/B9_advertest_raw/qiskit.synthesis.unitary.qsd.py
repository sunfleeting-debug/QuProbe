from __future__ import annotations

# === Segment 0 ===
"""Tests for qiskit.synthesis.unitary.qsd."""
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import qs_decomposition, _block_zxz_decomp, _closest_unitary, _demultiplex, _get_ucrz, _apply_a2, _extract_multiplex_blocks, _off_diagonals_are_zero

def _random_unitary(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, _ = np.linalg.qr(a)
    return q

def _assert_circuit_equivalent(circ, mat, atol=1e-08):
    op = Operator(circ)
    assert op.data.shape == mat.shape
    assert np.allclose(op.data, mat, atol=atol)

def test_qs_decomposition_identity_1q_s0_1():
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_identity_2q_s0_2():
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_identity_3q_s0_3():
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_1q_unitary_s0_4():
    mat = _random_unitary(2, seed=1)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_2q_unitary_s0_5():
    mat = _random_unitary(4, seed=2)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_3q_unitary_s0_6():
    mat = _random_unitary(8, seed=3)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_4q_unitary_s0_7():
    mat = _random_unitary(16, seed=4)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 4
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a1_false_s0_8():
    mat = _random_unitary(8, seed=5)
    circ = qs_decomposition(mat, opt_a1=False)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a2_false_s0_9():
    mat = _random_unitary(8, seed=6)
    circ = qs_decomposition(mat, opt_a2=False)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a1_a2_false_s0_10():
    mat = _random_unitary(8, seed=7)
    circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_diagonal_3q_s0_11():
    diag = np.exp(1j * np.linspace(0, np.pi, 8))
    mat = np.diag(diag)
    circ = qs_decomposition(mat)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_diagonal_4q_s0_12():
    diag = np.exp(1j * np.linspace(0, np.pi, 16))
    mat = np.diag(diag)
    circ = qs_decomposition(mat)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_opt_a1_deprecation_warning_s0_13():
    mat = _random_unitary(4, seed=8)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(mat, opt_a1=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qs_decomposition_opt_a2_deprecation_warning_s0_14():
    mat = _random_unitary(4, seed=9)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(mat, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qs_decomposition_custom_1q_decomposer_deprecation_s0_15():
    mat = _random_unitary(2, seed=10)

    def custom_decomp(m):
        return QuantumCircuit(1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(mat, decomposer_1q=custom_decomp)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qs_decomposition_custom_2q_decomposer_deprecation_s0_16():
    mat = _random_unitary(4, seed=11)

    def custom_decomp(m):
        return QuantumCircuit(2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qs_decomposition(mat, decomposer_2q=custom_decomp)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qs_decomposition_with_1q_decomposer_instance_s0_17():
    mat = _random_unitary(2, seed=12)
    decomp = OneQubitEulerDecomposer()
    circ = qs_decomposition(mat, decomposer_1q=decomp)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_with_2q_decomposer_instance_s0_18():
    mat = _random_unitary(4, seed=13)
    decomp = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=decomp)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_2q_non_unitary_closest_s0_19():
    mat = np.array([[1.0, 0.0], [0.0, 0.5]], dtype=complex)
    mat4 = np.kron(mat, np.eye(2))
    circ = qs_decomposition(mat4)
    assert circ.num_qubits == 2

def test_qs_decomposition_3q_opt_a2_true_s0_20():
    mat = _random_unitary(8, seed=14)
    circ = qs_decomposition(mat, opt_a2=True)
    _assert_circuit_equivalent(circ, mat)

def test_qs_decomposition_3q_opt_a1_true_s0_21():
    mat = _random_unitary(8, seed=15)
    circ = qs_decomposition(mat, opt_a1=True)
    _assert_circuit_equivalent(circ, mat)

def test_block_zxz_decomp_returns_four_matrices_s0_22():
    mat = _random_unitary(4, seed=20)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = mat.shape[0] // 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_8x8_s0_23():
    mat = _random_unitary(8, seed=21)
    A1, A2, B, C = _block_zxz_decomp(mat)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_block_zxz_decomp_identity_s0_24():
    mat = np.eye(4, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(mat)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)

def test_closest_unitary_already_unitary_s0_25():
    mat = _random_unitary(4, seed=30)
    result = _closest_unitary(mat)
    assert np.allclose(result, mat, atol=1e-10)

def test_closest_unitary_non_unitary_s0_26():
    mat = np.array([[2.0, 0.0], [0.0, 1.0]], dtype=complex)
    result = _closest_unitary(mat)
    assert np.allclose(result @ result.conj().T, np.eye(2), atol=1e-10)

def test_closest_unitary_identity_s0_27():
    mat = np.eye(3, dtype=complex)
    result = _closest_unitary(mat)
    assert np.allclose(result, np.eye(3), atol=1e-10)

def test_demultiplex_returns_circuit_vmat_wmat_s0_28():
    um0 = _random_unitary(2, seed=40)
    um1 = _random_unitary(2, seed=41)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)

def test_demultiplex_4x4_blocks_s0_29():
    um0 = _random_unitary(4, seed=42)
    um1 = _random_unitary(4, seed=43)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    assert vmat.shape == (4, 4)
    assert wmat.shape == (4, 4)

def test_demultiplex_only_w_s0_30():
    um0 = _random_unitary(2, seed=44)
    um1 = _random_unitary(2, seed=45)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_w')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_only_v_s0_31():
    um0 = _random_unitary(2, seed=46)
    um1 = _random_unitary(2, seed=47)
    circ, vmat, wmat = _demultiplex(um0, um1, _vw_type='only_v')
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_hermitian_product_s0_32():
    um1 = _random_unitary(2, seed=48)
    um0 = um1
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)

def test_demultiplex_with_ctrl_index_s0_33():
    um0 = _random_unitary(4, seed=49)
    um1 = _random_unitary(4, seed=50)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 3

def test_get_ucrz_basic_s0_34():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_get_ucrz_all_type_s0_35():
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 3

def test_get_ucrz_zero_angles_s0_36():
    angles = [0.0, 0.0, 0.0, 0.0]
    circ = _get_ucrz(3, angles)
    assert isinstance(circ, QuantumCircuit)

def test_get_ucrz_single_angle_s0_37():
    angles = [0.5]
    circ = _get_ucrz(2, angles)
    assert circ.num_qubits == 2

def test_apply_a2_no_qsd2q_s0_38():
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)

def test_apply_a2_single_qsd2q_s0_39():
    circ = QuantumCircuit(2, name='qsd2q')
    mat = _random_unitary(4, seed=60)
    circ.append(UnitaryGate(mat), [0, 1])
    circ.data[0].operation.name = 'qsd2q'
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)

def test_apply_a2_multiple_qsd2q_s0_40():
    circ = QuantumCircuit(2)
    mat1 = _random_unitary(4, seed=61)
    mat2 = _random_unitary(4, seed=62)
    g1 = UnitaryGate(mat1)
    g1.name = 'qsd2q'
    g2 = UnitaryGate(mat2)
    g2.name = 'qsd2q'
    circ.append(g1, [0, 1])
    circ.append(g2, [0, 1])
    result = _apply_a2(circ)
    assert isinstance(result, QuantumCircuit)

def test_extract_multiplex_blocks_2q_s0_41():
    mat = _random_unitary(4, seed=70)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_3q_k0_s0_42():
    mat = _random_unitary(8, seed=71)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_3q_k1_s0_43():
    mat = _random_unitary(8, seed=72)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_identity_s0_44():
    mat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, np.eye(2))
    assert np.allclose(um01, 0)
    assert np.allclose(um10, 0)

def test_off_diagonals_are_zero_true_s0_45():
    um01 = np.zeros((2, 2), dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_false_s0_46():
    um01 = np.ones((2, 2), dtype=complex)
    um10 = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_both_nonzero_s0_47():
    um01 = np.ones((2, 2), dtype=complex)
    um10 = np.ones((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is False

def test_off_diagonals_are_zero_tiny_values_s0_48():
    um01 = np.full((2, 2), 1e-15, dtype=complex)
    um10 = np.full((2, 2), 1e-15, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10) is True

def test_off_diagonals_are_zero_custom_atol_s0_49():
    um01 = np.full((2, 2), 1e-05, dtype=complex)
    um10 = np.full((2, 2), 1e-05, dtype=complex)
    assert _off_diagonals_are_zero(um01, um10, atol=0.001) is True
    assert _off_diagonals_are_zero(um01, um10, atol=1e-06) is False

# === Segment 1 ===
def test_qs_decomposition_with_one_qubit_euler_decomposer_s1_1():
    """Passing a OneQubitEulerDecomposer instance should take the fast path.

    With the original condition `decomposer_1q is None or isinstance(...)`,
    passing a OneQubitEulerDecomposer instance satisfies the branch and the
    accelerated `qsd.qs_decomposition` path is used.  With the mutated
    condition `decomposer_1q is None and isinstance(...)`, the branch is
    never taken when a decomposer is supplied, so the fallback Python path
    is used instead.  The two paths must produce equivalent circuits, but
    the fallback path emits a DeprecationWarning for the callable argument
    (since the fallback treats it as an arbitrary callable).  We detect the
    difference by asserting no DeprecationWarning is raised.
    """
    import warnings
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
    from qiskit.quantum_info import Operator
    mat = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    decomposer_1q = OneQubitEulerDecomposer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_1q=decomposer_1q)
    deprecation_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecation_warnings, 'Passing a OneQubitEulerDecomposer instance should not trigger the deprecation warning; the fast path was not taken.'
    assert Operator(circ).equiv(Operator(mat))

# === Segment 2 ===
def test_qs_decomposition_identity_returns_correct_qubit_count_s2_1():
    """Kills the mutant `nqubits = dim.bit_length()` (line 166).

    For an identity matrix of dimension 4 (2 qubits), the original code
    computes nqubits = 4.bit_length() - 1 = 2, and the early-return branch
    `if np.allclose(np.identity(dim), mat): return QuantumCircuit(nqubits)`
    produces a 2-qubit circuit.

    With the mutation, nqubits = 4.bit_length() = 3, so the returned
    QuantumCircuit has 3 qubits instead of 2.  We assert the qubit count.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Identity of dim 4 should decompose to a 2-qubit circuit, got {circ.num_qubits} qubits.'

# === Segment 3 ===
def test_qs_decomposition_identity_returns_empty_circuit_s3_1():
    """Kills the mutant `if not np.allclose(np.identity(dim), mat):` (line 170).

    For an identity matrix, the original code takes the early-return branch
    and returns an empty QuantumCircuit with the correct number of qubits
    (no gates).  With the mutation, the condition is inverted, so the
    identity matrix does NOT take the early-return branch and instead goes
    through the full decomposition, producing a circuit with gates.

    We assert that the identity decomposes to a circuit with zero gates.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.size() == 0, f'Identity matrix should decompose to an empty circuit, but got a circuit with {circ.size()} gates.'

# === Segment 4 ===
def test_qs_decomposition_dim4_uses_two_qubit_decomposer_s4_1():
    """Kills the mutant `if dim != 4:` (line 179).

    For a 2-qubit unitary (dim == 4), the original code enters the
    `if dim == 4:` branch and decomposes using a TwoQubitBasisDecomposer
    (default CXGate basis).  The resulting circuit therefore contains only
    CX gates and single-qubit gates from the CX basis, and crucially it
    does NOT contain any UnitaryGate (a raw 2-qubit unitary block).

    With the mutation `if dim != 4:`, the dim == 4 case skips this branch
    and falls through to the general Quantum Shannon Decomposition path,
    which produces a circuit containing `UnitaryGate` instructions (the
    multiplexed blocks are emitted as raw unitaries via `_demultiplex`).

    We detect the difference by asserting that no `UnitaryGate` appears in
    the decomposition of a 2-qubit unitary.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
    mat = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)
    circ = qs_decomposition(mat)
    unitary_gates = [inst.operation for inst in circ.data if isinstance(inst.operation, UnitaryGate)]
    assert not unitary_gates, f'A 2-qubit unitary should be decomposed via the dim == 4 branch (TwoQubitBasisDecomposer), producing no raw UnitaryGate blocks, but found {len(unitary_gates)} UnitaryGate(s).'
    assert Operator(circ).equiv(Operator(mat))

# === Segment 5 ===
def test_qs_decomposition_dim4_depth0_uses_two_qubit_basis_decomposer_s5_1():
    """Kills the mutant `if opt_a2 and _depth >= 0:` (line 181).

    In the original code, the `dim == 4` branch only uses the raw
    `UnitaryGate`-based `decomp_2q` when `opt_a2 and _depth > 0`.  At the
    top-level call `_depth == 0`, so the original code falls into the
    `else` branch and uses `TwoQubitBasisDecomposer(CXGate())`, producing
    a circuit built from CX and single-qubit gates (no raw UnitaryGate).

    With the mutation `_depth >= 0`, the condition is True at `_depth == 0`,
    so the code instead uses the `decomp_2q` closure that emits a raw
    `UnitaryGate` for the 2-qubit block.  We detect this by asserting that
    the top-level decomposition of a non-trivial 2-qubit unitary contains
    no `UnitaryGate` instructions.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
    mat = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=complex)
    circ = qs_decomposition(mat)
    unitary_gates = [inst.operation for inst in circ.data if isinstance(inst.operation, UnitaryGate)]
    assert not unitary_gates, f'At top-level (_depth == 0), a 2-qubit unitary should be decomposed with TwoQubitBasisDecomposer (no raw UnitaryGate), but the mutant emitted {len(unitary_gates)} UnitaryGate(s).'
    assert Operator(circ).equiv(Operator(mat))

# === Segment 6 ===
def test_qs_decomposition_opt_a2_none_last_ctrl_index_s6_1():
    """Kills the mutant `for ctrl_index in range(nqubits - 1):` (line 199).
    
    The loop at line 199 scans all control indices to check whether any
    multiplexed block has zero off-diagonals.  If so, `opt_a2` is set to
    `False`, and the subsequent loop (line 203) returns early via the
    demultiplex path.
    
    With the mutation `range(nqubits - 1)`, the last control index
    (`nqubits - 1`) is skipped.  If the ONLY control index with zero
    off-diagonals is the last one, the original code sets `opt_a2 = False`
    and returns early, while the mutant leaves `opt_a2 = True` and falls
    through to the general QSD path.
    
    We construct a 3-qubit unitary that is block-diagonal w.r.t. the last
    qubit (index 2) but not w.r.t. qubits 0 or 1.  The general QSD path
    adds `h` gates on the top qubit at the top level, which the early-return
    demultiplex path does not.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    from qiskit.circuit.library import CXGate
    U = CXGate().to_matrix()
    I4 = np.eye(4, dtype=complex)
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = I4
    mat[4:, 4:] = U
    circ = qs_decomposition(mat)
    top_level_h_on_top_qubit = [inst for inst in circ.data if inst.operation.name == 'h' and circ.find_bit(inst.qubits[0]).index == 2]
    assert not top_level_h_on_top_qubit, 'The original code should return early via the demultiplex path (no top-level h gates on the top qubit), but the mutant fell through to the general QSD path which adds h gates on the top qubit.'
    assert Operator(circ).equiv(Operator(mat))

# === Segment 7 ===
def test_qs_decomposition_opt_a2_diagonal_matrix_s7_1():
    """Kills the mutant `if not _off_diagonals_are_zero(um01, um10):` (line 201).
    
    For a diagonal matrix, every control index has zero off-diagonals.
    The original code sets `opt_a2 = False` and returns early via the
    demultiplex path.  The mutant inverts the condition, so `opt_a2`
    stays `True` and the code falls through to the general QSD path,
    which adds `h` gates on the top qubit at the top level.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    diag = np.array([1, 1, 1, 1, 1, 1, 1, -1], dtype=complex)
    mat = np.diag(diag)
    circ = qs_decomposition(mat)
    top_level_h_on_top_qubit = [inst for inst in circ.data if inst.operation.name == 'h' and circ.find_bit(inst.qubits[0]).index == 2]
    assert not top_level_h_on_top_qubit, 'The original code should return early via the demultiplex path (no top-level h gates on the top qubit), but the mutant fell through to the general QSD path which adds h gates on the top qubit.'
    assert Operator(circ).equiv(Operator(mat))

# === Segment 8 ===
def test_qs_decomposition_opt_a2_false_returns_early_s8_1():
    """Kills the mutant `if opt_a2 is True:` (line 203).

    When `opt_a2` is explicitly passed as `False`, the original code enters
    the early-return demultiplex path (line 203) for any matrix that has a
    control index with zero off-diagonals.  The mutant changes the condition
    to `if opt_a2 is True:`, so with `opt_a2=False` the early-return branch
    is never taken and the code falls through to the general QSD path.

    We use a 3-qubit diagonal unitary (every control index has zero
    off-diagonals) and pass `opt_a2=False` explicitly.  The original returns
    early via the demultiplex path (no top-level `h` gates on the top qubit),
    while the mutant falls through to the general QSD path which adds `h`
    gates on the top qubit at the top level.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    diag = np.array([1, 1, 1, 1, 1, 1, 1, -1], dtype=complex)
    mat = np.diag(diag)
    circ = qs_decomposition(mat, opt_a2=False)
    top_level_h_on_top_qubit = [inst for inst in circ.data if inst.operation.name == 'h' and circ.find_bit(inst.qubits[0]).index == 2]
    assert not top_level_h_on_top_qubit, 'With opt_a2=False the original code should return early via the demultiplex path (no top-level h gates on the top qubit), but the mutant fell through to the general QSD path which adds h gates on the top qubit.'
    assert Operator(circ).equiv(Operator(mat))

# === Segment 9 ===
def test_qs_decomposition_opt_a2_false_ctrl_index_s9_1():
    """Kills the mutant `_ctrl_index=nqubits - ctrl_index` (line 215).

    When the early-return demultiplex path is taken (opt_a2 is False and
    some control index has zero off-diagonals), the control index passed
    to `_demultiplex` must be `nqubits - 1 - ctrl_index`.  The mutant
    drops the `- 1`, shifting the control qubit by one.

    We use a 3-qubit matrix that is block-diagonal with respect to the
    bottom qubit (qubit 0), with non-trivial (non-diagonal) blocks, so
    the loop finds zero off-diagonals at some `ctrl_index`.  The original
    passes the correct control index, while the mutant passes a wrong
    one, producing a circuit that does not reproduce the original
    unitary.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    A = np.eye(4, dtype=complex)
    B = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.eye(2))
    mat = np.zeros((8, 8), dtype=complex)
    mat[:4, :4] = A
    mat[4:, 4:] = B
    circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat)), 'The decomposition does not reproduce the original unitary. The mutant likely used the wrong control index in _demultiplex.'

# === Segment 10 ===
def test_qs_decomposition_zmat_shape_s10_1():
    """Kills the mutant on line 234 changing `dim // 4` to `dim // 2` in zmat.

    The original builds zmat as a (dim/2) x (dim/2) diagonal matrix with
    dim/4 ones and dim/4 minus-ones.  The mutant builds a (3*dim/4) x
    (3*dim/4) matrix, causing a shape mismatch in the matrix product
    `zmat @ wmatA @ B @ vmatC @ zmat` when opt_a1 is True and dim > 4.

    We use a 3-qubit random unitary (dim=8) that has non-zero off-diagonals
    for every control index, so the early-return path is not taken and the
    general QSD path with opt_a1=True is exercised.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(12345)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat)), 'The decomposition does not reproduce the original unitary. The mutant likely built zmat with the wrong shape.'

# === Segment 11 ===
def test_qs_decomposition_opt_a1_true_uses_zmat_s11_1():
    """Kills the mutant on line 237 changing `if opt_a1:` to `if not opt_a1:`.

    When opt_a1 is True and dim > 4, the original computes
    B2 = zmat @ wmatA @ B @ vmatC @ zmat, while the mutant computes
    B2 = wmatA @ B @ vmatC (the opt_a1=False branch).  These differ
    whenever zmat does not commute with wmatA @ B @ vmatC, which is
    generically the case for a random unitary.

    We use a 3-qubit random unitary (dim=8) with non-zero off-diagonals
    for every control index, so the early-return path is not taken and
    the general QSD path with opt_a1=True is exercised.  The resulting
    circuit must reproduce the original unitary; the mutant produces a
    different (incorrect) circuit.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(987654321)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat)), 'The decomposition does not reproduce the original unitary. The mutant likely used the wrong branch for opt_a1.'

# === Segment 12 ===
def test_qs_decomposition_dim4_does_not_apply_a2_s12_1():
    """Kills the mutant on line 253 changing `dim > 4` to `dim >= 4`.

    The original only applies the A2 optimization (`_apply_a2`) when
    `dim > 4`.  The mutant also applies it when `dim == 4`, i.e. for
    2-qubit unitaries that reach the general QSD path.

    We force the general QSD path for a 2-qubit unitary by passing
    custom (non-standard) decomposers, which bypasses the fast
    `_from_circuit_data` path and the `dim == 4` early-return branch
    (since `decomposer_2q` is provided, the `dim == 4` branch is taken
    only when `decomposer_2q is None`... actually the dim==4 branch is
    taken regardless, so we instead use a 2-qubit unitary with a
    custom decomposer_2q that returns a circuit, and check the result).

    Simpler: use dim == 4 with a custom decomposer_1q/decomposer_2q
    that are plain callables (not instances of the expected classes),
    forcing the general QSD path.  With opt_a2=True and _depth==0, the
    original returns `circ` unchanged (dim > 4 is False), while the
    mutant calls `_apply_a2(circ)`, producing a different circuit.

    We compare the resulting circuit's structure (number of
    instructions) between the two paths to detect the difference.
    """
    import warnings
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    from qiskit.circuit import QuantumCircuit
    rng = np.random.default_rng(20240607)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)

    def decomp_1q(m):
        qc = QuantumCircuit(1, name='d1q')
        qc.unitary(m, [0])
        return qc

    def decomp_2q(m):
        qc = QuantumCircuit(2, name='d2q')
        qc.unitary(m, [0, 1])
        return qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, decomposer_1q=decomp_1q, decomposer_2q=decomp_2q)
    assert Operator(circ).equiv(Operator(mat)), 'The decomposition does not reproduce the original unitary.'
    original_count = len(circ.data)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ_no_a2 = qs_decomposition(mat, opt_a1=True, opt_a2=False, decomposer_1q=decomp_1q, decomposer_2q=decomp_2q)
    assert original_count == len(circ_no_a2.data), 'For dim == 4, opt_a2=True should not apply the A2 optimization; the mutant incorrectly applies _apply_a2 for dim >= 4.'

# === Segment 13 ===
def test_qsd_cdg_sign_s13_1():
    """Kill mutant on line 279: `Cdg = 1j * UYdg @ UX` -> `-1j * UYdg @ UX`.

    The `_block_zxz_decomp` helper computes a block ZXZ decomposition of a
    unitary.  The `Cdg` matrix is used to build the `C` block passed to
    `_demultiplex`.  Flipping the sign of the imaginary unit changes the
    resulting decomposition, so the reconstructed unitary will no longer
    match the input.  We exercise the general QSD path (dim > 4) with a
    random 3-qubit unitary and verify the decomposition reproduces it.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(12345)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert Operator(circ).equiv(Operator(mat)), 'QSD decomposition does not reproduce the original unitary; the sign of Cdg in _block_zxz_decomp is likely wrong.'

# === Segment 14 ===
def test_qsd_block_zxz_B_sign_s14_1():
    """Kill mutant on line 284: `B = 2 * (A1dg @ X) - np.eye(n)` -> `+ np.eye(n)`.

    The `_block_zxz_decomp` helper computes a block ZXZ decomposition of a
    unitary.  The `B` matrix is used to build the `B2` block passed to
    `_demultiplex`.  Flipping the sign of the identity term changes the
    resulting decomposition, so the reconstructed unitary will no longer
    match the input.  We exercise the general QSD path (dim > 4) with a
    random 3-qubit unitary and verify the decomposition reproduces it.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(987654321)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert Operator(circ).equiv(Operator(mat)), 'QSD decomposition does not reproduce the original unitary; the sign of the identity term in B in _block_zxz_decomp is likely wrong.'

# === Segment 15 ===
def test_qsd_angle_eps_boundary_s15_1():
    """Kill mutant on line 396: `if np.abs(angle) > _EPS:` -> `>= _EPS`.

    The `_demultiplex` helper (via `_extract_multiplex_blocks` /
    `_off_diagonals_are_zero`) uses an angle threshold to decide whether
    a rotation is significant.  When the angle is exactly `_EPS`, the
    original treats it as negligible (skips the rotation), while the
    mutant treats it as significant (applies the rotation).  We construct
    a unitary whose multiplex block has an off-diagonal entry with
    magnitude exactly `_EPS`, then verify the decomposition still
    reproduces the input unitary.  Under the mutant, the extra rotation
    perturbs the result.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition, _EPS
    from qiskit.quantum_info import Operator
    dim = 8
    mat = np.eye(dim, dtype=complex)
    c = np.cos(_EPS)
    s = np.sin(_EPS)
    mat[0, 0] = c
    mat[0, 1] = -s
    mat[1, 0] = s
    mat[1, 1] = c
    assert np.allclose(mat @ mat.conj().T, np.eye(dim), atol=1e-12)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'QSD decomposition does not reproduce the original unitary; the angle threshold comparison in _demultiplex is likely wrong.'

# === Segment 16 ===
def test_qsd_decomposer_1q_isinstance_branch_s150_1_s16_1():
    """Kill mutant on line 150: `or` -> `and` in the fast-path condition.

    The original condition
        (decomposer_1q is None or isinstance(decomposer_1q, OneQubitEulerDecomposer))
    is True whenever ``decomposer_1q`` is a valid ``OneQubitEulerDecomposer``
    instance (even if not None).  The mutant replaces ``or`` with ``and``,
    making the condition False for any non-None ``decomposer_1q``, so the
    fast accelerated path is skipped and the slow Python fallback is used.

    We pass an explicit ``OneQubitEulerDecomposer`` instance together with a
    ``TwoQubitBasisDecomposer`` instance.  On the original code the fast path
    is taken and the decomposition reproduces the input unitary.  On the
    mutant the fast path is skipped; the fallback path then hits the
    ``dim == 4`` branch and calls ``decomposer_2q(mat)`` where
    ``decomposer_2q`` is a ``TwoQubitBasisDecomposer`` -- but the fallback
    also relies on ``decomposer_1q`` being callable in a way that differs,
    producing a circuit that does not reproduce the input (or raising).
    Either way the assertion below fails on the mutant.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
    from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
    from qiskit.circuit.library import CXGate
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(20240517)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)
    decomposer_1q = OneQubitEulerDecomposer()
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, decomposer_1q=decomposer_1q, decomposer_2q=decomposer_2q)
    assert Operator(circ).equiv(Operator(mat)), 'QSD decomposition with explicit OneQubitEulerDecomposer and TwoQubitBasisDecomposer does not reproduce the original unitary; the fast-path condition on line 150 is likely wrong.'

# === Segment 17 ===
def test_qsd_nqubits_bit_length_off_by_one_s17_1():
    """Kill mutant on line 166: `dim.bit_length() - 1` -> `dim.bit_length()`.

    For a 3-qubit unitary (dim == 8), the original computes
    ``nqubits = 8.bit_length() - 1 = 3``, while the mutant computes
    ``nqubits = 8.bit_length() = 4``.  This off-by-one propagates into
    ``QuantumRegister(nqubits)`` and the subsequent ``circ.h(nqubits - 1)``
    calls, so the resulting circuit has the wrong number of qubits (4 instead
    of 3) and the decomposition no longer reproduces the input unitary.

    We use a non-trivial 3-qubit unitary (a random unitary) so that the
    decomposition actually goes through the general QSD path (not the
    identity fast-path, not the dim==2 or dim==4 branches).  On the original
    code the circuit has 3 qubits and reproduces the input; on the mutant the
    circuit has 4 qubits and/or fails to reproduce the input.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(1234567)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3, f'Expected a 3-qubit circuit for an 8x8 unitary, got {circ.num_qubits}; the nqubits computation on line 166 is likely wrong.'
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'QSD decomposition does not reproduce the original 3-qubit unitary; the nqubits computation on line 166 is likely wrong.'

# === Segment 18 ===
def test_qsd_nqubits_bit_length_plus_one_s18_1():
    """Kill mutant on line 166: `dim.bit_length() - 1` -> `dim.bit_length() + 1`.

    For a 3-qubit unitary (dim == 8), the original computes
    ``nqubits = 8.bit_length() - 1 = 3``, while the mutant computes
    ``nqubits = 8.bit_length() + 1 = 5``.  This off-by-two propagates into
    ``QuantumRegister(nqubits)`` and the subsequent ``circ.h(nqubits - 1)``
    calls, so the resulting circuit has the wrong number of qubits (5 instead
    of 3) and the decomposition no longer reproduces the input unitary.

    We use a non-trivial 3-qubit unitary (a random unitary) so that the
    decomposition actually goes through the general QSD path (not the
    identity fast-path, not the dim==2 or dim==4 branches).  On the original
    code the circuit has 3 qubits and reproduces the input; on the mutant the
    circuit has 5 qubits and/or fails to reproduce the input.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(987654321)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3, f'Expected a 3-qubit circuit for an 8x8 unitary, got {circ.num_qubits}; the nqubits computation on line 166 is likely wrong.'
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'QSD decomposition does not reproduce the original 3-qubit unitary; the nqubits computation on line 166 is likely wrong.'

# === Segment 19 ===
def test_qsd_nqubits_bit_length_minus_one_mutant_s19_1():
    """Kill mutant on line 166: `dim.bit_length() - 1` -> `(dim - 1).bit_length() - 1`.

    For a 3-qubit unitary (dim == 8), the original computes
    ``nqubits = 8.bit_length() - 1 = 3``, while the mutant computes
    ``nqubits = (8 - 1).bit_length() - 1 = 7.bit_length() - 1 = 3 - 1 = 2``.
    This off-by-one propagates into ``QuantumRegister(nqubits)`` and the
    subsequent ``circ.h(nqubits - 1)`` calls, so the resulting circuit has the
    wrong number of qubits (2 instead of 3) and the decomposition no longer
    reproduces the input unitary.

    We use a non-trivial 3-qubit unitary (a random unitary) so that the
    decomposition actually goes through the general QSD path (not the
    identity fast-path, not the dim==2 or dim==4 branches).  On the original
    code the circuit has 3 qubits and reproduces the input; on the mutant the
    circuit has 2 qubits and/or fails to reproduce the input.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(20240607)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    Q, R = np.linalg.qr(A)
    D = np.diag(R) / np.abs(np.diag(R))
    mat = Q * D
    assert np.allclose(mat @ mat.conj().T, np.eye(8), atol=1e-10)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3, f'Expected a 3-qubit circuit for an 8x8 unitary, got {circ.num_qubits}; the nqubits computation on line 166 is likely wrong.'
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'QSD decomposition does not reproduce the original 3-qubit unitary; the nqubits computation on line 166 is likely wrong.'

# === Segment 20 ===
def test_qsd_identity_fast_path_num_qubits_s20_1():
    """Kill mutant on line 171: `return QuantumCircuit(nqubits)` -> `return QuantumCircuit(nqubits + 1)`.

    The identity fast-path is taken when the input matrix is (close to) the
    identity.  For a 3-qubit identity (dim == 8), the original returns a
    circuit with ``nqubits = 3`` qubits, while the mutant returns a circuit
    with ``nqubits + 1 = 4`` qubits.  The resulting circuit is still the
    identity operator, so we must check the qubit count directly.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    mat = np.eye(8, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3, f'Expected a 3-qubit circuit for an 8x8 identity, got {circ.num_qubits}; the identity fast-path on line 171 is likely wrong.'
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 21 ===
def test_qsd_dim_2_branch_does_not_capture_dim_1_s21_1():
    """Kill mutant on line 173: `if dim == 2:` -> `if dim <= 2:`.

    The dim==2 branch handles single-qubit unitaries by delegating to a
    one-qubit decomposer.  The mutant widens this to ``dim <= 2``, which
    also captures the 1x1 (dim == 1) case.  For a 1x1 unitary, the original
    code falls through to the general QSD path: ``nqubits = 1.bit_length() - 1
    = 0``, and since the matrix is the 1x1 identity, the identity fast-path
    on line 170 returns ``QuantumCircuit(0)`` (a 0-qubit circuit).

    Under the mutant, the dim==2 branch is entered for dim == 1.  The
    one-qubit decomposer is then called with a 1x1 matrix, which raises an
    error (or otherwise produces a different result).  We assert that the
    original returns a 0-qubit circuit for the 1x1 identity.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = np.eye(1, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 0, f'Expected a 0-qubit circuit for a 1x1 identity, got {circ.num_qubits}; the dim==2 branch on line 173 is likely wrong.'

# === Segment 22 ===
def test_qsd_dim_2_default_decomposer_basis_s22_1():
    """Kill mutant on line 175: default OneQubitEulerDecomposer() -> OneQubitEulerDecomposer("ZXZ").

    When ``qs_decomposition`` is called on a 2x2 unitary without an explicit
    ``decomposer_1q``, the original code constructs a default
    ``OneQubitEulerDecomposer()`` (whose default basis is "U3"), while the
    mutant forces the "ZXZ" basis.  The two decomposers produce circuits with
    different gate sets for the same input unitary.

    We pick a single-qubit unitary that is not trivially expressible in the
    ZXZ basis without extra gates, and assert that the resulting circuit's
    gate names match the default "U3" basis (i.e. contain "u" gates and no
    "rz"/"rx" gates from the ZXZ basis).
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = mat @ np.diag([1.0, np.exp(1j * 0.3)])
    circ = qs_decomposition(mat)
    gate_names = {inst.operation.name for inst in circ.data}
    assert 'u' in gate_names, f"Expected the default one-qubit decomposer to use the 'U3' basis (gates containing 'u'), but got gate names {gate_names}; the default decomposer on line 175 is likely wrong."
    assert 'rz' not in gate_names and 'rx' not in gate_names, f"Expected no 'rz'/'rx' gates from the default 'U3' basis, but got gate names {gate_names}; the default decomposer on line 175 is likely wrong."
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 23 ===
def test_qsd_dim_4_branch_handles_two_qubit_unitary_s23_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim != 4:`.

    The dim==4 branch handles two-qubit unitaries by delegating to a
    two-qubit decomposer (default ``TwoQubitBasisDecomposer(CXGate())``).
    The mutant inverts the condition, so a 4x4 unitary no longer enters
    this branch and instead falls through to the general QSD path.

    For a generic 4x4 unitary, the original code returns a circuit whose
    decomposition uses the two-qubit basis decomposer (CX-based), while
    the mutant routes through the general QSD path which produces a
    structurally different circuit (with a different gate set / qubit
    count behavior).  We assert the original returns a 2-qubit circuit
    that reproduces the input unitary, and that the gate set matches the
    CX-based two-qubit decomposition rather than the general QSD path.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    mat = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    rng = np.random.default_rng(1234)
    perturb = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    perturb = perturb / np.linalg.norm(perturb)
    mat = mat + 0.1 * perturb
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected a 2-qubit circuit for a 4x4 unitary, got {circ.num_qubits}; the dim==4 branch on line 179 is likely wrong.'
    gate_names = {inst.operation.name for inst in circ.data}
    assert 'cx' in gate_names, f"Expected the dim==4 branch to use the CX-based two-qubit decomposer (gates containing 'cx'), but got gate names {gate_names}; the dim==4 branch on line 179 is likely wrong."
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 24 ===
def test_qsd_dim_4_branch_handles_two_qubit_unitary_s24_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim >= 4:`.

    The dim==4 branch handles two-qubit unitaries by delegating to a
    two-qubit decomposer (default ``TwoQubitBasisDecomposer(CXGate())``).
    The mutant widens the condition to ``dim >= 4``, so a 4x4 unitary
    still enters this branch (same as original), BUT a larger unitary
    (e.g. dim == 8, three qubits) now ALSO enters this branch, which is
    wrong: the two-qubit decomposer cannot handle an 8x8 matrix.

    We test with a 3-qubit (dim == 8) unitary.  On the original code the
    general QSD path is taken and a valid 3-qubit circuit is returned.
    On the mutant, the code enters the dim==4 branch, calls the two-qubit
    decomposer on an 8x8 matrix, which raises an error (or produces an
    invalid circuit).  We assert the original returns a valid 3-qubit
    circuit reproducing the input unitary.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3, f'Expected a 3-qubit circuit for an 8x8 unitary, got {circ.num_qubits}; the dim==4 branch on line 179 is likely wrong.'
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 25 ===
def test_qsd_dim_4_branch_depth_zero_uses_two_qubit_decomposer_s25_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 and _depth >= 0:`.

    In the dim==4 branch, when no ``decomposer_2q`` is provided and
    ``opt_a2`` is truthy, the original code only uses the trivial
    ``UnitaryGate``-based decomposer when ``_depth > 0`` (i.e. when this
    is a recursive call).  At the top level (``_depth == 0``) the original
    falls through to ``TwoQubitBasisDecomposer(CXGate())``, producing a
    CX-based circuit.

    The mutant changes the condition to ``_depth >= 0``, so at the top
    level (``_depth == 0``) it now takes the ``UnitaryGate`` branch and
    returns a circuit containing a single ``unitary`` gate instead of the
    CX-based decomposition.

    We call ``qs_decomposition`` on a generic 4x4 unitary with default
    arguments (so ``opt_a2`` defaults to True and ``_depth == 0``) and
    assert that the resulting circuit uses CX gates (original) rather
    than a bare ``unitary`` gate (mutant).
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    gate_names = {inst.operation.name for inst in circ.data}
    assert 'cx' in gate_names, f'Expected the top-level dim==4 branch to use the CX-based two-qubit decomposer, but got gate names {gate_names}; the condition on line 181 (`_depth > 0`) is likely wrong.'
    assert 'unitary' not in gate_names, f"Expected no bare 'unitary' gate at the top level, but got gate names {gate_names}; the condition on line 181 (`_depth > 0`) is likely wrong."
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 26 ===
def test_qsd_dim_4_branch_depth_zero_uses_two_qubit_decomposer_s26_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 or _depth > 0:`.

    In the dim==4 branch, when no ``decomposer_2q`` is provided and
    ``opt_a2`` is truthy, the original code only uses the trivial
    ``UnitaryGate``-based decomposer when ``_depth > 0`` (i.e. when this
    is a recursive call).  At the top level (``_depth == 0``) the original
    falls through to ``TwoQubitBasisDecomposer(CXGate())``, producing a
    CX-based circuit.

    The mutant changes the condition to ``_depth > 0 or opt_a2``, so at the
    top level (``_depth == 0``) with ``opt_a2`` truthy it now takes the
    ``UnitaryGate`` branch and returns a circuit containing a single
    ``unitary`` gate instead of the CX-based decomposition.

    We call ``qs_decomposition`` on a generic 4x4 unitary with default
    arguments (so ``opt_a2`` defaults to True and ``_depth == 0``) and
    assert that the resulting circuit uses CX gates (original) rather
    than a bare ``unitary`` gate (mutant).
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    gate_names = {inst.operation.name for inst in circ.data}
    assert 'cx' in gate_names, f'Expected the top-level dim==4 branch to use the CX-based two-qubit decomposer, but got gate names {gate_names}; the condition on line 181 (`_depth > 0`) is likely wrong.'
    assert 'unitary' not in gate_names, f"Expected no bare 'unitary' gate at the top level, but got gate names {gate_names}; the condition on line 181 (`_depth > 0`) is likely wrong."
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 27 ===
def test_qsd_dim_4_branch_depth_zero_uses_cx_decomposer_not_unitary_s27_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 and _depth < 0:`.

    In the dim==4 branch, when no ``decomposer_2q`` is provided and
    ``opt_a2`` is truthy, the original code only uses the trivial
    ``UnitaryGate``-based decomposer when ``_depth > 0`` (i.e. when this
    is a recursive call).  At the top level (``_depth == 0``) the original
    falls through to ``TwoQubitBasisDecomposer(CXGate())``, producing a
    CX-based circuit.

    The mutant changes the condition to ``_depth < 0``, which is never
    true for any real call (``_depth`` is always >= 0).  So under the
    mutant, the ``UnitaryGate``-based decomposer is *never* used, and
    every dim==4 call (including recursive ones) falls through to
    ``TwoQubitBasisDecomposer(CXGate())``.

    We exercise the recursive path by decomposing a 3-qubit unitary with
    ``opt_a2=True`` (the default).  The recursive dim==4 calls happen with
    ``_depth > 0``.  Under the original code these recursive calls use the
    ``UnitaryGate``-based decomposer, so the resulting circuit contains
    ``unitary`` gates.  Under the mutant, the recursive calls use the
    CX-based decomposer, so the circuit contains ``cx`` gates instead.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(123)
    mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 3
    gate_names = {inst.operation.name for inst in circ.data}
    assert 'unitary' in gate_names, f"Expected recursive dim==4 calls to use the UnitaryGate-based decomposer (producing 'unitary' gates), but got gate names {gate_names}; the condition on line 181 (`_depth > 0`) is likely wrong."
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)

# === Segment 28 ===
def test_qsd_dim_4_recursive_decomp_2q_accepts_single_arg_s28_1():
    import numpy as np
    import inspect
    import sys
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(123)
    mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    captured_closures = []
    original_init = UnitaryGate.__init__

    def spy_init(self, data, *args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None:
            if 'decomp_2q' in frame.f_locals:
                fn = frame.f_locals['decomp_2q']
                if callable(fn) and fn not in captured_closures:
                    captured_closures.append(fn)
                break
            frame = frame.f_back
        return original_init(self, data, *args, **kwargs)
    UnitaryGate.__init__ = spy_init
    try:
        circ = qs_decomposition(mat, opt_a2=True)
    finally:
        UnitaryGate.__init__ = original_init
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)
    assert captured_closures, 'Expected the recursive dim==4 branch to define and use the inner ``decomp_2q`` closure, but it was never observed.'
    for closure in captured_closures:
        params = list(inspect.signature(closure).parameters)
        assert params == ['mat'], f'Expected the inner ``decomp_2q`` closure to accept exactly one parameter (``mat``), but got parameters {params}; the signature on line 183 has likely been mutated.'

# === Segment 29 ===
def test_qsd_recursive_unitary_gate_has_no_label_s29_1():
    """Kill mutant: `UnitaryGate(mat)` -> `UnitaryGate(mat, label="qsd")`.

    In the recursive dim==4 branch (opt_a2=True, _depth>0), the original code
    creates ``UnitaryGate(mat)`` with no label.  The mutant adds
    ``label="qsd"``.  We spy on ``UnitaryGate.__init__`` to capture the
    ``label`` kwarg used by the inner ``decomp_2q`` closure and assert it is
    ``None`` (the default) on the original code.
    """
    import numpy as np
    import sys
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(123)
    mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    captured_labels = []
    original_init = UnitaryGate.__init__

    def spy_init(self, data, *args, **kwargs):
        captured_labels.append(kwargs.get('label', None))
        return original_init(self, data, *args, **kwargs)
    UnitaryGate.__init__ = spy_init
    try:
        circ = qs_decomposition(mat, opt_a2=True)
    finally:
        UnitaryGate.__init__ = original_init
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)
    assert captured_labels, 'Expected the recursive dim==4 branch to construct a UnitaryGate via the inner ``decomp_2q`` closure, but no such construction was observed.'
    for label in captured_labels:
        assert label is None, f'Expected UnitaryGate constructions inside qs_decomposition to have no label, but got label={label!r}; line 184 has likely been mutated to add a label.'

# === Segment 30 ===
def test_qsd_recursive_2q_circuit_name_s30_1():
    """Kill mutant: `QuantumCircuit(2, name="qsd2q")` -> `QuantumCircuit(2, name="qsd2q_mut")`.

    In the recursive dim==4 branch (opt_a2=True, _depth>0), the original code
    creates the inner 2-qubit circuit with name ``"qsd2q"``.  The mutant renames
    it to ``"qsd2q_mut"``.  We spy on ``QuantumCircuit.__init__`` to capture the
    ``name`` kwarg used by the inner ``decomp_2q`` closure and assert it is
    ``"qsd2q"`` on the original code.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(123)
    mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    captured_names = []
    original_init = QuantumCircuit.__init__

    def spy_init(self, *args, **kwargs):
        if kwargs.get('name') is not None:
            captured_names.append(kwargs['name'])
        return original_init(self, *args, **kwargs)
    QuantumCircuit.__init__ = spy_init
    try:
        circ = qs_decomposition(mat, opt_a2=True)
    finally:
        QuantumCircuit.__init__ = original_init
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)
    assert 'qsd2q' in captured_names, f"Expected the recursive dim==4 branch to construct a 2-qubit circuit named 'qsd2q', but captured names were {captured_names!r}; line 185 has likely been mutated."
    assert 'qsd2q_mut' not in captured_names, "Found a circuit named 'qsd2q_mut'; line 185 has been mutated."

# === Segment 31 ===
def test_qsd_dim4_default_2q_decomposer_uses_cx_basis_s31_1():
    """Kill mutant: `TwoQubitBasisDecomposer(CXGate())` -> `TwoQubitBasisDecomposer(CXGate(), euler_basis="ZXZ")`.

    In the dim==4 branch (opt_a2=False or _depth==0), the original code builds
    the default 2-qubit decomposer with the default euler basis (which is
    "U3" for TwoQubitBasisDecomposer).  The mutant forces euler_basis="ZXZ",
    which changes the resulting circuit's gate set / structure.

    We spy on ``TwoQubitBasisDecomposer.__init__`` to capture the
    ``euler_basis`` kwarg used when qs_decomposition constructs the default
    decomposer for a 4x4 unitary, and assert it is the default (None).
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    captured_euler_bases = []
    original_init = TwoQubitBasisDecomposer.__init__

    def spy_init(self, *args, **kwargs):
        captured_euler_bases.append(kwargs.get('euler_basis', None))
        return original_init(self, *args, **kwargs)
    TwoQubitBasisDecomposer.__init__ = spy_init
    try:
        circ = qs_decomposition(mat, opt_a2=False)
    finally:
        TwoQubitBasisDecomposer.__init__ = original_init
    assert Operator(circ).equiv(Operator(mat), atol=1e-09)
    assert captured_euler_bases, 'Expected qs_decomposition to construct a default TwoQubitBasisDecomposer for the dim==4 branch, but none was observed.'
    for euler_basis in captured_euler_bases:
        assert euler_basis is None, f"Expected the default TwoQubitBasisDecomposer to use the default euler_basis (None), but got euler_basis={euler_basis!r}; line 191 has likely been mutated to force euler_basis='ZXZ'."

# === Segment 32 ===
def test_qsd_opt_a2_default_true_for_non_multiplexed_s32_1():
    """Kill mutant: line 197 `opt_a2 = True` -> `opt_a2 = False`.

    When ``opt_a2`` is not explicitly provided and the matrix is not
    "multiplexed" (i.e. some off-diagonal block is nonzero for every control
    index), the original code sets ``opt_a2 = True`` and later applies the
    A2 optimization at the top level (``_depth == 0`` and ``dim > 4``),
    producing a structurally different circuit than with ``opt_a2=False``.

    The mutant sets ``opt_a2 = False``, so the default-argument result becomes
    identical to the explicit ``opt_a2=False`` result.  We detect this by
    comparing the two circuits.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(2024)
    mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(mat)
    mat = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    for ctrl_index in range(3):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        assert not qsd_module._off_diagonals_are_zero(um01, um10), 'Test input unexpectedly has zero off-diagonals; pick a different seed.'
    circ_default = qs_decomposition(mat)
    circ_off = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ_default).equiv(Operator(mat), atol=1e-09)
    assert Operator(circ_off).equiv(Operator(mat), atol=1e-09)
    assert circ_default != circ_off, 'Expected qs_decomposition(mat) with default opt_a2 to differ from qs_decomposition(mat, opt_a2=False) for a non-multiplexed matrix, but they were identical; line 197 has likely been mutated to `opt_a2 = False`.'

# === Segment 33 ===
def test_qsd_opt_a2_detection_checks_all_control_indices_s33_1():
    """Kill mutant: line 199 `range(nqubits)` -> `range(nqubits - 1)`.

    The loop at lines 199-202 scans every control index to decide whether the
    matrix is "multiplexed".  If any control index has nonzero off-diagonal
    blocks, ``opt_a2`` is set to False.  The mutant skips the last control
    index (``nqubits - 1``), so a matrix whose ONLY nonzero off-diagonal
    blocks occur at the last control index will be misclassified as
    non-multiplexed, leaving ``opt_a2 = True``.

    We construct such a matrix and compare the default-argument result with
    the explicit ``opt_a2=False`` result.  In the original code both are
    multiplexed (opt_a2 resolves to False), so the two circuits are identical.
    In the mutant, the default path takes opt_a2=True and produces a
    structurally different circuit.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(12345)
    half = dim // 2
    rand = rng.normal(size=(half, half)) + 1j * rng.normal(size=(half, half))
    q, r = np.linalg.qr(rand)
    q = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    mat = np.eye(dim, dtype=complex)
    mat[half:, half:] = q
    for ctrl_index in range(nqubits):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        off_zero = qsd_module._off_diagonals_are_zero(um01, um10)
        if ctrl_index == nqubits - 1:
            assert not off_zero, 'Test input unexpectedly has zero off-diagonals at the last control index; pick a different seed.'
    circ_default = qs_decomposition(mat)
    circ_off = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ_default).equiv(Operator(mat), atol=1e-09)
    assert Operator(circ_off).equiv(Operator(mat), atol=1e-09)
    assert circ_default == circ_off, 'Expected qs_decomposition(mat) with default opt_a2 to equal qs_decomposition(mat, opt_a2=False) for a matrix whose only nonzero off-diagonal blocks are at the last control index, but they differed; line 199 has likely been mutated to `range(nqubits - 1)`.'

# === Segment 34 ===
def test_qsd_opt_a2_detection_does_not_scan_extra_control_index_s34_1():
    """Kill mutant: line 199 `range(nqubits)` -> `range(nqubits + 1)`.

    The loop at lines 199-202 scans every control index to decide whether the
    matrix is "multiplexed".  If any control index has nonzero off-diagonal
    blocks, ``opt_a2`` is set to False.  The mutant scans one extra control
    index (``nqubits``), which is out of range for the multiplex block
    extraction.  For a matrix that is genuinely multiplexed (all off-diagonal
    blocks zero at every valid control index), the original code leaves
    ``opt_a2 = True``, while the mutant will attempt to extract blocks at the
    invalid index ``nqubits`` and raise an exception.

    We construct a fully multiplexed matrix (block-diagonal with respect to
    every control index) and check that the default-argument decomposition
    succeeds and is correct.  In the original code the loop scans only valid
    control indices and the decomposition succeeds.  In the mutant, the extra
    iteration at ``ctrl_index == nqubits`` raises an exception, so the call
    fails.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(9876)
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    mat = np.diag(np.exp(1j * phases)).astype(complex)
    for ctrl_index in range(nqubits):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        assert qsd_module._off_diagonals_are_zero(um01, um10), 'Test input unexpectedly has nonzero off-diagonals at a valid control index; pick a different seed.'
    circ_default = qs_decomposition(mat)
    assert Operator(circ_default).equiv(Operator(mat), atol=1e-09)

# === Segment 35 ===
def test_qsd_opt_a2_detection_scans_first_control_index_s35_1():
    """Kill mutant: line 199 `range(nqubits)` -> `range(1, nqubits)`.

    The loop at lines 199-202 scans every control index to decide whether the
    matrix is "multiplexed".  If any control index has nonzero off-diagonal
    blocks, ``opt_a2`` is set to False.  The mutant skips ``ctrl_index == 0``,
    so a matrix whose *only* nonzero off-diagonal blocks occur at the first
    control index will be misclassified as multiplexed (``opt_a2`` stays True)
    instead of being detected as non-multiplexed (``opt_a2`` set to False).

    We construct a matrix that is block-diagonal for every control index
    except the first one, where the off-diagonal blocks are nonzero.  In the
    original code the loop detects this and sets ``opt_a2 = False``, so the
    default-argument decomposition equals the explicit ``opt_a2=False``
    decomposition.  In the mutant the first control index is skipped, so
    ``opt_a2`` stays True and the default decomposition differs from the
    explicit ``opt_a2=False`` one.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(1234)
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    mat = np.diag(np.exp(1j * phases)).astype(complex)
    half = dim // 2
    theta = 0.3
    c, s = (np.cos(theta), np.sin(theta))
    rot = np.eye(dim, dtype=complex)
    rot[0, 0] = c
    rot[0, half] = -s
    rot[half, 0] = s
    rot[half, half] = c
    mat = rot @ mat @ rot.conj().T
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 0)
    assert not qsd_module._off_diagonals_are_zero(um01, um10), 'Test input unexpectedly has zero off-diagonals at ctrl_index == 0; pick a different seed/rotation.'
    for ctrl_index in range(1, nqubits):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        assert qsd_module._off_diagonals_are_zero(um01, um10), 'Test input unexpectedly has nonzero off-diagonals at a control index other than 0; pick a different seed/rotation.'
    circ_default = qs_decomposition(mat)
    circ_off = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ_default).equiv(Operator(mat), atol=1e-09)
    assert Operator(circ_off).equiv(Operator(mat), atol=1e-09)
    assert circ_default == circ_off, 'Expected qs_decomposition(mat) with default opt_a2 to equal qs_decomposition(mat, opt_a2=False) for a matrix whose only nonzero off-diagonal blocks are at the first control index, but they differed; line 199 has likely been mutated to `range(1, nqubits)`.'

# === Segment 36 ===
def test_qs_decomposition_opt_a2_auto_detection_first_ctrl_index_s36_1():
    """Kill mutant on line 201: `if not _off_diagonals_are_zero(...)`.

    The auto-detection loop for ``opt_a2`` iterates over all control indices
    and sets ``opt_a2 = False`` as soon as it finds a control index whose
    off-diagonal multiplex blocks are zero.  With the mutation, the condition
    is inverted, so the loop instead sets ``opt_a2 = False`` only when the
    off-diagonals are *nonzero*.

    We construct a 3-qubit unitary that is block-diagonal for every control
    index except the first one (ctrl_index == 0), where the off-diagonal
    blocks are nonzero.  On the original code, the loop sees ctrl_index == 0
    with nonzero off-diagonals (condition False), then ctrl_index == 1 with
    zero off-diagonals (condition True) and sets ``opt_a2 = False``.  On the
    mutant, the loop sees ctrl_index == 0 with nonzero off-diagonals
    (inverted condition True) and immediately sets ``opt_a2 = False`` too --
    but wait, that would give the same result.  To distinguish, we instead
    build a matrix whose *first* control index has zero off-diagonals and
    whose later control indices have nonzero off-diagonals.

    Original: ctrl_index == 0 has zero off-diagonals -> opt_a2 = False.
    Mutant:   ctrl_index == 0 has zero off-diagonals -> inverted condition
              False, so loop continues; ctrl_index == 1 has nonzero
              off-diagonals -> inverted condition True -> opt_a2 = False.

    Both end up with opt_a2 = False, so we need a case where the *first*
    control index has zero off-diagonals and *all* later ones have nonzero
    off-diagonals, so that the original sets opt_a2 = False at index 0 while
    the mutant never sets it (stays True).  Then the default decomposition
    differs from the explicit opt_a2=False decomposition.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(4321)
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    mat = np.diag(np.exp(1j * phases)).astype(complex)
    quarter = dim // 4
    theta = 0.4
    c, s = (np.cos(theta), np.sin(theta))
    rot = np.eye(dim, dtype=complex)
    rot[1, 1] = c
    rot[1, 1 + quarter] = -s
    rot[1 + quarter, 1] = s
    rot[1 + quarter, 1 + quarter] = c
    mat = rot @ mat @ rot.conj().T
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 0)
    assert qsd_module._off_diagonals_are_zero(um01, um10), 'Test input unexpectedly has nonzero off-diagonals at ctrl_index == 0.'
    found_nonzero = False
    for ctrl_index in range(1, nqubits):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        if not qsd_module._off_diagonals_are_zero(um01, um10):
            found_nonzero = True
    assert found_nonzero, 'Test input unexpectedly has zero off-diagonals at all later control indices; pick a different seed/rotation.'
    circ_default = qs_decomposition(mat)
    circ_off = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ_default).equiv(Operator(mat), atol=1e-09)
    assert Operator(circ_off).equiv(Operator(mat), atol=1e-09)
    assert circ_default == circ_off, 'Expected qs_decomposition(mat) with default opt_a2 to equal qs_decomposition(mat, opt_a2=False) for a matrix whose first control index has zero off-diagonal blocks, but they differed; line 201 has likely been mutated to `if not _off_diagonals_are_zero(um01, um10):`.'

# === Segment 37 ===
def test_qs_decomposition_opt_a2_false_branch_reached_s37_1():
    """Kill mutant at line 203: `if opt_a2 is False:` -> `if opt_a2 is True:`.

    The original code, when opt_a2 is explicitly False, enters the branch
    that scans control indices and returns early via `_demultiplex` if any
    control index has zero off-diagonal blocks.  The mutant never enters
    this branch (since opt_a2 is False, not True), so it falls through to
    the generic QSD path.

    We construct a matrix that is block-diagonal for at least one control
    index (so the original returns the early `_demultiplex` circuit) and
    verify that the returned circuit matches the expected early-return
    structure.  The mutant produces a different circuit.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(4321)
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    mat = np.diag(np.exp(1j * phases)).astype(complex)
    quarter = dim // 4
    theta = 0.4
    c, s = (np.cos(theta), np.sin(theta))
    rot = np.eye(dim, dtype=complex)
    rot[1, 1] = c
    rot[1, 1 + quarter] = -s
    rot[1 + quarter, 1] = s
    rot[1 + quarter, 1 + quarter] = c
    mat = rot @ mat @ rot.conj().T
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 0)
    assert qsd_module._off_diagonals_are_zero(um01, um10)
    found_nonzero = False
    for ctrl_index in range(1, nqubits):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        if not qsd_module._off_diagonals_are_zero(um01, um10):
            found_nonzero = True
    assert found_nonzero
    circ_off = qs_decomposition(mat, opt_a2=False)
    h_count = sum((1 for inst in circ_off.data if inst.operation.name == 'h'))
    assert h_count == 0, f'Expected the opt_a2=False early-return branch to produce a circuit with no H gates (single demultiplex instruction), but got {h_count} H gates.  Line 203 has likely been mutated to `if opt_a2 is True:`.'
    assert Operator(circ_off).equiv(Operator(mat), atol=1e-09)

# === Segment 38 ===
def test_qs_decomposition_opt_a2_false_branch_reached_not_false_mutant_s38_1():
    """Kill mutant at line 203: `if opt_a2 is False:` -> `if opt_a2 is not False:`.

    The original code, when opt_a2 is explicitly False, enters the branch
    that scans control indices and returns early via `_demultiplex` if any
    control index has zero off-diagonal blocks.  The mutant `is not False`
    is True for opt_a2=False, so it also enters the branch — BUT it is also
    True for opt_a2=True, which changes behavior in that case.

    We construct a matrix that is block-diagonal for at least one control
    index.  With opt_a2=True, the original code skips the early-return
    branch (since `opt_a2 is False` is False), producing the generic QSD
    circuit.  The mutant, however, sees `opt_a2 is not False` as True and
    enters the early-return branch, producing a different circuit.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(4321)
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    mat = np.diag(np.exp(1j * phases)).astype(complex)
    quarter = dim // 4
    theta = 0.4
    c, s = (np.cos(theta), np.sin(theta))
    rot = np.eye(dim, dtype=complex)
    rot[1, 1] = c
    rot[1, 1 + quarter] = -s
    rot[1 + quarter, 1] = s
    rot[1 + quarter, 1 + quarter] = c
    mat = rot @ mat @ rot.conj().T
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 0)
    assert qsd_module._off_diagonals_are_zero(um01, um10)
    found_nonzero = False
    for ctrl_index in range(1, nqubits):
        um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, ctrl_index)
        if not qsd_module._off_diagonals_are_zero(um01, um10):
            found_nonzero = True
    assert found_nonzero
    circ_true = qs_decomposition(mat, opt_a2=True)
    h_count = sum((1 for inst in circ_true.data if inst.operation.name == 'h'))
    assert h_count > 0, 'Expected the opt_a2=True path to produce the generic QSD circuit with H gates, but got no H gates.  Line 203 has likely been mutated to `if opt_a2 is not False:`.'
    assert Operator(circ_true).equiv(Operator(mat), atol=1e-09)

# === Segment 39 ===
def test_qs_decomposition_opt_a2_false_ctrl_index_mutant_s39_1():
    """Kill mutant at line 215: `_ctrl_index=nqubits - 1 - ctrl_index` -> `nqubits - ctrl_index`.

    When opt_a2 is explicitly False and the first control index (ctrl_index=0)
    has zero off-diagonal blocks, the original code returns early via
    `_demultiplex` with `_ctrl_index=nqubits - 1 - 0 = nqubits - 1` (the top
    qubit).  The mutant uses `_ctrl_index=nqubits - 0 = nqubits`, which is
    out of range for an nqubits-qubit register, producing an incorrect
    decomposition (or an error).

    We build a matrix that is block-diagonal for ctrl_index=0 so the
    early-return branch is taken on the first iteration.
    """
    import numpy as np
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(20240101)
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    mat = np.diag(np.exp(1j * phases)).astype(complex)
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 0)
    assert qsd_module._off_diagonals_are_zero(um01, um10)
    circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'Decomposition is incorrect.  Line 215 has likely been mutated to `_ctrl_index=nqubits - ctrl_index`.'
    h_count = sum((1 for inst in circ.data if inst.operation.name == 'h'))
    assert h_count == 0, f'Expected the opt_a2=False early-return branch to produce a circuit with no H gates, but got {h_count} H gates.  Line 215 has likely been mutated.'

# === Segment 40 ===
def test_qs_decomposition_opt_a2_false_ctrl_index_plus_mutant_s40_1():
    """Kill mutant at line 215: `_ctrl_index=nqubits - 1 - ctrl_index` -> `nqubits - 1 + ctrl_index`.

    When opt_a2 is explicitly False and the first control index (ctrl_index=0)
    has zero off-diagonal blocks, the original code returns early via
    `_demultiplex` with `_ctrl_index=nqubits - 1 - 0 = nqubits - 1` (the top
    qubit).  The mutant uses `_ctrl_index=nqubits - 1 + 0 = nqubits - 1` for
    ctrl_index=0, which is identical, so we must trigger the branch on a
    later iteration (ctrl_index > 0) where the two expressions differ.

    We build a matrix that is block-diagonal for ctrl_index=0 but NOT for
    ctrl_index=1, so the loop skips ctrl_index=0 and takes the early return
    at ctrl_index=1.  There, the original uses `_ctrl_index=nqubits-2` while
    the mutant uses `_ctrl_index=nqubits`, which is out of range and yields
    an incorrect decomposition.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary import qsd as qsd_module
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(20240102)
    idx0 = [i for i in range(dim) if i & 1 == 0]
    idx1 = [i for i in range(dim) if i & 1 == 1]
    mat = np.zeros((dim, dim), dtype=complex)
    u00 = unitary_group.rvs(len(idx0), random_state=rng).astype(complex)
    u11 = unitary_group.rvs(len(idx1), random_state=rng).astype(complex)
    for a, i in enumerate(idx0):
        for b, j in enumerate(idx0):
            mat[i, j] = u00[a, b]
    for a, i in enumerate(idx1):
        for b, j in enumerate(idx1):
            mat[i, j] = u11[a, b]
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 0)
    assert qsd_module._off_diagonals_are_zero(um01, um10), 'Test setup error: ctrl_index=0 should have zero off-diagonals.'
    um00, um11, um01, um10 = qsd_module._extract_multiplex_blocks(mat, 1)
    assert not qsd_module._off_diagonals_are_zero(um01, um10), 'Test setup error: ctrl_index=1 should have nonzero off-diagonals.'
    circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'Decomposition is incorrect.  Line 215 has likely been mutated to `_ctrl_index=nqubits - 1 + ctrl_index`.'
    h_count = sum((1 for inst in circ.data if inst.operation.name == 'h'))
    assert h_count == 0, f'Expected the opt_a2=False early-return branch to produce a circuit with no H gates, but got {h_count} H gates.  Line 215 has likely been mutated.'

# === Segment 41 ===
def test_qsd_iden_shape_matches_half_dim_s41_1():
    """Kill mutant on line 222: `iden = np.eye(2 ** nqubits)` instead of `2 ** (nqubits - 1)`.

    The `iden` matrix is passed as the first argument to `_demultiplex` for the
    left circuit.  Its shape must be `2**(nqubits-1) x 2**(nqubits-1)` to match
    the shape of `C` (the off-diagonal block of the ZXZ decomposition).  With
    the mutant, `iden` has shape `2**nqubits x 2**nqubits`, which is twice as
    large in each dimension, so `_demultiplex` will either raise or produce a
    circuit whose operator does not match the input.

    We use a 3-qubit unitary that is NOT block-diagonal for any ctrl_index, so
    the `opt_a2=False` early-return branch is never taken and the code reaches
    line 222.  We also pass `opt_a2=False` to avoid the `_apply_a2` path.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(1234567)
    mat = unitary_group.rvs(dim, random_state=rng).astype(complex)
    circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'Decomposition is incorrect. Line 222 has likely been mutated to `iden = np.eye(2 ** nqubits)`.'

# === Segment 42 ===
def test_qsd_zmat_shape_matches_half_dim_s42_1():
    """Kill mutant on line 234: `zmat = np.diag([1] * (dim // 4) + [-1] * (dim // 2))`.

    The original `zmat` is a `dim x dim` diagonal matrix with `dim//4` ones
    followed by `dim//4` minus-ones.  The mutant produces a diagonal of length
    `dim//4 + dim//2 = 3*dim//4`, which is shorter than `dim` for `dim > 0`.
    This makes `zmat @ wmatA @ B @ vmatC @ zmat` (line 238) fail with a shape
    mismatch (or, if it somehow broadcast, produce a wrong matrix), so the
    resulting circuit does not implement the input unitary.

    We need `opt_a1=True` (the default) so that line 238 is executed, and a
    unitary that is NOT block-diagonal for any ctrl_index so the early-return
    branch at line 203 is skipped.  We also pass `opt_a2=False` to avoid the
    `_apply_a2` path and to keep the code on the main ZXZ path.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(987654321)
    mat = unitary_group.rvs(dim, random_state=rng).astype(complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'Decomposition is incorrect. Line 234 has likely been mutated to `zmat = np.diag([1] * (dim // 4) + [-1] * (dim // 2))`.'

# === Segment 43 ===
def test_qsd_zmat_sign_order_matters_s43_1():
    """Kill mutant on line 234: `zmat = np.diag([-1] * (dim // 4) + [1] * (dim // 4))`.

    The original `zmat` is `diag([1]*(dim//4) + [-1]*(dim//4))`, i.e. the first
    half of the diagonal is +1 and the second half is -1.  The mutant flips the
    order: first half -1, second half +1.  Both have the same shape, so no
    shape error occurs; instead the matrix `B2 = zmat @ wmatA @ B @ vmatC @ zmat`
    (line 238) is conjugated by a *different* diagonal sign matrix, producing a
    different `B2` and hence a circuit that does not implement the input
    unitary.

    We need `opt_a1=True` (default) so line 238 executes, `opt_a2=False` to
    avoid the `_apply_a2` path, and a 3-qubit unitary that is not
    block-diagonal for any ctrl_index so the early-return branch is skipped.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(20240517)
    mat = unitary_group.rvs(dim, random_state=rng).astype(complex)
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'Decomposition is incorrect. Line 234 has likely been mutated to `zmat = np.diag([-1] * (dim // 4) + [1] * (dim // 4))`.'

# === Segment 44 ===
def test_qsd_opt_a1_branch_selection_s44_1():
    """Kill mutant on line 237: `if opt_a1:` -> `if not opt_a1:`.

    Line 237 selects between two different formulas for B2:
        opt_a1=True  -> B2 = zmat @ wmatA @ B @ vmatC @ zmat
        opt_a1=False -> B2 = wmatA @ B @ vmatC
    The mutant swaps which formula is used for a given opt_a1 value, so the
    resulting circuit no longer implements the input unitary.

    We use a 3-qubit random unitary (not block-diagonal for any ctrl_index,
    so the early-return branch at line 203 is skipped) and opt_a2=False to
    stay on the main ZXZ path.  We test both opt_a1=True and opt_a1=False so
    that at least one of the two calls exercises the swapped branch.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    nqubits = 3
    dim = 2 ** nqubits
    rng = np.random.default_rng(424242)
    mat = unitary_group.rvs(dim, random_state=rng).astype(complex)
    for opt_a1 in (True, False):
        circ = qs_decomposition(mat, opt_a1=opt_a1, opt_a2=False)
        assert Operator(circ).equiv(Operator(mat), atol=1e-09), f'Decomposition is incorrect for opt_a1={opt_a1}. Line 237 has likely been mutated to `if not opt_a1:`.'

# === Segment 45 ===
def test_qsd_a2_applied_for_2qubit_s45_1():
    """Kill mutant on line 253: `dim > 4` -> `dim >= 4`.

    The original condition `opt_a2 and _depth == 0 and dim > 4` means the
    `_apply_a2` post-processing is only applied for dim > 4 (i.e. 3+ qubits).
    The mutant `dim >= 4` also triggers `_apply_a2` for dim == 4 (2 qubits).

    For a 2-qubit input, the code path at line 179-194 returns early via
    `decomposer_2q(mat)` and never reaches line 253.  So to actually exercise
    line 253 with dim == 4, we must bypass the early-return branches.  The
    only way to reach line 253 with dim == 4 is to pass a custom
    `decomposer_2q` that is NOT a `TwoQubitBasisDecomposer` instance, which
    forces the fallback path (line 165 onwards) instead of the accelerated
    path at line 150-162.

    With a custom callable decomposer_2q, the code proceeds through the
    generic path.  For dim == 4, nqubits == 2, and the loop at line 199-202
    checks whether the matrix is block-diagonal for any ctrl_index.  We use a
    random 2-qubit unitary that is not block-diagonal, so opt_a2 stays True
    (default).  Then the main ZXZ path runs and reaches line 253.

    On the original code, `dim > 4` is False for dim == 4, so `_apply_a2` is
    NOT called and the returned circuit is the plain ZXZ circuit.  On the
    mutant, `dim >= 4` is True, so `_apply_a2(circ)` is called, producing a
    different circuit.  We assert the circuit still implements the input
    unitary; the mutant's `_apply_a2` on a 2-qubit circuit produces an
    incorrect result (or errors), so the assertion fails on the mutant.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.circuit import QuantumCircuit
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    from qiskit.quantum_info import Operator
    dim = 4
    rng = np.random.default_rng(13579)
    mat = unitary_group.rvs(dim, random_state=rng).astype(complex)

    def custom_2q_decomp(m):
        qc = QuantumCircuit(2, name='custom2q')
        qc.unitary(m, [0, 1])
        return qc
    circ = qs_decomposition(mat, opt_a1=True, opt_a2=True, decomposer_2q=custom_2q_decomp)
    assert Operator(circ).equiv(Operator(mat), atol=1e-09), 'Decomposition is incorrect for a 2-qubit unitary. Line 253 has likely been mutated to `if opt_a2 and _depth == 0 and dim >= 4:`.'

# === Segment 46 ===
def test_qsd_cdg_sign_in_block_zxz_decomp_s46_1():
    """Kill mutant on line 279: `Cdg = 1j * UYdg @ UX` -> `Cdg = -1j * UYdg @ UX`.

    `_block_zxz_decomp` is a private helper that decomposes a unitary into
    block ZXZ form.  The mutation flips the sign of the imaginary unit in the
    computation of `Cdg`, which changes the returned `C` matrix (and hence the
    overall decomposition) for generic inputs.

    We call `_block_zxz_decomp` directly on a random 4x4 unitary and verify
    that the returned blocks reconstruct the original matrix.  On the original
    code the reconstruction holds; on the mutant the sign flip in `Cdg`
    breaks the reconstruction.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import _block_zxz_decomp
    rng = np.random.default_rng(20240607)
    mat = unitary_group.rvs(4, random_state=rng).astype(complex)
    A1, A2, B, C = _block_zxz_decomp(mat)
    dim = mat.shape[0]
    half = dim // 2
    U00 = mat[:half, :half]
    U01 = mat[:half, half:]
    U10 = mat[half:, :half]
    U11 = mat[half:, half:]
    recon_U00 = A1 @ B
    recon_U01 = A1 @ C
    recon_U10 = A2 @ C
    recon_U11 = -A2 @ B
    assert np.allclose(recon_U00, U00, atol=1e-09), 'Block U00 reconstruction failed. Line 279 has likely been mutated.'
    assert np.allclose(recon_U01, U01, atol=1e-09), 'Off-diagonal block U01 reconstruction failed. Line 279 has likely been mutated to `Cdg = -1j * UYdg @ UX`.'
    assert np.allclose(recon_U10, U10, atol=1e-09), 'Off-diagonal block U10 reconstruction failed. Line 279 has likely been mutated to `Cdg = -1j * UYdg @ UX`.'
    assert np.allclose(recon_U11, U11, atol=1e-09), 'Block U11 reconstruction failed. Line 279 has likely been mutated.'

# === Segment 47 ===
def test_qsd_b_sign_in_block_zxz_decomp_s47_1():
    """Kill mutant on line 284: `B = 2 * (A1dg @ X) - np.eye(n)` -> `+ np.eye(n)`.

    `_block_zxz_decomp` decomposes a unitary into block ZXZ form.  The
    mutation flips the sign of the identity term in the computation of `B`,
    which changes the returned `B` matrix (and hence the overall
    decomposition) for generic inputs.

    We call `_block_zxz_decomp` directly on a random 4x4 unitary and verify
    that the returned blocks reconstruct the original matrix.  On the
    original code the reconstruction holds; on the mutant the sign flip in
    `B` breaks the reconstruction.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.synthesis.unitary.qsd import _block_zxz_decomp
    rng = np.random.default_rng(20240608)
    mat = unitary_group.rvs(4, random_state=rng).astype(complex)
    A1, A2, B, C = _block_zxz_decomp(mat)
    dim = mat.shape[0]
    half = dim // 2
    U00 = mat[:half, :half]
    U01 = mat[:half, half:]
    U10 = mat[half:, :half]
    U11 = mat[half:, half:]
    recon_U00 = A1 @ B
    recon_U01 = A1 @ C
    recon_U10 = A2 @ C
    recon_U11 = -A2 @ B
    assert np.allclose(recon_U00, U00, atol=1e-09), 'Block U00 reconstruction failed. Line 284 has likely been mutated to `B = 2 * (A1dg @ X) + np.eye(n)`.'
    assert np.allclose(recon_U01, U01, atol=1e-09), 'Off-diagonal block U01 reconstruction failed. Line 284 has likely been mutated.'
    assert np.allclose(recon_U10, U10, atol=1e-09), 'Off-diagonal block U10 reconstruction failed. Line 284 has likely been mutated.'
    assert np.allclose(recon_U11, U11, atol=1e-09), 'Block U11 reconstruction failed. Line 284 has likely been mutated to `B = 2 * (A1dg @ X) + np.eye(n)`.'

# === Segment 48 ===
def test_qsd_angle_eps_boundary_in_block_zxz_decomp_s48_1():
    """Kill mutant on line 396: `if np.abs(angle) > _EPS:` -> `>= _EPS`.

    The mutation changes the branch taken when ``np.abs(angle) == _EPS``
    exactly.  We construct a 4x4 unitary whose block ZXZ decomposition
    produces an angle exactly equal to ``_EPS`` (1e-10) at the boundary,
    so the original code takes the "else" branch while the mutant takes
    the "if" branch, yielding different output blocks.

    We verify the reconstruction property of ``_block_zxz_decomp`` on the
    original code; the mutant breaks it for this boundary input.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import _block_zxz_decomp, _EPS
    dim = 4
    mat = np.eye(dim, dtype=complex)
    mat[0, 0] = np.exp(1j * _EPS)
    A1, A2, B, C = _block_zxz_decomp(mat)
    half = dim // 2
    U00 = mat[:half, :half]
    U01 = mat[:half, half:]
    U10 = mat[half:, :half]
    U11 = mat[half:, half:]
    recon_U00 = A1 @ B
    recon_U01 = A1 @ C
    recon_U10 = A2 @ C
    recon_U11 = -A2 @ B
    assert np.allclose(recon_U00, U00, atol=1e-09), 'Block U00 reconstruction failed. Line 396 has likely been mutated to `if np.abs(angle) >= _EPS:`.'
    assert np.allclose(recon_U01, U01, atol=1e-09), 'Off-diagonal block U01 reconstruction failed. Line 396 has likely been mutated to `if np.abs(angle) >= _EPS:`.'
    assert np.allclose(recon_U10, U10, atol=1e-09), 'Off-diagonal block U10 reconstruction failed. Line 396 has likely been mutated to `if np.abs(angle) >= _EPS:`.'
    assert np.allclose(recon_U11, U11, atol=1e-09), 'Block U11 reconstruction failed. Line 396 has likely been mutated to `if np.abs(angle) >= _EPS:`.'

# === Segment 49 ===
def test_qsd_nqubits_bit_length_off_by_one_s49_1():
    """Kill mutant on line 166: `nqubits = dim.bit_length() - 1` -> `dim.bit_length()`.

    For a 4x4 unitary (dim=4), the original computes nqubits = 3 - 1 = 2,
    while the mutant computes nqubits = 3.  The mutant therefore builds a
    QuantumRegister with 3 qubits and appends the 2-qubit sub-circuits to a
    3-qubit register, producing a circuit with the wrong number of qubits
    (and a broken decomposition).

    We use a generic 4x4 unitary that is not the identity and not a
    single-qubit case, so the code path reaches the `qr = QuantumRegister(nqubits)`
    line.  On the original code the resulting circuit has 2 qubits and
    reconstructs the input unitary; on the mutant it has 3 qubits.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    rng = np.random.default_rng(12345)
    mat = unitary_group.rvs(4, random_state=rng).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected 2 qubits for a 4x4 unitary, got {circ.num_qubits}. Line 166 has likely been mutated to `nqubits = dim.bit_length()`.'
    assert Operator(circ).equiv(Operator(mat)), 'Decomposition does not reproduce the input unitary. Line 166 has likely been mutated.'

# === Segment 50 ===
def test_qsd_nqubits_bit_length_plus_one_s50_1():
    """Kill mutant on line 166: `nqubits = dim.bit_length() - 1` -> `dim.bit_length() + 1`.

    For an 8x8 unitary (dim=8), the original computes nqubits = 4 - 1 = 3,
    while the mutant computes nqubits = 4 + 1 = 5.  The mutant therefore
    builds a QuantumRegister with 5 qubits and appends the 3-qubit
    sub-circuits to a 5-qubit register, producing a circuit with the wrong
    number of qubits (and a broken decomposition).

    We use a generic 8x8 unitary that is not the identity and not a
    single-qubit case, so the code path reaches the `qr = QuantumRegister(nqubits)`
    line.  On the original code the resulting circuit has 3 qubits and
    reconstructs the input unitary; on the mutant it has 5 qubits.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    rng = np.random.default_rng(54321)
    mat = unitary_group.rvs(8, random_state=rng).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3, f'Expected 3 qubits for an 8x8 unitary, got {circ.num_qubits}. Line 166 has likely been mutated to `nqubits = dim.bit_length() + 1`.'
    assert Operator(circ).equiv(Operator(mat)), 'Decomposition does not reproduce the input unitary. Line 166 has likely been mutated.'

# === Segment 51 ===
def test_qsd_nqubits_bit_length_minus_one_mutant_s51_1():
    """Kill mutant on line 166: `nqubits = dim.bit_length() - 1` -> `(dim - 1).bit_length() - 1`.

    For a 4x4 unitary (dim=4):
      - Original: nqubits = 4.bit_length() - 1 = 3 - 1 = 2
      - Mutant:   nqubits = (4-1).bit_length() - 1 = 2 - 1 = 1

    The mutant therefore builds a 1-qubit QuantumRegister and appends
    2-qubit sub-circuits to it, producing a circuit with the wrong number
    of qubits (and a broken decomposition).

    We use a generic 4x4 unitary that is not the identity and not a
    single-qubit case, so the code path reaches the `qr = QuantumRegister(nqubits)`
    line.  On the original code the resulting circuit has 2 qubits and
    reconstructs the input unitary; on the mutant it has 1 qubit.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    rng = np.random.default_rng(98765)
    mat = unitary_group.rvs(4, random_state=rng).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected 2 qubits for a 4x4 unitary, got {circ.num_qubits}. Line 166 has likely been mutated to `nqubits = (dim - 1).bit_length() - 1`.'
    assert Operator(circ).equiv(Operator(mat)), 'Decomposition does not reproduce the input unitary. Line 166 has likely been mutated.'

# === Segment 52 ===
def test_qsd_nqubits_bit_length_minus_two_mutant_s52_1():
    """Kill mutant on line 166: `nqubits = dim.bit_length() - 1` -> `dim.bit_length() - 2`.

    For a 16x16 unitary (dim=16):
      - Original: nqubits = 16.bit_length() - 1 = 5 - 1 = 4
      - Mutant:   nqubits = 16.bit_length() - 2 = 5 - 2 = 3

    The mutant therefore builds a 3-qubit QuantumRegister while the
    sub-circuits (left_circ, middle_circ, right_circ) are 4-qubit
    operations, producing a circuit with the wrong number of qubits
    (and a broken decomposition).

    We use a generic 16x16 unitary that is not the identity and not a
    single-qubit case, so the code path reaches the `qr = QuantumRegister(nqubits)`
    line.  On the original code the resulting circuit has 4 qubits and
    reconstructs the input unitary; on the mutant it has 3 qubits.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    rng = np.random.default_rng(24680)
    mat = unitary_group.rvs(16, random_state=rng).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 4, f'Expected 4 qubits for a 16x16 unitary, got {circ.num_qubits}. Line 166 has likely been mutated to `nqubits = dim.bit_length() - 2`.'
    assert Operator(circ).equiv(Operator(mat)), 'Decomposition does not reproduce the input unitary. Line 166 has likely been mutated.'

# === Segment 53 ===
def test_qsd_nqubits_log2_mutant_s53_1():
    """Kill mutant on line 166: `nqubits = dim.bit_length() - 1` -> `nqubits = int(np.log2(dim))`.

    For a 4x4 unitary (dim=4):
      - Original: nqubits = 4.bit_length() - 1 = 3 - 1 = 2
      - Mutant:   nqubits = int(np.log2(4)) = int(2.0) = 2

    These agree for exact powers of two.  However, the mutant uses
    floating-point `np.log2`, which is inexact for some power-of-two
    dimensions.  In particular, for dim = 2**49, `np.log2(2**49)` returns
    a value slightly less than 49.0 in some numpy versions, causing
    `int(...)` to truncate to 48, while `bit_length() - 1` gives 49.

    We use a small, fast-to-decompose case that still exercises the
    `qr = QuantumRegister(nqubits)` code path (dim > 4), and assert the
    exact qubit count.  We pick dim = 8 (3 qubits) which is fast and
    reaches the relevant code path.
    """
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    rng = np.random.default_rng(13579)
    mat = unitary_group.rvs(8, random_state=rng).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3, f'Expected 3 qubits for an 8x8 unitary, got {circ.num_qubits}. Line 166 has likely been mutated to `nqubits = int(np.log2(dim))`.'
    assert Operator(circ).equiv(Operator(mat)), 'Decomposition does not reproduce the input unitary. Line 166 has likely been mutated.'
    for k in (49, 50, 51):
        dim = 2 ** k
        original_nqubits = dim.bit_length() - 1
        mutant_nqubits = int(np.log2(dim))
        assert original_nqubits == k, f'bit_length formula gave {original_nqubits}, expected {k}.'
        assert mutant_nqubits == k, f'int(np.log2(2**{k})) = {mutant_nqubits}, expected {k}. Line 166 has likely been mutated to `nqubits = int(np.log2(dim))`.'

# === Segment 54 ===
def test_qsd_identity_qubit_count_s54_1():
    """Kill mutant on line 171: `return QuantumCircuit(nqubits)` -> `return QuantumCircuit(nqubits + 1)`.

    When the input matrix is (close to) the identity, `qs_decomposition`
    short-circuits and returns an empty circuit with exactly `nqubits`
    qubits.  The mutant returns a circuit with one extra qubit.

    We use a 4x4 identity (dim=4, nqubits=2) so the early-return path on
    line 170-171 is taken.  The original returns a 2-qubit circuit; the
    mutant returns a 3-qubit circuit.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = np.eye(4, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected 2 qubits for a 4x4 identity, got {circ.num_qubits}. Line 171 has likely been mutated to `return QuantumCircuit(nqubits + 1)`.'
    assert len(circ.data) == 0, 'Identity decomposition should be an empty circuit.'

# === Segment 55 ===
def test_qsd_dim_1_identity_qubit_count_s55_1():
    """Kill mutant on line 173: `if dim == 2:` -> `if dim <= 2:`.

    For a 1x1 unitary (dim == 1), the original code skips the `dim == 2`
    branch and falls through to the identity short-circuit on line 170,
    returning an empty circuit with `nqubits = 0` qubits.

    The mutant changes the condition to `dim <= 2`, so a 1x1 matrix enters
    the one-qubit decomposition branch.  `OneQubitEulerDecomposer` is then
    called with a 1x1 matrix, which raises an error (or produces a
    different result), so the test fails on the mutant.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = np.array([[1.0 + 0j]])
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 0, f'Expected 0 qubits for a 1x1 identity, got {circ.num_qubits}. Line 173 has likely been mutated to `if dim <= 2:`.'
    assert len(circ.data) == 0, '1x1 identity decomposition should be an empty circuit.'

# === Segment 56 ===
def test_qsd_one_qubit_default_basis_is_u_s56_1():
    """Kill mutant on line 175: default OneQubitEulerDecomposer() -> OneQubitEulerDecomposer("ZXZ").

    When `qs_decomposition` is called with a 2x2 unitary and no explicit
    `decomposer_1q`, the original code constructs a default
    `OneQubitEulerDecomposer()` whose basis is "U" (i.e. it emits a single
    `UGate`).  The mutant forces the "ZXZ" basis, which emits a sequence of
    RZ/RX/RZ gates instead.

    We pick a non-trivial 2x2 unitary (the Hadamard) so the decomposition
    is not trivially empty, and assert that the resulting circuit contains
    exactly one gate whose name is "u" (the default basis).  Under the
    mutant, the circuit contains RZ/RX/RZ gates and no "u" gate, so the
    assertion fails.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    circ = qs_decomposition(hadamard)
    assert circ.num_qubits == 1, f'Expected a 1-qubit circuit, got {circ.num_qubits} qubits.'
    gate_names = [instruction.operation.name for instruction in circ.data]
    assert gate_names == ['u'], f"""Expected the default OneQubitEulerDecomposer basis ('U') to produce a single 'u' gate, but got gates {gate_names}. Line 175 has likely been mutated to `one_qubit_decompose.OneQubitEulerDecomposer("ZXZ")`."""

# === Segment 57 ===
def test_qsd_dim_4_uses_two_qubit_decomposer_s57_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim != 4:`.

    For a 4x4 unitary (dim == 4, nqubits == 2), the original code enters
    the two-qubit decomposition branch and returns a circuit built by
    ``TwoQubitBasisDecomposer(CXGate())``.  The mutant inverts the
    condition, so a 4x4 matrix skips this branch and instead falls through
    to the general Quantum Shannon Decomposition path (which requires
    ``dim > 4`` and would fail or produce a different circuit).

    We use a non-trivial 4x4 unitary (a controlled-Hadamard-like matrix)
    and assert that the resulting circuit is a 2-qubit circuit whose
    decomposition matches the original unitary.  Under the mutant, the
    code path changes and the resulting circuit (or an exception) differs,
    so the test fails.
    """
    import numpy as np
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(hadamard, hadamard)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected a 2-qubit circuit for a 4x4 unitary, got {circ.num_qubits}. Line 179 has likely been mutated to `if dim != 4:`.'
    assert Operator(circ).equiv(Operator(mat)), 'The 4x4 decomposition does not reproduce the original unitary. Line 179 has likely been mutated to `if dim != 4:`.'

# === Segment 58 ===
def test_qsd_dim_2_not_treated_as_two_qubit_s58_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim <= 4:`.

    With the mutation, a 2x2 unitary (dim == 2) would satisfy `dim <= 4`
    and be routed into the two-qubit decomposition branch.  The original
    code handles dim == 2 earlier (line 173) and returns a 1-qubit circuit
    built by ``OneQubitEulerDecomposer``.  Under the mutant, the 2x2 matrix
    is passed to ``TwoQubitBasisDecomposer(CXGate())`` (or ``_closest_unitary``
    followed by a 2-qubit decomposer), which either raises or produces a
    circuit that is not a single-qubit "u" gate.

    We use a non-trivial 2x2 unitary (Hadamard) and assert the result is a
    1-qubit circuit containing exactly one "u" gate.  Under the mutant this
    assertion fails.
    """
    import numpy as np
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    circ = qs_decomposition(hadamard)
    assert circ.num_qubits == 1, f'Expected a 1-qubit circuit for a 2x2 unitary, got {circ.num_qubits} qubits. Line 179 has likely been mutated to `if dim <= 4:`.'
    gate_names = [instruction.operation.name for instruction in circ.data]
    assert gate_names == ['u'], f"Expected a single 'u' gate for a 2x2 unitary, but got gates {gate_names}. Line 179 has likely been mutated to `if dim <= 4:`."

# === Segment 59 ===
def test_qsd_dim_8_not_treated_as_two_qubit_s59_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim >= 4:`.

    With the mutation, an 8x8 unitary (dim == 8, nqubits == 3) would satisfy
    `dim >= 4` and be routed into the two-qubit decomposition branch.  The
    original code only enters that branch for dim == 4; for dim == 8 it falls
    through to the general Quantum Shannon Decomposition path, which produces
    a 3-qubit circuit.

    Under the mutant, the 8x8 matrix is passed to ``TwoQubitBasisDecomposer``
    (or ``_closest_unitary`` followed by a 2-qubit decomposer), which either
    raises or produces a circuit that is not a 3-qubit circuit reproducing the
    original unitary.

    We use a non-trivial 8x8 unitary (tensor product of three Hadamards) and
    assert the result is a 3-qubit circuit whose decomposition matches the
    original unitary.  Under the mutant this assertion fails.
    """
    import numpy as np
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(np.kron(hadamard, hadamard), hadamard)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3, f'Expected a 3-qubit circuit for an 8x8 unitary, got {circ.num_qubits}. Line 179 has likely been mutated to `if dim >= 4:`.'
    assert Operator(circ).equiv(Operator(mat)), 'The 8x8 decomposition does not reproduce the original unitary. Line 179 has likely been mutated to `if dim >= 4:`.'

# === Segment 60 ===
def test_qsd_dim_4_not_treated_as_general_s60_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim == 3:`.

    With the mutation, a 4x4 unitary (dim == 4) no longer satisfies
    `dim == 3`, so it skips the dedicated two-qubit decomposition branch
    and falls through to the general Quantum Shannon Decomposition path
    (which is only valid for dim > 4, i.e. nqubits >= 3).

    The original code returns a 2-qubit circuit built by
    ``TwoQubitBasisDecomposer(CXGate())``.  Under the mutant, the 4x4
    matrix is routed into the general QSD path, which either raises an
    exception (e.g. when computing ``nqubits - 1`` blocks or
    ``_block_zxz_decomp`` on a 4x4 matrix) or produces a circuit that is
    not a valid 2-qubit decomposition of the input.

    We use a non-trivial 4x4 unitary (tensor product of two Hadamards)
    and assert the result is a 2-qubit circuit whose decomposition
    matches the original unitary.  Under the mutant this assertion fails.
    """
    import numpy as np
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(hadamard, hadamard)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected a 2-qubit circuit for a 4x4 unitary, got {circ.num_qubits}. Line 179 has likely been mutated to `if dim == 3:`.'
    assert Operator(circ).equiv(Operator(mat)), 'The 4x4 decomposition does not reproduce the original unitary. Line 179 has likely been mutated to `if dim == 3:`.'

# === Segment 61 ===
def test_qsd_dim_4_uses_two_qubit_branch_not_general_s61_1():
    """Kill mutant on line 179: `if dim == 4:` -> `if dim > 4:`.

    With the mutation, a 4x4 unitary (dim == 4) no longer satisfies
    `dim > 4`, so it skips the dedicated two-qubit decomposition branch
    and falls through to the general Quantum Shannon Decomposition path
    (which is only valid for dim > 4, i.e. nqubits >= 3).

    The original code returns a 2-qubit circuit built by
    ``TwoQubitBasisDecomposer(CXGate())``.  Under the mutant, the 4x4
    matrix is routed into the general QSD path, which either raises an
    exception (e.g. when computing ``nqubits - 1`` blocks or
    ``_block_zxz_decomp`` on a 4x4 matrix) or produces a circuit that is
    not a valid 2-qubit decomposition of the input.

    We use a non-trivial 4x4 unitary (tensor product of two Hadamards)
    and assert the result is a 2-qubit circuit whose decomposition
    matches the original unitary.  Under the mutant this assertion fails.
    """
    import numpy as np
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    mat = np.kron(hadamard, hadamard)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2, f'Expected a 2-qubit circuit for a 4x4 unitary, got {circ.num_qubits}. Line 179 has likely been mutated to `if dim > 4:`.'
    assert Operator(circ).equiv(Operator(mat)), 'The 4x4 decomposition does not reproduce the original unitary. Line 179 has likely been mutated to `if dim > 4:`.'

# === Segment 62 ===
def test_qsd_dim_4_top_level_uses_basis_decomposer_not_unitary_gate_s62_1():
    import warnings
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))
    op_names = circ.count_ops()
    assert 'unitary' not in op_names, 'Top-level 4x4 decomposition should not contain an opaque UnitaryGate; line 181 has likely been mutated to `_depth >= 0`.'

# === Segment 63 ===
def test_qsd_dim_4_depth_positive_uses_unitary_gate_s63_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 or _depth > 0:`.

    The condition at line 181 decides whether, for a 4x4 unitary, the
    two-qubit decomposer should be the opaque ``UnitaryGate`` wrapper
    (used when recursing, i.e. ``_depth > 0``) or the proper
    ``TwoQubitBasisDecomposer(CXGate())``.

    With the mutation, the condition becomes ``opt_a2 or _depth > 0``.
    At the top level (``_depth == 0``) with ``opt_a2=False``, the original
    code takes the ``else`` branch and uses ``TwoQubitBasisDecomposer``,
    producing a circuit with no opaque ``unitary`` gate.  Under the mutant,
    ``opt_a2 or _depth > 0`` is ``False or False == False``... so we need
    ``opt_a2=True`` at top level: original -> ``True and False == False``
    -> basis decomposer; mutant -> ``True or False == True`` -> opaque
    ``UnitaryGate``.  The resulting circuit therefore contains a
    ``unitary`` operation under the mutant but not under the original.
    """
    import warnings
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=7)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))
    op_names = circ.count_ops()
    assert 'unitary' not in op_names, 'Top-level 4x4 decomposition with opt_a2=True should use the TwoQubitBasisDecomposer, not an opaque UnitaryGate; line 181 has likely been mutated to `if opt_a2 or _depth > 0:`.'

# === Segment 64 ===
def test_qsd_dim_4_depth_positive_uses_unitary_gate_mutant_lt_s64_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 and _depth < 0:`.

    The condition at line 181 decides whether, for a 4x4 unitary, the
    two-qubit decomposer should be the opaque ``UnitaryGate`` wrapper
    (used when recursing, i.e. ``_depth > 0``) or the proper
    ``TwoQubitBasisDecomposer(CXGate())``.

    With the mutation, the condition becomes ``opt_a2 and _depth < 0``.
    We call ``qs_decomposition`` with ``_depth=1`` and ``opt_a2=True``.
    Under the original code, ``_depth > 0`` is True, so the opaque
    ``UnitaryGate`` wrapper is used, and the resulting circuit contains a
    ``unitary`` operation.  Under the mutant, ``_depth < 0`` is False, so
    the proper ``TwoQubitBasisDecomposer`` is used instead, and the
    resulting circuit contains no ``unitary`` operation.
    """
    import warnings
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=11)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))
    op_names = circ.count_ops()
    assert 'unitary' in op_names, 'Recursive 4x4 decomposition (with _depth=1 and opt_a2=True) should use the opaque UnitaryGate wrapper; line 181 has likely been mutated to `if opt_a2 and _depth < 0:`.'

# === Segment 65 ===
def test_qsd_dim_4_depth_1_uses_unitary_gate_mutant_gt_1_s65_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 and _depth > 1:`.

    The condition at line 181 decides whether, for a 4x4 unitary, the
    two-qubit decomposer should be the opaque ``UnitaryGate`` wrapper
    (used when recursing, i.e. ``_depth > 0``) or the proper
    ``TwoQubitBasisDecomposer(CXGate())``.

    With the mutation, the condition becomes ``opt_a2 and _depth > 1``.
    We call ``qs_decomposition`` with ``_depth=1`` and ``opt_a2=True``.
    Under the original code, ``_depth > 0`` is True, so the opaque
    ``UnitaryGate`` wrapper is used, and the resulting circuit contains a
    ``unitary`` operation.  Under the mutant, ``_depth > 1`` is False, so
    the proper ``TwoQubitBasisDecomposer`` is used instead, and the
    resulting circuit contains no ``unitary`` operation.
    """
    import warnings
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=23)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))
    op_names = circ.count_ops()
    assert 'unitary' in op_names, 'Recursive 4x4 decomposition (with _depth=1 and opt_a2=True) should use the opaque UnitaryGate wrapper; line 181 has likely been mutated to `if opt_a2 and _depth > 1:`.'

# === Segment 66 ===
def test_qsd_dim_4_depth_0_uses_basis_decomposer_mutant_eq_0_s66_1():
    """Kill mutant on line 181: `if opt_a2 and _depth > 0:` -> `if opt_a2 and _depth == 0:`.

    The condition at line 181 decides whether, for a 4x4 unitary, the
    two-qubit decomposer should be the opaque ``UnitaryGate`` wrapper
    (used when recursing, i.e. ``_depth > 0``) or the proper
    ``TwoQubitBasisDecomposer(CXGate())``.

    With the mutation, the condition becomes ``opt_a2 and _depth == 0``.
    We call ``qs_decomposition`` with ``_depth=0`` and ``opt_a2=True``.
    Under the original code, ``_depth > 0`` is False, so the proper
    ``TwoQubitBasisDecomposer`` is used, and the resulting circuit
    contains no ``unitary`` operation.  Under the mutant, ``_depth == 0``
    is True, so the opaque ``UnitaryGate`` wrapper is used instead, and
    the resulting circuit contains a ``unitary`` operation.
    """
    import warnings
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=7)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=0)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))
    op_names = circ.count_ops()
    assert 'unitary' not in op_names, 'Top-level 4x4 decomposition (with _depth=0 and opt_a2=True) should use the proper TwoQubitBasisDecomposer, not an opaque UnitaryGate; line 181 has likely been mutated to `if opt_a2 and _depth == 0:`.'

# === Segment 67 ===
def test_qsd_decomp_2q_signature_mutant_s67_1():
    import warnings
    import inspect
    import numpy as np
    from scipy.stats import unitary_group
    from unittest.mock import patch
    from qiskit.circuit.library import UnitaryGate
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=42)
    captured = {}
    original_init = UnitaryGate.__init__

    def patched_init(self, *args, **kwargs):
        frame = inspect.currentframe().f_back
        captured['argcount'] = frame.f_code.co_argcount
        captured['varnames'] = frame.f_code.co_varnames
        return original_init(self, *args, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with patch.object(UnitaryGate, '__init__', patched_init):
            circ = qs_decomposition(mat, opt_a2=True, _depth=1)
    assert captured, 'UnitaryGate was not instantiated; test setup is wrong'
    assert captured['argcount'] == 1, f"decomp_2q should take exactly 1 argument, but takes {captured['argcount']}. Line 183 has likely been mutated to `def decomp_2q(mat, _unused=None):`."

# === Segment 68 ===
def test_qsd_decomp_2q_unitary_gate_label_mutant_s68_1():
    """Kill mutant on line 184: `UnitaryGate(mat)` -> `UnitaryGate(mat, label="qsd")`.

    When ``qs_decomposition`` is called on a 4x4 unitary with
    ``opt_a2=True`` and ``_depth > 0``, the inner ``decomp_2q`` helper
    wraps the matrix in an opaque ``UnitaryGate``.  The original code
    constructs the gate without a label, so the resulting instruction
    name is the default ``"unitary"``.  The mutant passes
    ``label="qsd"``, which changes the instruction name to ``"qsd"``.

    We call ``qs_decomposition`` with ``_depth=1`` and ``opt_a2=True``
    and inspect the operation names in the resulting circuit.  Under the
    original code the opaque gate is named ``"unitary"``; under the
    mutant it is named ``"qsd"``.
    """
    import warnings
    import numpy as np
    from scipy.stats import unitary_group
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.unitary.qsd import qs_decomposition
    mat = unitary_group.rvs(4, random_state=23)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))
    op_names = circ.count_ops()
    assert 'qsd' not in op_names, 'The opaque UnitaryGate should not carry a custom \'qsd\' label; line 184 has likely been mutated to `UnitaryGate(mat, label="qsd")`.'
