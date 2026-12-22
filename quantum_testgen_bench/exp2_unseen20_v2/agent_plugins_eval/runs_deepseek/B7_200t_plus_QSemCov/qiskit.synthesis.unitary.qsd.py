# === Segment 0 ===
"""Deterministic pytest suite for qiskit.synthesis.unitary.qsd."""
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CZGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def rand_unitary(dim, seed):
    return random_unitary(dim, seed=seed).data

def assert_equiv(circuit, matrix, atol=1e-08):
    assert circuit.num_qubits == int(np.log2(matrix.shape[0]))
    assert np.allclose(Operator(circuit).data, matrix, atol=atol)

def named_1q_decomposer(mat):
    """Custom callable 1Q decomposer (deprecated path, triggers Python fallback)."""
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(mat), [0])
    return qc

def named_2q_decomposer(mat):
    """Custom callable 2Q decomposer (deprecated path, triggers Python fallback)."""
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(mat), [0, 1])
    return qc

def make_qsd2q_instruction(mat):
    """Build a 3-qubit-instruction whose operation is a 2Q circuit named 'qsd2q'."""
    inner = QuantumCircuit(2, name='qsd2q')
    inner.append(UnitaryGate(mat), [0, 1])
    return inner.to_instruction()

def controlled_matrix(inner_seed, total_qubits=3, ctrl_qubit=0):
    """Unitary matrix of a single-controlled (total_qubits-1)-qubit random unitary."""
    inner_dim = 2 ** (total_qubits - 1)
    inner = random_unitary(inner_dim, seed=inner_seed)
    gate = UnitaryGate(inner).control(1)
    others = [q for q in range(total_qubits) if q != ctrl_qubit]
    qc = QuantumCircuit(total_qubits)
    qc.append(gate, [ctrl_qubit] + others)
    return Operator(qc).data

@pytest.mark.parametrize('nqubits', [1, 2, 3, 4])
def test_identity_returns_empty_circuit_s0_1(nqubits):
    dim = 2 ** nqubits
    circ = qs_decomposition(np.eye(dim, dtype=complex))
    assert circ.num_qubits == nqubits
    assert len(circ.data) == 0
    assert circ.count_ops() == {}

def test_exact_identity_short_circuits_on_rust_path_s0_2():
    mat = np.eye(2, dtype=complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_near_identity_within_allclose_returns_empty_on_python_path_s0_3():
    mat = np.eye(2, dtype=complex) + 1e-12 * (np.ones((2, 2)) - np.eye(2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_near_identity_two_qubit_python_path_returns_empty_s0_4():
    mat = np.eye(4, dtype=complex) + 1e-12 * (np.ones((4, 4)) - np.eye(4))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_list_input_is_accepted_s0_5():
    mat = rand_unitary(8, seed=101)
    circ = qs_decomposition(mat.tolist())
    assert_equiv(circ, mat)

def test_eps_constant_value_s0_6():
    assert qsd._EPS == pytest.approx(1e-10)

@pytest.mark.parametrize('seed,gate_name', [(1, None)])
def test_one_qubit_default_decomposition_s0_7(seed, gate_name):
    mat = rand_unitary(2, seed=seed)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert 'u' in circ.count_ops()
    assert_equiv(circ, mat)

@pytest.mark.parametrize('basis,expected_op', [('U3', 'u3'), ('ZYZ', 'rz'), ('XYX', 'rx'), ('ZXZ', 'rz')])
def test_one_qubit_euler_basis_decomposers_s0_8(basis, expected_op):
    mat = rand_unitary(2, seed=11)
    decomp = OneQubitEulerDecomposer(basis=basis)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_1q=decomp)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert expected_op in circ.count_ops()
    assert_equiv(circ, mat)

def test_one_qubit_custom_decomposer_deprecation_warning_s0_9():
    mat = rand_unitary(2, seed=12)
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 1
    assert_equiv(circ, mat)

def test_one_qubit_non_callable_decomposer_raises_s0_10():
    mat = rand_unitary(2, seed=13)
    with pytest.raises(TypeError, match='not callable'):
        qs_decomposition(mat, decomposer_1q=42)

def test_one_qubit_custom_decomposer_called_once_s0_11():
    mat = rand_unitary(2, seed=14)
    calls = []

    def spy(m):
        calls.append(np.array(m, copy=True))
        return named_1q_decomposer(m)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=spy)
    assert len(calls) == 1
    assert np.allclose(calls[0], mat)
    assert_equiv(circ, mat)

def test_two_qubit_default_decomposition_s0_12():
    mat = rand_unitary(4, seed=21)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert circ.count_ops().get('cx', 0) == 3
    assert_equiv(circ, mat)

@pytest.mark.parametrize('basis_gate,expected_name', [(CZGate(), 'cz'), (iSwapGate(), 'iswap')])
def test_two_qubit_basis_decomposer_instance_s0_13(basis_gate, expected_name):
    mat = rand_unitary(4, seed=22)
    decomp = TwoQubitBasisDecomposer(basis_gate)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_2q=decomp)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert circ.count_ops().get(expected_name, 0) == 3
    assert_equiv(circ, mat)

def test_two_qubit_custom_decomposer_deprecation_and_use_s0_14():
    mat = rand_unitary(4, seed=23)
    calls = []

    def spy(m):
        calls.append(np.array(m, copy=True))
        return named_2q_decomposer(m)
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        circ = qs_decomposition(mat, decomposer_2q=spy)
    assert len(calls) == 1
    assert np.allclose(calls[0], mat)
    assert_equiv(circ, mat)

def test_two_qubit_depth_positive_with_opt_a2_packs_unitary_s0_15():
    mat = rand_unitary(4, seed=24)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=1, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 2
    assert len(circ.data) == 1
    op = circ.data[0].operation
    assert isinstance(op, UnitaryGate)
    assert op.name == 'unitary'
    assert_equiv(circ, mat)

def test_two_qubit_default_path_ignores_depth_and_uses_three_cx_s0_16():
    mat = rand_unitary(4, seed=27)
    circ = qs_decomposition(mat, _depth=2)
    assert circ.num_qubits == 2
    assert circ.count_ops().get('cx', 0) == 3
    assert_equiv(circ, mat)

def test_two_qubit_depth_positive_default_uses_named_2q_decomposer_when_python_path_s0_17():
    mat = rand_unitary(4, seed=25)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True, _depth=1, decomposer_1q=named_1q_decomposer)
    assert circ.num_qubits == 2
    assert len(circ.data) == 1
    assert circ.data[0].operation.name == 'unitary'
    assert_equiv(circ, mat)

def test_two_qubit_non_unitary_snaps_to_closest_unitary_s0_18():
    mat = rand_unitary(4, seed=26) * 1.01
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_2q=named_2q_decomposer)
    expected = _closest_unitary(mat)
    assert np.allclose(Operator(circ).data, expected, atol=1e-08)
    assert np.allclose(expected @ expected.conj().T, np.eye(4), atol=1e-08)

def test_three_qubit_default_cx_count_and_equivalence_s0_19():
    mat = rand_unitary(8, seed=31)
    circ = qs_decomposition(mat)
    expected_cx = int(round(22 / 48 * 4 ** 3 - 3 / 2 * 2 ** 3 + 5 / 3))
    assert expected_cx == 19
    assert circ.count_ops().get('cx', 0) == expected_cx
    assert_equiv(circ, mat)

def test_four_qubit_default_cx_count_and_equivalence_s0_20():
    mat = rand_unitary(16, seed=32)
    circ = qs_decomposition(mat)
    expected_cx = int(round(22 / 48 * 4 ** 4 - 3 / 2 * 2 ** 4 + 5 / 3))
    assert expected_cx == 95
    assert circ.count_ops().get('cx', 0) == expected_cx
    assert_equiv(circ, mat, atol=1e-07)

def test_three_qubit_opt_flags_cx_counts_s0_21():
    mat = rand_unitary(8, seed=33)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        none_circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
        a1_circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
        a2_circ = qs_decomposition(mat, opt_a1=False, opt_a2=True)
        both_circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    n = 3
    base_cx = int(round(9 / 16 * 4 ** n - 3 / 2 * 2 ** n))
    assert none_circ.count_ops()['cx'] == base_cx == 24
    assert a1_circ.count_ops()['cx'] == base_cx - 2 / 3 * (4 ** (n - 2) - 1)
    assert a2_circ.count_ops()['cx'] == base_cx - (4 ** (n - 2) - 1)
    assert both_circ.count_ops()['cx'] == 19
    for circ in (none_circ, a1_circ, a2_circ, both_circ):
        assert_equiv(circ, mat)

@pytest.mark.parametrize('opt_a1', [True, False, None])
def test_deprecated_opt_a1_warns_s0_22(opt_a1):
    mat = rand_unitary(8, seed=34)
    with pytest.warns(DeprecationWarning, match='opt_a1'):
        qs_decomposition(mat, opt_a1=opt_a1)

@pytest.mark.parametrize('opt_a2', [True, False, None])
def test_deprecated_opt_a2_warns_s0_23(opt_a2):
    mat = rand_unitary(8, seed=35)
    with pytest.warns(DeprecationWarning, match='opt_a2'):
        qs_decomposition(mat, opt_a2=opt_a2)

def test_positional_opt_arguments_warn_s0_24():
    mat = rand_unitary(8, seed=36)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(mat, None, None)
    messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('opt_a1' in m for m in messages))
    assert any(('opt_a2' in m for m in messages))

def test_default_call_emits_no_deprecation_warning_s0_25():
    mat = rand_unitary(8, seed=37)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(mat)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

def test_mismatched_decomposer_type_warns_deprecation_s0_26():
    mat = rand_unitary(8, seed=38)
    decomp_1q = OneQubitEulerDecomposer()
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        qs_decomposition(mat, decomposer_2q=decomp_1q)

def test_two_qubit_decomposer_instance_used_for_three_qubit_s0_27():
    mat = rand_unitary(8, seed=39)
    decomp_2q = TwoQubitBasisDecomposer(CZGate())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_2q=decomp_2q)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert 'cz' in circ.count_ops()
    assert_equiv(circ, mat)

def test_python_fallback_path_four_qubit_s0_28():
    mat = rand_unitary(16, seed=40)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=named_1q_decomposer, decomposer_2q=named_2q_decomposer)
    assert circ.num_qubits == 4
    assert_equiv(circ, mat, atol=1e-07)

def test_python_fallback_path_identity_and_one_qubit_s0_29():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        ident = qs_decomposition(np.eye(4, dtype=complex), decomposer_1q=named_1q_decomposer)
        oneq_mat = rand_unitary(2, seed=41)
        oneq = qs_decomposition(oneq_mat, decomposer_1q=named_1q_decomposer)
    assert ident.num_qubits == 2
    assert len(ident.data) == 0
    assert oneq.num_qubits == 1
    assert_equiv(oneq, oneq_mat)

def test_controlled_unitary_automatic_opt_a2_disabled_s0_30():
    mat = controlled_matrix(inner_seed=51, total_qubits=3, ctrl_qubit=2)
    circ = qs_decomposition(mat)
    assert circ.count_ops().get('cx', 0) == 10
    assert_equiv(circ, mat)

@pytest.mark.parametrize('ctrl_qubit', [0, 1, 2])
def test_controlled_unitary_any_control_qubit_s0_31(ctrl_qubit):
    mat = controlled_matrix(inner_seed=60 + ctrl_qubit, total_qubits=3, ctrl_qubit=ctrl_qubit)
    circ = qs_decomposition(mat)
    assert_equiv(circ, mat)
    assert circ.count_ops().get('cx', 0) == 10

def test_controlled_four_qubit_unitary_s0_32():
    mat = controlled_matrix(inner_seed=71, total_qubits=4, ctrl_qubit=0)
    circ = qs_decomposition(mat)
    assert circ.count_ops().get('cx', 0) == 52
    assert_equiv(circ, mat)

def test_forced_opt_a2_on_controlled_still_equivalent_s0_33():
    mat = controlled_matrix(inner_seed=72, total_qubits=3, ctrl_qubit=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True)
    assert_equiv(circ, mat)

def test_block_diagonal_two_two_qubit_blocks_s0_34():
    block0 = rand_unitary(2, seed=81)
    block1 = rand_unitary(2, seed=82)
    mat = scipy.linalg.block_diag(block0, block1).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert_equiv(circ, mat)

def test_block_diagonal_two_three_qubit_blocks_s0_35():
    block0 = rand_unitary(4, seed=84)
    block1 = rand_unitary(4, seed=85)
    mat = scipy.linalg.block_diag(block0, block1).astype(complex)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    assert_equiv(circ, mat)

def test_default_decomposition_contains_no_qsd2q_leftover_s0_36():
    mat = rand_unitary(16, seed=83)
    circ = qs_decomposition(mat)
    ops = {instr.operation.name for instr in circ.data}
    assert 'qsd2q' not in ops

@pytest.mark.parametrize('dim', [4, 8])
def test_block_zxz_decomp_shapes_and_unitarity_s0_37(dim):
    n = dim // 2
    mat = rand_unitary(dim, seed=90 + dim)
    A1, A2, B, C = _block_zxz_decomp(mat)
    for m in (A1, A2, C):
        assert m.shape == (n, n)
        assert np.allclose(m @ m.conj().T, np.eye(n), atol=1e-10)
        assert np.allclose(m.conj().T @ m, np.eye(n), atol=1e-10)
    assert B.shape == (n, n)
    assert np.allclose(B @ B.conj().T, np.eye(n), atol=1e-10)
    assert np.allclose(B.conj().T @ B, np.eye(n), atol=1e-10)

def test_block_zxz_decomp_direct_formulas_s0_38():
    mat = rand_unitary(8, seed=95)
    A1, A2, B, C = _block_zxz_decomp(mat)
    X = mat[:4, :4]
    Y = mat[:4, 4:]
    U21 = mat[4:, :4]
    U22 = mat[4:, 4:]
    VX, SX, WXdg = scipy.linalg.svd(X)
    UX = VX @ WXdg
    VY, SY, WYdg = scipy.linalg.svd(Y)
    UY = VY @ WYdg
    UYdg = UY.conj().T
    SX_mat = VX @ np.diag(SX) @ VX.conj().T
    SY_mat = VY @ np.diag(SY) @ VY.conj().T
    assert np.allclose(A1, (SX_mat + 1j * SY_mat) @ UX, atol=1e-10)
    assert np.allclose(A2, U21 + U22 @ (1j * (UYdg @ UX)), atol=1e-10)
    assert np.allclose(C, -1j * UX.conj().T @ UY, atol=1e-10)
    assert np.allclose(B, 2 * (A1.conj().T @ X) - np.eye(4), atol=1e-10)
    assert np.allclose(X, 0.5 * A1 @ (B + np.eye(4)), atol=1e-10)

def test_closest_unitary_leaves_unitary_unchanged_s0_39():
    mat = rand_unitary(4, seed=100)
    out = _closest_unitary(mat)
    assert np.allclose(out, mat, atol=1e-10)

def test_closest_unitary_polar_projection_s0_40():
    mat = np.array([[1, 0], [0, 0]], dtype=complex)
    out = _closest_unitary(mat)
    assert np.allclose(out, np.eye(2), atol=1e-10)
    assert np.allclose(out @ out.conj().T, np.eye(2), atol=1e-10)

def test_closest_unitary_scaled_unitary_s0_41():
    base = rand_unitary(2, seed=101)
    out = _closest_unitary(5.0 * base)
    assert np.allclose(out, base, atol=1e-10)
    assert np.allclose(out @ out.conj().T, np.eye(2), atol=1e-10)

def block_diagonal(m0, m1):
    z = np.zeros_like(m0)
    return np.block([[m0, z], [z, m1]])

@pytest.mark.parametrize('seed0,seed1', [(1, 2), (3, 4), (5, 6)])
def test_demultiplex_all_equivalent_to_block_diagonal_s0_42(seed0, seed1):
    um0 = rand_unitary(4, seed=seed0)
    um1 = rand_unitary(4, seed=seed1)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-08)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(4), atol=1e-08)
    assert np.allclose(Operator(circ).data, block_diagonal(um0, um1), atol=1e-08)

def test_demultiplex_hermitian_branch_um0_equals_um1_s0_43():
    um = rand_unitary(4, seed=10)
    um0um1 = um @ um.conj().T
    assert qsd.is_hermitian_matrix(um0um1)
    circ, vmat, wmat = _demultiplex(um, um, _vw_type='all')
    assert np.allclose(Operator(circ).data, block_diagonal(um, um), atol=1e-08)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-08)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(4), atol=1e-08)

def test_demultiplex_only_v_and_only_w_instruction_layout_s0_44():
    um0 = rand_unitary(4, seed=11)
    um1 = rand_unitary(4, seed=12)
    circ_w, v_w, w_w = _demultiplex(um0, um1, _vw_type='only_w')
    circ_v, v_v, w_v = _demultiplex(um0, um1, _vw_type='only_v')
    assert len(circ_w.data) == 2
    assert circ_w.data[0].operation.name.startswith('circuit-')
    assert len(circ_v.data) == 2
    assert circ_v.data[1].operation.name.startswith('circuit-')
    assert np.allclose(v_w, v_v)
    assert np.allclose(w_w, w_v)

def test_demultiplex_only_v_reverses_ucrz_s0_45():
    um0 = rand_unitary(4, seed=13)
    um1 = rand_unitary(4, seed=14)
    circ_w, _, _ = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_w')
    circ_v, _, _ = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_v')
    assert 'reverse' in circ_v.data[0].operation.name
    assert 'reverse' not in circ_w.data[0].operation.name

def test_demultiplex_vw_type_all_has_three_instructions_s0_46():
    um0 = rand_unitary(4, seed=15)
    um1 = rand_unitary(4, seed=16)
    circ, _, _ = _demultiplex(um0, um1, _vw_type='all')
    assert len(circ.data) == 3

@pytest.mark.parametrize('ctrl_index', [0, 1, 2])
def test_demultiplex_ctrl_index_places_control_accordingly_s0_47(ctrl_index):
    um0 = rand_unitary(4, seed=17)
    um1 = rand_unitary(4, seed=18)
    circ, _, _ = _demultiplex(um0, um1, _ctrl_index=ctrl_index)
    unitary = Operator(circ).data
    expected_k = 2 - ctrl_index
    blocks = _extract_multiplex_blocks(unitary, expected_k)
    a, b, off1, off2 = blocks
    assert _off_diagonals_are_zero(off1, off2)
    assert np.allclose(a, um0, atol=1e-08)
    assert np.allclose(b, um1, atol=1e-08)

def test_demultiplex_identity_blocks_s0_48():
    iden = np.eye(4, dtype=complex)
    circ, vmat, wmat = _demultiplex(iden, iden, _vw_type='all')
    assert np.allclose(Operator(circ).data, np.eye(8), atol=1e-08)
    assert np.allclose(vmat @ vmat.conj().T, np.eye(4), atol=1e-08)

def test_get_ucrz_is_diagonal_with_expected_phases_s0_49():
    nqubits = 3
    angles = [0.5, 1.2, -0.7, 2.1]
    circ = _get_ucrz(nqubits, list(angles), _vw_type='all')
    unitary = Operator(circ).data
    assert unitary.shape == (8, 8)
    assert np.allclose(unitary, np.diag(np.diag(unitary)), atol=1e-12)
    for i, angle in enumerate(angles):
        exp0 = np.exp(-1j * angle / 2)
        exp1 = np.exp(1j * angle / 2)
        assert np.isclose(unitary[i << 1, i << 1], exp0, atol=1e-12)
        assert np.isclose(unitary[i << 1 | 1, i << 1 | 1], exp1, atol=1e-12)

@pytest.mark.parametrize('vw_type,expected_cx', [('all', 4), (None, 3), ('only_w', 3), ('only_v', 3)])
def test_get_ucrz_cx_counts_by_vw_type_s0_50(vw_type, expected_cx):
    angles = [0.5, 1.2, -0.7, 2.1]
    circ = _get_ucrz(3, list(angles), _vw_type=vw_type)
    assert circ.count_ops().get('cx', 0) == expected_cx
    assert circ.count_ops().get('rz', 0) == 4

def test_get_ucrz_skips_tiny_angles_s0_51():
    tiny = 1e-12
    angles = [tiny, tiny, tiny, tiny]
    circ = _get_ucrz(3, list(angles), _vw_type='all')
    assert 'rz' not in circ.count_ops()
    assert circ.count_ops().get('cx', 0) == 4
    angles = [0.5, 0.5, 0.5, 0.5]
    circ = _get_ucrz(3, list(angles), _vw_type='all')
    assert circ.count_ops().get('rz', 0) == 1
    assert circ.count_ops().get('cx', 0) == 4

def test_get_ucrz_skips_all_zero_angles_s0_52():
    for vw_type, expected_cx in [('all', 4), ('only_w', 3), ('only_v', 3)]:
        circ = _get_ucrz(3, [0.0, 0.0, 0.0, 0.0], _vw_type=vw_type)
        assert 'rz' not in circ.count_ops()
        assert circ.count_ops().get('cx', 0) == expected_cx

def test_get_ucrz_qubit_wiring_s0_53():
    circ = _get_ucrz(3, [0.1, 0.2, 0.3, 0.4], _vw_type='all')
    assert circ.num_qubits == 3
    for instr in circ.data:
        if instr.operation.name == 'cx':
            assert circ.find_bit(instr.qubits[1]).index == 0
            assert circ.find_bit(instr.qubits[0]).index in (1, 2)
        if instr.operation.name == 'rz':
            assert circ.find_bit(instr.qubits[0]).index == 0

def test_extract_multiplex_blocks_diagonal_matrix_s0_54():
    phases = np.exp(0.3j * np.arange(4))
    mat = np.diag(phases).astype(complex)
    for k in range(2):
        um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
        assert _off_diagonals_are_zero(um01, um10)
        for blk in (um00, um11, um01, um10):
            assert blk.shape == (2, 2)

def test_extract_multiplex_blocks_exact_layout_s0_55():
    for dim in (4, 8):
        nqubits = dim.bit_length() - 1
        halfdim = dim // 2
        mat = rand_unitary(dim, seed=200 + dim)
        for k in range(nqubits):
            um00, um11, um01, um10 = _extract_multiplex_blocks(mat, k)
            tensor = mat.reshape((2,) * (2 * nqubits))
            if k != 0:
                tensor = np.moveaxis(tensor, k, 0)
                tensor = np.moveaxis(tensor, k + nqubits, nqubits)
            ud4 = tensor.reshape(2, halfdim, 2, halfdim)
            assert np.allclose(um00, ud4[0, :, 0, :])
            assert np.allclose(um11, ud4[1, :, 1, :])
            assert np.allclose(um01, ud4[0, :, 1, :])
            assert np.allclose(um10, ud4[1, :, 0, :])
            reassembled = np.block([[um00, um01], [um10, um11]])
            assert np.allclose(reassembled, ud4.reshape(dim, dim))

def test_extract_multiplex_blocks_controlled_gate_with_nonlast_control_s0_56():
    inner = rand_unitary(4, seed=210)
    ctrl_gate = UnitaryGate(inner).control(1)
    qc = QuantumCircuit(3)
    qc.append(ctrl_gate, [0, 1, 2])
    mat = Operator(qc).data
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 2)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, np.eye(4), atol=1e-10)
    assert np.allclose(um11, inner, atol=1e-10)

def test_extract_multiplex_blocks_identity_s0_57():
    mat = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, np.eye(2))
    assert np.allclose(um01, 0)
    assert np.allclose(um10, 0)

def test_off_diagonals_are_zero_tolerance_s0_58():
    zeros = np.zeros((2, 2))
    tiny = np.ones((2, 2)) * 1e-13
    small = np.ones((2, 2)) * 1e-06
    assert _off_diagonals_are_zero(zeros, zeros)
    assert _off_diagonals_are_zero(zeros, tiny)
    assert not _off_diagonals_are_zero(zeros, small)
    assert not _off_diagonals_are_zero(small, zeros)
    assert not _off_diagonals_are_zero(zeros, np.ones((2, 2)))
    assert _off_diagonals_are_zero(zeros, small, atol=1e-05)

def test_off_diagonals_are_zero_random_unitary_is_false_s0_59():
    mat = rand_unitary(4, seed=220)
    _, _, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert not _off_diagonals_are_zero(um01, um10)

def test_apply_a2_without_qsd2q_returns_high_level_synthesis_result_s0_60():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    assert 'qsd2q' not in [d.operation.name for d in out.data]
    assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-10)

def test_apply_a2_single_qsd2q_is_renamed_to_unitary_s0_61():
    mat = rand_unitary(4, seed=230)
    qc = QuantumCircuit(3)
    qc.append(make_qsd2q_instruction(mat), [0, 1])
    out = _apply_a2(qc)
    assert len(out.data) == 1
    assert out.data[0].operation.name == 'Unitary'
    assert out.num_qubits == 3
    assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-08)

def test_apply_a2_two_qsd2q_preserves_unitary_s0_62():
    mat1 = rand_unitary(4, seed=231)
    mat2 = rand_unitary(4, seed=232)
    qc = QuantumCircuit(4)
    qc.append(make_qsd2q_instruction(mat1), [0, 1])
    qc.cx(2, 3)
    qc.append(make_qsd2q_instruction(mat2), [0, 1])
    expected = Operator(qc).data
    out = _apply_a2(qc)
    ops = [d.operation.name for d in out.data]
    assert 'qsd2q' not in ops
    assert len(out.data) > 2
    assert np.allclose(Operator(out).data, expected, atol=1e-08)

def test_apply_a2_three_qsd2q_preserves_unitary_s0_63():
    mats = [rand_unitary(4, seed=240 + i) for i in range(3)]
    qc = QuantumCircuit(4)
    for mat in mats:
        qc.append(make_qsd2q_instruction(mat), [0, 1])
    qc.cx(2, 3)
    expected = Operator(qc).data
    out = _apply_a2(qc)
    assert 'qsd2q' not in [d.operation.name for d in out.data]
    assert np.allclose(Operator(out).data, expected, atol=1e-08)

def test_apply_a2_adjacent_qsd2q_gates_s0_64():
    mat1 = rand_unitary(4, seed=250)
    mat2 = rand_unitary(4, seed=251)
    qc = QuantumCircuit(2)
    qc.append(make_qsd2q_instruction(mat1), [0, 1])
    qc.append(make_qsd2q_instruction(mat2), [0, 1])
    expected = Operator(qc).data
    out = _apply_a2(qc)
    assert np.allclose(Operator(out).data, expected, atol=1e-08)

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r1_closest_unitary_general_complex_s1_1():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-09, atol=1e-10)
    P = U.conj().T @ A
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-09, atol=1e-10)
    evals = np.linalg.eigvalsh(P)
    assert np.all(evals >= -1e-09)
    V, S, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-09, atol=1e-10)

def test_qsc_r1_closest_unitary_already_unitary_identity_s1_2():
    U0 = _rand_unitary(2, seed=11)
    U = _closest_unitary(U0)
    np.testing.assert_allclose(U, U0, rtol=1e-09, atol=1e-10)

def test_qsc_r1_block_zxz_decomp_reconstructs_general_unitary_s1_3():
    U = _rand_unitary(4, seed=3)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 2
    X = U[:n, :n]
    Y = U[:n, n:]
    U21 = U[n:, :n]
    U22 = U[n:, n:]
    np.testing.assert_allclose(B, 2 * (A1.conj().T @ X) - np.eye(n), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(A2, U21 + U22 @ C.conj().T, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(C.conj().T @ C, np.eye(n), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(A1.conj().T @ A1, np.eye(n), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(A2.conj().T @ A2, np.eye(n), rtol=1e-09, atol=1e-10)

def test_qsc_r1_block_zxz_decomp_8x8_s1_4():
    U = _rand_unitary(8, seed=5)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = 4
    np.testing.assert_allclose(A1.conj().T @ A1, np.eye(n), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(A2.conj().T @ A2, np.eye(n), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(C.conj().T @ C, np.eye(n), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(B, 2 * (A1.conj().T @ U[:n, :n]) - np.eye(n), rtol=1e-09, atol=1e-10)

def test_qsc_r1_extract_multiplex_blocks_diagonal_2q_s1_5():
    U0 = _rand_unitary(2, seed=21)
    U1 = _rand_unitary(2, seed=22)
    U = np.zeros((4, 4), dtype=complex)
    U[:2, :2] = U0
    U[2:, 2:] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U0, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(um11, U1, rtol=1e-09, atol=1e-10)
    assert _off_diagonals_are_zero(um01, um10)

def test_qsc_r1_extract_multiplex_blocks_general_2q_s1_6():
    U = _rand_unitary(4, seed=31)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    Urec = np.zeros((4, 4), dtype=complex)
    Urec[:2, :2] = um00
    Urec[:2, 2:] = um01
    Urec[2:, :2] = um10
    Urec[2:, 2:] = um11
    np.testing.assert_allclose(Urec, U, rtol=1e-09, atol=1e-10)
    assert not _off_diagonals_are_zero(um01, um10)

def test_qsc_r1_extract_multiplex_blocks_3q_ctrl_index_s1_7():
    U = _rand_unitary(8, seed=41)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)
        utensor = U.reshape((2,) * 6)
        if k != 0:
            utensor = np.moveaxis(utensor, k, 0)
            utensor = np.moveaxis(utensor, k + 3, 3)
        ud4 = utensor.reshape(2, 4, 2, 4)
        np.testing.assert_allclose(um00, ud4[0, :, 0, :], rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(um11, ud4[1, :, 1, :], rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(um01, ud4[0, :, 1, :], rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(um10, ud4[1, :, 0, :], rtol=1e-09, atol=1e-10)

def test_qsc_r1_off_diagonals_are_zero_threshold_s1_8():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[0, 1e-13], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(z, z)
    assert _off_diagonals_are_zero(nz, z)
    big = np.array([[0, 1e-06], [0, 0]], dtype=complex)
    assert not _off_diagonals_are_zero(big, z)
    assert not _off_diagonals_are_zero(z, big)

def test_qsc_r1_get_ucrz_3q_phase_sensitive_s1_9():
    angles = [0.11, 0.23, -0.47, 0.89]
    qc = _get_ucrz(3, angles, _vw_type='all')
    U = Operator(qc).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(8), rtol=1e-09, atol=1e-10)
    diag = np.diag(U)
    assert np.max(np.abs(diag.imag)) > 0.001

def test_qsc_r1_demultiplex_2q_all_reconstructs_s1_10():
    U0 = _rand_unitary(2, seed=51)
    U1 = _rand_unitary(2, seed=52)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    U = Operator(circ).data
    ref = np.zeros((4, 4), dtype=complex)
    ref[:2, :2] = U0
    ref[2:, 2:] = U1
    np.testing.assert_allclose(_hs_overlap(U, ref), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-09, atol=1e-10)

def test_qsc_r1_demultiplex_2q_only_w_and_only_v_s1_11():
    U0 = _rand_unitary(2, seed=61)
    U1 = _rand_unitary(2, seed=62)
    circ_w, vmat_w, wmat_w = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    np.testing.assert_allclose(Operator(circ_w).data.conj().T @ Operator(circ_w).data, np.eye(4), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(Operator(circ_v).data.conj().T @ Operator(circ_v).data, np.eye(4), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(vmat_w, vmat_v, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(wmat_w, wmat_v, rtol=1e-09, atol=1e-10)

def test_qsc_r1_demultiplex_3q_ctrl_index_s1_12():
    U0 = _rand_unitary(4, seed=71)
    U1 = _rand_unitary(4, seed=72)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=1)
    U = Operator(circ).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(8), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(4), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(4), rtol=1e-09, atol=1e-10)

def test_qsc_r1_qs_decomposition_1q_general_complex_s1_13():
    U = _rand_unitary(2, seed=81)
    circ = qs_decomposition(U)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(Uc, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_general_complex_s1_14():
    U = _rand_unitary(4, seed=82)
    circ = qs_decomposition(U)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(Uc, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_general_complex_s1_15():
    U = _rand_unitary(8, seed=83)
    circ = qs_decomposition(U)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(Uc, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a1_false_s1_16():
    U = _rand_unitary(8, seed=84)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(Uc, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_identity_shortcut_s1_17():
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomposition_block_diagonal_3q_s1_18():
    U0 = _rand_unitary(4, seed=91)
    U1 = _rand_unitary(4, seed=92)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    circ = qs_decomposition(U, opt_a2=False)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(Uc, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_custom_decomposers_deprecation_s1_19():
    U = _rand_unitary(4, seed=102)
    called = {'n': 0}

    def custom_2q(mat):
        called['n'] += 1
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=custom_2q)
    assert called['n'] == 1
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_opt_a1_deprecation_s1_20():
    U = _rand_unitary(4, seed=103)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a1=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_opt_a2_deprecation_s1_21():
    U = _rand_unitary(4, seed=104)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_opt_a2_true_s1_22():
    U = _rand_unitary(8, seed=105)
    circ = qs_decomposition(U, opt_a2=True)
    Uc = Operator(circ).data
    np.testing.assert_allclose(_hs_overlap(Uc, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_no_qsd2q_returns_same_s1_23():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = _apply_a2(qc)
    np.testing.assert_allclose(_hs_overlap(Operator(res).data, Operator(qc).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_single_qsd2q_renamed_s1_24():
    U = _rand_unitary(4, seed=111)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    names = [inst.operation.name for inst in res.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(_hs_overlap(Operator(res).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_two_qsd2q_merged_s1_25():
    U1 = _rand_unitary(4, seed=112)
    U2 = _rand_unitary(4, seed=113)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.append(UnitaryGate(U2), [0, 1])
    qc.data[1].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    names = [inst.operation.name for inst in res.data]
    assert 'qsd2q' not in names
    np.testing.assert_allclose(_hs_overlap(Operator(res).data, U2 @ U1), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_adjoint_roundtrip_s1_26():
    U = _rand_unitary(4, seed=121)
    c1 = qs_decomposition(U)
    c2 = qs_decomposition(U.conj().T)
    U1 = Operator(c1).data
    U2 = Operator(c2).data
    np.testing.assert_allclose(_hs_overlap(U1 @ U2, np.eye(4)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_basis_change_covariance_s1_27():
    U = _rand_unitary(4, seed=122)
    V = _rand_unitary(4, seed=123)
    Uc = V @ U @ V.conj().T
    c1 = qs_decomposition(U)
    c2 = qs_decomposition(Uc)
    np.testing.assert_allclose(_hs_overlap(Operator(c1).data, U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap(Operator(c2).data, Uc), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_3q_adjoint_roundtrip_s1_28():
    U = _rand_unitary(8, seed=124)
    c1 = qs_decomposition(U)
    c2 = qs_decomposition(U.conj().T)
    U1 = Operator(c1).data
    U2 = Operator(c2).data
    np.testing.assert_allclose(_hs_overlap(U1 @ U2, np.eye(8)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_phase_rich_2q_s1_29():
    qc = QuantumCircuit(2)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(0.19, 1)
    qc.cx(1, 0)
    qc.u(0.11, 0.23, 0.47, 0)
    U = Operator(qc).data
    circ = qs_decomposition(U)
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_iswap_2q_s1_30():
    U = Operator(iSwapGate()).data
    circ = qs_decomposition(U)
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_schur_branch_s1_31():
    U0 = _rand_unitary(2, seed=131)
    U1 = _rand_unitary(2, seed=132)
    prod = U0 @ U1.conj().T
    assert not np.allclose(prod, prod.conj().T, atol=1e-06)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    ref = np.zeros((4, 4), dtype=complex)
    ref[:2, :2] = U0
    ref[2:, 2:] = U1
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, ref), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_branch_s1_32():
    U1 = _rand_unitary(2, seed=141)
    H = np.array([[0, 1], [1, 0]], dtype=complex)
    U0 = H @ U1
    prod = U0 @ U1.conj().T
    assert np.allclose(prod, prod.conj().T, atol=1e-09)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=True, _vw_type='all')
    ref = np.zeros((4, 4), dtype=complex)
    ref[:2, :2] = U0
    ref[2:, 2:] = U1
    np.testing.assert_allclose(_hs_overlap(Operator(circ).data, ref), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, CZGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary_s2(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap_s2(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def test_qsc_r1_qs_decomposition_cz_2q_s2_1():
    U = Operator(CZGate()).data
    circ = qs_decomposition(U)
    np.testing.assert_allclose(_hs_overlap_s2(Operator(circ).data, U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_2q_exact_matrix_s2_2():
    angles = [0.37, -0.73]
    qc = _get_ucrz(2, angles, _vw_type='all')
    U = Operator(qc).data
    ref = QuantumCircuit(2)
    ref.rz(angles[0], 0)
    ref.cx(1, 0)
    ref.rz(angles[1], 0)
    ref.cx(1, 0)
    np.testing.assert_allclose(_hs_overlap_s2(U, Operator(ref).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_2q_only_w_no_final_cx_s2_3():
    angles = [0.37, -0.73]
    qc = _get_ucrz(2, angles, _vw_type='only_w')
    U = Operator(qc).data
    ref = QuantumCircuit(2)
    ref.rz(angles[0], 0)
    ref.cx(1, 0)
    ref.rz(angles[1], 0)
    np.testing.assert_allclose(_hs_overlap_s2(U, Operator(ref).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_zero_angles_skips_rz_s2_4():
    angles = [0.0, 0.0]
    qc = _get_ucrz(2, angles, _vw_type='all')
    U = Operator(qc).data
    np.testing.assert_allclose(_hs_overlap_s2(U, np.eye(4)), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap_s3(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def _block_diag_unitary(dim, seed=7):
    """Build a unitary that is block-diagonal w.r.t. the top qubit (ctrl index 0)."""
    half = dim // 2
    U0 = _rand_unitary_s3(half, seed=seed)
    U1 = _rand_unitary_s3(half, seed=seed + 1)
    U = np.zeros((dim, dim), dtype=complex)
    U[:half, :half] = U0
    U[half:, half:] = U1
    return U

def test_qsc_r2_dim2_custom_callable_decomposer_1q_s3_1():
    U = _rand_unitary_s3(2, seed=11)
    calls = []

    def my_decomp(mat):
        calls.append(np.asarray(mat, dtype=complex).copy())
        qc = QuantumCircuit(1)
        qc.unitary(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=my_decomp)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], U, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim4_opt_a2_false_uses_cx_basis_s3_2():
    U = _rand_unitary_s3(4, seed=13)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)
    names = {inst.operation.name for inst in circ.data}
    assert 'qsd2q' not in names

def test_qsc_r2_dim4_depth_gt0_uses_cx_basis_s3_3():
    U = _rand_unitary_s3(4, seed=17)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_block_diagonal_opt_a2_false_s3_4():
    U = _block_diag_unitary(8, seed=21)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert _off_diagonals_are_zero(um01, um10)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_block_diagonal_opt_a2_none_autodetect_s3_5():
    U = _block_diag_unitary(8, seed=23)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_block_diagonal_opt_a1_false_s3_6():
    U = _block_diag_unitary(8, seed=27)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_general_opt_a1_false_s3_7():
    U = _rand_unitary_s3(8, seed=31)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert not _off_diagonals_are_zero(um01, um10)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_general_opt_a2_false_returns_circ_s3_8():
    U = _rand_unitary_s3(8, seed=37)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)
    names = {inst.operation.name for inst in circ.data}
    assert 'qsd2q' not in names

def test_qsc_r2_dim8_opt_a1_equivalence_s3_9():
    U = _rand_unitary_s3(8, seed=41)
    c_true = qs_decomposition(U, opt_a1=True, opt_a2=False)
    c_false = qs_decomposition(U, opt_a1=False, opt_a2=False)
    U_true = Operator(c_true).data
    U_false = Operator(c_false).data
    np.testing.assert_allclose(_hs_overlap_s3(U, U_true), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap_s3(U, U_false), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_hs_overlap_s3(U_true, U_false), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_closest_unitary_polar_oracle_s3_10():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-09, atol=1e-10)
    P = A @ U.conj().T
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-09, atol=1e-10)
    eigvals = np.linalg.eigvalsh(P)
    assert np.all(eigvals >= -1e-09)
    np.testing.assert_allclose(P @ U, A, rtol=1e-09, atol=1e-10)

def test_qsc_r2_extract_multiplex_blocks_matches_slicing_s3_11():
    U = _rand_unitary_s3(8, seed=47)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U[:4, :4], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(um11, U[4:, 4:], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(um01, U[:4, 4:], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(um10, U[4:, :4], rtol=1e-09, atol=1e-10)

def test_qsc_r2_off_diagonals_are_zero_boundary_s3_12():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    tiny = np.full((2, 2), 1e-13, dtype=complex)
    assert _off_diagonals_are_zero(tiny, z) is True
    big = np.full((2, 2), 1e-06, dtype=complex)
    assert _off_diagonals_are_zero(big, z) is False
    assert _off_diagonals_are_zero(z, big) is False

def test_qsc_r2_get_ucrz_diagonal_phases_s3_13():
    angles = [0.37, -0.73, 1.1, 0.2]
    circ = _get_ucrz(3, angles, _vw_type='all')
    assert circ.num_qubits == 3
    U = Operator(circ).data
    np.testing.assert_allclose(U.conj().T @ U, np.eye(8), rtol=1e-09, atol=1e-10)

def test_qsc_r2_demultiplex_implements_block_diagonal_s3_14():
    U0 = _rand_unitary_s3(2, seed=51)
    U1 = _rand_unitary_s3(2, seed=52)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all')
    assert circ.num_qubits == 2
    target = np.zeros((4, 4), dtype=complex)
    target[:2, :2] = U0
    target[2:, 2:] = U1
    np.testing.assert_allclose(_hs_overlap_s3(target, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_preserves_unitary_s3_15():
    U = _rand_unitary_s3(4, seed=53)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(out).data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dim8_opt_a2_true_roundtrip_s3_16():
    U = _rand_unitary_s3(8, seed=59)
    circ = qs_decomposition(U, opt_a2=True)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(U, Operator(circ).data), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary_s4(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap_s4(U, V):
    return abs(np.trace(U.conj().T @ V)) / U.shape[0]

def _block_diag_unitary_s4(dim, seed=7):
    """Build a unitary that is block-diagonal w.r.t. the top qubit (ctrl index 0)."""
    half = dim // 2
    U0 = _rand_unitary_s4(half, seed=seed)
    U1 = _rand_unitary_s4(half, seed=seed + 1)
    U = np.zeros((dim, dim), dtype=complex)
    U[:half, :half] = U0
    U[half:, half:] = U1
    return U

def test_qsc_r2_identity_returns_empty_circuit_s4_1():
    for dim in (2, 4, 8):
        circ = qs_decomposition(np.eye(dim, dtype=complex))
        assert circ.num_qubits == dim.bit_length() - 1
        assert len(circ.data) == 0
        U = Operator(circ).data
        np.testing.assert_allclose(_hs_overlap_s4(np.eye(dim), U), 1.0, rtol=1e-06, atol=1e-07)
