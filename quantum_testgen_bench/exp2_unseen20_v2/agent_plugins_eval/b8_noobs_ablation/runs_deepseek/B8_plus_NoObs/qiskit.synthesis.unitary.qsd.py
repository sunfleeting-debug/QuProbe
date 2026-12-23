from __future__ import annotations

# === Segment 0 ===
"""Deterministic unit tests for ``qiskit.synthesis.unitary.qsd``.

The Quantum Shannon Decomposition (QSD) module is exercised through its public
entry point :func:`qs_decomposition` as well as the private helpers that are
part of the module's implementation contract (block ZXZ decomposition, closest
unitary, multiplexer demultiplexing, multiplexed-Rz synthesis and block
extraction).

All randomness is seeded so the suite is fully deterministic.
"""
import warnings
import numpy as np
import pytest
import scipy.linalg
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _EPS, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def rand_unitary(dim, seed):
    """Deterministic Haar-random unitary matrix of size ``dim``."""
    return unitary_group.rvs(dim, random_state=seed)

def cx_count(circuit):
    """Return the number of ``CXGate`` instances in ``circuit``."""
    return circuit.count_ops().get('cx', 0)

def controlled_matrix(target, num_qubits, control_index):
    """Unitary matrix of a single-controlled ``target`` on ``num_qubits``.

    ``control_index`` uses Qiskit little-endian qubit indexing.
    """
    num_targets = num_qubits - 1
    targets = [i for i in range(num_qubits) if i != control_index]
    qc = QuantumCircuit(num_qubits)
    qc.append(UnitaryGate(target).control(1), [control_index, *targets])
    assert num_targets == target.shape[0].bit_length() - 1
    return Operator(qc).data

def all_covered(qc_true, mat):
    """Assert a circuit implements ``mat`` up to global phase."""
    return Operator(qc_true).equiv(Operator(mat))

def block_diag(a, b):
    """Build the block diagonal matrix ``diag(a, b)``."""
    d = a.shape[0]
    out = np.zeros((2 * d, 2 * d), dtype=complex)
    out[:d, :d] = a
    out[d:, d:] = b
    return out

def call_demultiplex(*args, **kwargs):
    """Call ``_demultiplex`` while silencing its internal deprecation warnings.

    ``_demultiplex`` forwards the deprecated ``opt_a1``/``opt_a2`` arguments to
    the recursive ``qs_decomposition`` calls it performs, so calling it directly
    always emits ``DeprecationWarning``s that are unrelated to the invariants
    these unit tests check.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return _demultiplex(*args, **kwargs)

def expected_multiplexed_rz(n, angles):
    """Dense matrix of the multiplexed ``Rz`` gate built by ``_get_ucrz``.

    Qubit 0 (little endian) is the target and the remaining ``n - 1`` qubits are
    the controls; control value ``i`` applies ``Rz(angles[i])`` to the target.
    """
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for control in range(2 ** (n - 1)):
        theta = angles[control]
        rz = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        for bra in (0, 1):
            for ket in (0, 1):
                mat[control << 1 | bra, control << 1 | ket] = rz[bra, ket]
    return mat

def test_epsilon_value_s0_1():
    assert _EPS == 1e-10
    assert isinstance(_EPS, float)

@pytest.mark.parametrize('n', [1, 2, 3, 4, 5])
def test_returns_quantum_circuit_with_correct_size_s0_2(n):
    mat = rand_unitary(2 ** n, seed=100 + n)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == n
    assert circ.num_clbits == 0

@pytest.mark.parametrize('n', [1, 2, 3, 4])
def test_identity_gives_empty_circuit_s0_3(n):
    circ = qs_decomposition(np.eye(2 ** n, dtype=complex))
    assert circ.num_qubits == n
    assert len(circ.data) == 0
    assert circ.count_ops() == {}

def test_identity_close_but_not_exact_s0_4():
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert all_covered(circ, np.eye(4, dtype=complex))

@pytest.mark.parametrize('seed', [0, 1, 2, 3, 7])
def test_single_qubit_unitary_s0_5(seed):
    mat = rand_unitary(2, seed=seed)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert all_covered(circ, mat)
    assert cx_count(circ) == 0

@pytest.mark.parametrize('seed', [0, 1, 2, 5])
def test_two_qubit_unitary_s0_6(seed):
    mat = rand_unitary(4, seed=seed)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert all_covered(circ, mat)
    assert cx_count(circ) == 3

@pytest.mark.parametrize('n', [3, 4, 5])
def test_n_qubit_unitary_equivalence_s0_7(n):
    mat = rand_unitary(2 ** n, seed=200 + n)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == n
    assert all_covered(circ, mat)

@pytest.mark.parametrize('n', [2, 3, 4, 5])
def test_gate_set_is_limited_s0_8(n):
    mat = rand_unitary(2 ** n, seed=300 + n)
    circ = qs_decomposition(mat)
    assert set(circ.count_ops()).issubset({'u', 'cx', 'rz', 'h', 'unitary'})

@pytest.mark.parametrize('n,expected', [(2, 3), (3, 19), (4, 95), (5, 423)])
def test_cx_count_with_both_optimizations_s0_9(n, expected):
    mat = rand_unitary(2 ** n, seed=400 + n)
    circ = qs_decomposition(mat)
    assert cx_count(circ) == expected
    assert expected == pytest.approx(22 / 48 * 4 ** n - 3 / 2 * 2 ** n + 5 / 3)

def test_accepts_list_and_integer_matrices_s0_10():
    mat = rand_unitary(4, seed=11)
    circ_list = qs_decomposition(mat.tolist())
    assert all_covered(circ_list, mat)
    circ_int = qs_decomposition(np.array([[0, 1], [1, 0]]))
    assert all_covered(circ_int, np.array([[0, 1], [1, 0]], dtype=complex))

def test_no_warning_when_opt_args_omitted_s0_11():
    mat = rand_unitary(4, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        qs_decomposition(mat)

@pytest.mark.parametrize('value', [True, False, None])
def test_opt_a1_passed_positionally_or_explicitly_warns_s0_12(value):
    mat = rand_unitary(4, seed=1)
    with pytest.warns(DeprecationWarning, match='opt_a1'):
        qs_decomposition(mat, value)

def test_opt_a2_warns_when_passed_s0_13():
    mat = rand_unitary(4, seed=1)
    with pytest.warns(DeprecationWarning, match='opt_a2'):
        qs_decomposition(mat, opt_a2=False)

def test_opt_a1_keyword_omitted_no_warning_keyword_present_warns_s0_14():
    mat = rand_unitary(4, seed=1)
    with pytest.warns(DeprecationWarning, match='opt_a1'):
        qs_decomposition(mat, opt_a1=None)

@pytest.mark.parametrize('opt_a1,opt_a2,expected', [(False, False, 24), (True, False, 22), (False, True, 21), (True, True, 19)])
def test_cx_counts_for_three_qubit_flag_combinations_s0_15(opt_a1, opt_a2, expected):
    mat = rand_unitary(8, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a1=opt_a1, opt_a2=opt_a2)
    assert all_covered(circ, mat)
    assert cx_count(circ) == expected

@pytest.mark.parametrize('opt_a1,opt_a2,expected', [(False, False, 120), (True, False, 110), (False, True, 105), (True, True, 95)])
def test_cx_counts_for_four_qubit_flag_combinations_s0_16(opt_a1, opt_a2, expected):
    mat = rand_unitary(16, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a1=opt_a1, opt_a2=opt_a2)
    assert all_covered(circ, mat)
    assert cx_count(circ) == expected

def test_unoptimized_closed_form_matches_s0_17():
    for n, expected in [(2, 3), (3, 24), (4, 120)]:
        assert 9 / 16 * 4 ** n - 1.5 * 2 ** n == pytest.approx(expected)

def test_custom_callable_2q_decomposer_warns_and_is_correct_s0_18():
    mat = rand_unitary(4, seed=13)

    def my_2q(unitary):
        qc = QuantumCircuit(2, name='my2q')
        qc.append(UnitaryGate(unitary), [0, 1])
        return qc
    with pytest.warns(DeprecationWarning, match='TwoQubitBasisDecomposer'):
        circ = qs_decomposition(mat, decomposer_2q=my_2q)
    assert all_covered(circ, mat)

def test_custom_callable_1q_decomposer_warns_and_is_correct_s0_19():
    mat = rand_unitary(2, seed=1)

    def my_1q(unitary):
        qc = QuantumCircuit(1, name='my1q')
        qc.append(UnitaryGate(unitary), [0])
        return qc
    with pytest.warns(DeprecationWarning, match='OneQubitEulerDecomposer'):
        circ = qs_decomposition(mat, decomposer_1q=my_1q)
    assert all_covered(circ, mat)

def test_custom_2q_decomposer_recursion_three_qubits_s0_20():
    mat = rand_unitary(8, seed=14)

    def my_2q(unitary):
        qc = QuantumCircuit(2, name='my2q')
        qc.append(UnitaryGate(unitary), [0, 1])
        return qc
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_2q=my_2q)
    assert circ.num_qubits == 3
    assert all_covered(circ, mat)

def test_one_qubit_euler_decomposer_instance_no_warning_s0_21():
    mat = rand_unitary(4, seed=5)
    decomp_1q = OneQubitEulerDecomposer()
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=decomp_1q)
    assert all_covered(circ, mat)

@pytest.mark.parametrize('basis', ['U', 'ZXZ', 'ZYZ', 'XYX', 'U3', 'U1X', 'PSX', 'ZSX'])
def test_one_qubit_euler_decomposer_bases_s0_22(basis):
    mat = rand_unitary(4, seed=9)
    decomp_1q = OneQubitEulerDecomposer(basis)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_1q=decomp_1q)
    assert all_covered(circ, mat)

def test_two_qubit_basis_decomposer_instance_no_warning_s0_23():
    mat = rand_unitary(8, seed=2)
    decomp_2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        circ = qs_decomposition(mat, decomposer_2q=decomp_2q)
    assert all_covered(circ, mat)

def test_non_callable_two_qubit_decomposer_raises_type_error_s0_24():
    mat = rand_unitary(4, seed=3)
    with pytest.raises(TypeError):
        qs_decomposition(mat, decomposer_2q='not-callable')

@pytest.mark.parametrize('n', [2, 3, 4])
@pytest.mark.parametrize('control_index', [0, -1])
def test_controlled_unitary_equivalence_s0_25(n, control_index):
    ci = control_index % n
    target = rand_unitary(2 ** (n - 1), seed=50 + n + ci)
    mat = controlled_matrix(target, n, ci)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == n
    assert all_covered(circ, mat)

def test_controlled_unitary_with_forced_a2_s0_26():
    n = 3
    target = rand_unitary(4, seed=61)
    mat = controlled_matrix(target, n, 0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(mat, opt_a2=True)
    assert all_covered(circ, mat)

def test_identity_controlled_unitary_is_identity_circuit_s0_27():
    mat = controlled_matrix(np.eye(4, dtype=complex), 3, 2)
    circ = qs_decomposition(mat)
    assert len(circ.data) == 0

def test_closest_unitary_of_unitary_is_unchanged_s0_28():
    mat = rand_unitary(4, seed=1)
    out = _closest_unitary(mat)
    assert np.allclose(out, mat)

@pytest.mark.parametrize('seed', [0, 1, 2])
def test_closest_unitary_returns_unitary_s0_29(seed):
    mat = np.arange(4).reshape(2, 2).astype(complex) + (seed + 1) * np.eye(2)
    out = _closest_unitary(mat)
    assert np.allclose(out.conj().T @ out, np.eye(2))
    u, _, vh = np.linalg.svd(mat)
    assert np.allclose(out, u @ vh)

def test_closest_unitary_preserves_shape_s0_30():
    mat = rand_unitary(8, seed=6) * (1.0 + 2j)
    out = _closest_unitary(mat)
    assert out.shape == (8, 8)

@pytest.mark.parametrize('dim', [4, 8, 16])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_block_zxz_returns_unitaries_with_correct_shape_s0_31(dim, seed):
    mat = rand_unitary(dim, seed=seed)
    a1, a2, b, c = _block_zxz_decomp(mat)
    half = dim // 2
    for m in (a1, a2, b, c):
        assert m.shape == (half, half)
        assert np.allclose(m.conj().T @ m, np.eye(half), atol=1e-09)

def test_block_zxz_does_not_mutate_input_s0_32():
    mat = rand_unitary(4, seed=2)
    original = mat.copy()
    _block_zxz_decomp(mat)
    assert np.array_equal(mat, original)

def test_block_zxz_accepts_non_unitary_square_matrix_s0_33():
    mat = np.arange(4, dtype=complex).reshape(2, 2)
    a1, a2, b, c = _block_zxz_decomp(mat)
    assert a1.shape == (1, 1)
    assert c.shape == (1, 1)

@pytest.mark.parametrize('n', [2, 3])
def test_extract_multiplex_blocks_shapes_s0_34(n):
    mat = rand_unitary(2 ** n, seed=n)
    half = 2 ** (n - 1)
    for k in range(n):
        blocks = _extract_multiplex_blocks(mat, k)
        assert len(blocks) == 4
        for blk in blocks:
            assert blk.shape == (half, half)

def test_extract_multiplex_blocks_on_controlled_last_qubit_s0_35():
    n = 3
    target = rand_unitary(4, seed=71)
    mat = block_diag(np.eye(4, dtype=complex), target)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert np.allclose(um00, np.eye(4))
    assert np.allclose(um11, target)
    assert _off_diagonals_are_zero(um01, um10)

def test_extract_multiplex_blocks_on_controlled_first_qubit_s0_36():
    n = 2
    target = rand_unitary(2, seed=72)
    mat = controlled_matrix(target, n, control_index=0)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, n - 1)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, np.eye(2))
    assert np.allclose(um11, target)

def test_extract_multiplex_blocks_random_unitary_has_nonzero_offdiag_s0_37():
    mat = rand_unitary(4, seed=8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(mat, 0)
    assert not _off_diagonals_are_zero(um01, um10)
    assert not np.allclose(um00, np.eye(2))

def test_off_diagonals_are_zero_true_for_zeros_s0_38():
    zeros = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(zeros, zeros)

def test_off_diagonals_are_zero_tolerance_argument_s0_39():
    tiny = np.full((2, 2), 1e-09, dtype=complex)
    zeros = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(tiny, zeros, atol=1e-06)
    assert not _off_diagonals_are_zero(tiny, zeros, atol=1e-12)

def test_off_diagonals_are_zero_false_when_only_one_is_nonzero_s0_40():
    zeros = np.zeros((2, 2), dtype=complex)
    nonzeros = np.ones((2, 2), dtype=complex)
    assert not _off_diagonals_are_zero(nonzeros, zeros)
    assert not _off_diagonals_are_zero(zeros, nonzeros)

@pytest.mark.parametrize('n', [1, 2, 3, 4])
def test_get_ucrz_shapes_and_cx_counts_s0_41(n):
    num_angles = 2 ** (n - 1)
    angles = np.linspace(0.1, 0.5, num_angles)
    circ = _get_ucrz(n, angles.copy())
    assert circ.num_qubits == n
    assert cx_count(circ) == num_angles - 1

@pytest.mark.parametrize('n', [2, 3, 4])
def test_get_ucrz_with_all_adds_final_cx_s0_42(n):
    num_angles = 2 ** (n - 1)
    angles = np.linspace(0.1, 0.5, num_angles)
    circ = _get_ucrz(n, angles.copy(), _vw_type='all')
    assert circ.num_qubits == n
    assert cx_count(circ) == num_angles

def test_get_ucrz_zero_angles_produce_no_rz_s0_43():
    circ = _get_ucrz(3, np.zeros(4))
    assert circ.count_ops().get('rz', 0) == 0
    assert cx_count(circ) == 3

def test_get_ucrz_is_deterministic_s0_44():
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    c1 = _get_ucrz(3, angles.copy())
    c2 = _get_ucrz(3, angles.copy())
    assert c1.count_ops() == c2.count_ops()
    assert all_covered(c1, Operator(c2).data)

@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('opt_a1', [True, False])
def test_demultiplex_all_reconstructs_multiplexer_s0_45(n, opt_a1):
    half = 2 ** (n - 1)
    um0 = rand_unitary(half, seed=n)
    um1 = rand_unitary(half, seed=n + 100)
    circ, vmat, wmat = call_demultiplex(um0, um1, opt_a1=opt_a1, opt_a2=True, _vw_type='all', _depth=0)
    expected = block_diag(um0, um1)
    assert all_covered(circ, expected)
    assert circ.num_qubits == n
    assert np.allclose(vmat.conj().T @ vmat, np.eye(half), atol=1e-09)
    assert np.allclose(wmat.conj().T @ wmat, np.eye(half), atol=1e-09)

def test_demultiplex_returned_matrices_satisfy_relations_s0_46():
    half = 2
    um0 = rand_unitary(half, seed=1)
    um1 = rand_unitary(half, seed=2)
    _, vmat, wmat = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    um0um1 = um0 @ um1.T.conjugate()
    evals, _ = scipy.linalg.schur(um0um1, output='complex')
    eigvals = evals.diagonal()
    assert np.allclose(um0um1, vmat @ np.diag(eigvals) @ vmat.T.conjugate(), atol=1e-09)
    dvals = np.emath.sqrt(eigvals)
    assert np.allclose(um1, vmat @ np.diag(1 / dvals) @ wmat, atol=1e-09)

def test_demultiplex_only_w_returns_wmat_unitary_s0_47():
    half = 2
    um0 = rand_unitary(half, seed=5)
    um1 = rand_unitary(half, seed=6)
    circ, vmat, wmat = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert circ.num_qubits == 2
    assert np.allclose(wmat.conj().T @ wmat, np.eye(half), atol=1e-09)

def test_demultiplex_only_v_returns_vmat_unitary_s0_48():
    half = 2
    um0 = rand_unitary(half, seed=7)
    um1 = rand_unitary(half, seed=8)
    circ, vmat, wmat = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ.num_qubits == 2
    assert np.allclose(vmat.conj().T @ vmat, np.eye(half), atol=1e-09)

@pytest.mark.parametrize('n', [2, 3])
def test_get_ucrz_matches_multiplexed_rz_unitary_s0_49(n):
    num_angles = 2 ** (n - 1)
    angles = np.linspace(-1.3, 1.7, num_angles)
    circ = _get_ucrz(n, angles.copy(), _vw_type='all')
    assert all_covered(circ, expected_multiplexed_rz(n, angles))

@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('vw_type', ['only_v', 'only_w'])
def test_get_ucrz_reductions_without_final_cx_match_default_s0_50(n, vw_type):
    angles = np.linspace(0.2, 0.9, 2 ** (n - 1))
    default = _get_ucrz(n, angles.copy())
    other = _get_ucrz(n, angles.copy(), _vw_type=vw_type)
    assert other.count_ops() == default.count_ops()
    assert all_covered(other, Operator(default).data)

def test_get_ucrz_mutates_the_angles_argument_s0_51():
    angles = np.array([0.1, 0.2, 0.3, 0.4])
    original = angles.copy()
    _get_ucrz(3, angles)
    assert not np.array_equal(angles, original)

@pytest.mark.parametrize('n,ctrl_index', [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
def test_demultiplex_ctrl_index_places_the_control_qubit_s0_52(n, ctrl_index):
    half = 2 ** (n - 1)
    um0 = rand_unitary(half, seed=1000 + n * 10 + ctrl_index)
    um1 = rand_unitary(half, seed=2000 + n * 10 + ctrl_index)
    circ, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=ctrl_index)
    assert circ.num_qubits == n
    umat = Operator(circ).data
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, n - 1 - ctrl_index)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, um0, atol=1e-09)
    assert np.allclose(um11, um1, atol=1e-09)

def test_demultiplex_default_ctrl_index_is_the_msb_s0_53():
    half = 2
    um0 = rand_unitary(half, seed=31)
    um1 = rand_unitary(half, seed=32)
    default, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    explicit, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all', _ctrl_index=1)
    assert all_covered(default, Operator(explicit).data)
    um00, um11, um01, um10 = _extract_multiplex_blocks(Operator(default).data, 0)
    assert _off_diagonals_are_zero(um01, um10)
    assert np.allclose(um00, um0, atol=1e-09)
    assert np.allclose(um11, um1, atol=1e-09)

@pytest.mark.parametrize('vw_type', ['only_v', 'only_w'])
def test_demultiplex_partial_view_omits_one_side_s0_54(vw_type):
    half = 2
    um0 = rand_unitary(half, seed=41)
    um1 = rand_unitary(half, seed=42)
    full, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    partial, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type=vw_type)
    assert partial.num_qubits == full.num_qubits
    assert not Operator(partial).equiv(Operator(full))

def test_controlled_matrix_matches_forced_a2_disabled_s0_55():
    n = 3
    target = rand_unitary(4, seed=77)
    mat = controlled_matrix(target, n, control_index=0)
    auto = qs_decomposition(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        forced = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert all_covered(auto, mat)
    assert cx_count(auto) == cx_count(forced)

def test_qs_decomposition_does_not_mutate_input_s0_56():
    mat = rand_unitary(8, seed=91)
    original = mat.copy()
    qs_decomposition(mat)
    assert np.array_equal(mat, original)

def test_qs_decomposition_has_no_classical_register_or_measurements_s0_57():
    mat = rand_unitary(8, seed=92)
    circ = qs_decomposition(mat)
    assert circ.num_clbits == 0
    assert circ.cregs == []
    assert 'measure' not in circ.count_ops()

@pytest.mark.parametrize('n', [3, 4])
def test_qs_decomposition_global_phase_matches_up_to_phase_s0_58(n):
    mat = rand_unitary(2 ** n, seed=500 + n)
    circ = qs_decomposition(mat)
    op = Operator(circ)
    assert op.equiv(Operator(mat))
    assert op.num_qubits == n

def test_demultiplex_hermitian_um0um1_takes_eigh_branch_s0_59(monkeypatch):
    calls = {'eigh': 0}
    real_eigh = scipy.linalg.eigh

    def spy(*args, **kwargs):
        calls['eigh'] += 1
        return real_eigh(*args, **kwargs)
    monkeypatch.setattr(scipy.linalg, 'eigh', spy)
    um = rand_unitary(2, seed=123)
    circ, _, _ = call_demultiplex(um, um, opt_a1=True, opt_a2=True, _vw_type='all')
    assert calls['eigh'] >= 1
    assert all_covered(circ, block_diag(um, um))

def test_demultiplex_non_hermitian_um0um1_takes_schur_branch_s0_60(monkeypatch):
    calls = {'schur': 0}
    real_schur = scipy.linalg.schur

    def spy(*args, **kwargs):
        calls['schur'] += 1
        return real_schur(*args, **kwargs)
    monkeypatch.setattr(scipy.linalg, 'schur', spy)
    um0 = rand_unitary(2, seed=5)
    um1 = rand_unitary(2, seed=6)
    circ, _, _ = call_demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    assert calls['schur'] >= 1
    assert all_covered(circ, block_diag(um0, um1))

def test_custom_1q_callable_drives_python_decomposition_path_s0_61():
    mat = rand_unitary(8, seed=3)

    def my_1q(unitary):
        qc = QuantumCircuit(1, name='my1q')
        qc.append(UnitaryGate(unitary), [0])
        return qc
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_1q=my_1q)
    assert any((issubclass(w.category, DeprecationWarning) and 'OneQubitEulerDecomposer' in str(w.message) for w in caught))
    assert circ.num_qubits == 3
    assert all_covered(circ, mat)
    assert set(circ.count_ops()).issubset({'u', 'cx'})
    assert cx_count(circ) == 22

def test_python_body_identity_short_circuits_to_empty_circuit_s0_62():

    def my_1q(unitary):
        qc = QuantumCircuit(1, name='my1q')
        qc.append(UnitaryGate(unitary), [0])
        return qc
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(np.eye(8, dtype=complex), decomposer_1q=my_1q)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0
    assert circ.count_ops() == {}

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _EPS, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _generic_unitary(dim: int, seed: int=42) -> np.ndarray:
    """Generic complex unitary with entry-wise phases (breaks all symmetries)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_close(U: np.ndarray, V: np.ndarray, rtol=1e-06, atol=1e-07):
    """Assert two unitaries agree up to a global phase (gauge-invariant)."""
    d = U.shape[0]
    overlap = abs(np.trace(V.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def _assert_circuit_implements(circ: QuantumCircuit, U_ref: np.ndarray, rtol=1e-06, atol=1e-07):
    """Assert a circuit implements U_ref up to global phase."""
    U = Operator(circ).data
    _assert_unitary_close(U, U_ref, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_closest_unitary_generic_complex_s1_1():
    """_closest_unitary on a generic complex non-unitary matrix returns the
    polar-factor unitary (exact SVD reference)."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A = A * 2.3 + 0.5j * np.eye(4)
    U = _closest_unitary(A)
    V, S, Wdg = scipy.linalg.svd(A)
    U_ref = V @ Wdg
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(U.imag)) > 0.001

def test_qsc_noobs_r1_closest_unitary_already_unitary_s1_2():
    """_closest_unitary of a generic complex unitary returns it exactly."""
    U = _generic_unitary(4, seed=11)
    U2 = _closest_unitary(U)
    np.testing.assert_allclose(U2, U, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_off_diagonals_are_zero_contract_s1_3():
    """_off_diagonals_are_zero detects exact zero blocks and rejects tiny
    nonzero complex entries."""
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    tiny = np.array([[1e-09, 0], [0, 1e-09j]], dtype=complex)
    assert _off_diagonals_are_zero(tiny, z) is False
    assert _off_diagonals_are_zero(z, tiny) is False
    below = np.array([[1e-14, 0], [0, 1e-14j]], dtype=complex)
    assert _off_diagonals_are_zero(below, below) is True
    assert _off_diagonals_are_zero(tiny, z, atol=1e-06) is True

def test_qsc_noobs_r1_extract_multiplex_blocks_2q_s1_4():
    """_extract_multiplex_blocks on a 2-qubit unitary returns the four
    sub-blocks matching explicit slicing for both control indices."""
    U = _generic_unitary(4, seed=21)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, U[:2, :2], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(um11, U[2:, 2:], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(um01, U[:2, 2:], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(um10, U[2:, :2], rtol=1e-12, atol=1e-14)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    U_rec = np.zeros_like(U)
    U_rec[0::2, 0::2] = um00
    U_rec[1::2, 1::2] = um11
    U_rec[0::2, 1::2] = um01
    U_rec[1::2, 0::2] = um10
    np.testing.assert_allclose(U_rec, U, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_extract_multiplex_blocks_3q_s1_5():
    """_extract_multiplex_blocks on a 3-qubit unitary: blocks are 4x4 and
    reconstruct the full matrix for each control index."""
    U = _generic_unitary(8, seed=31)
    for k in range(3):
        um00, um11, um01, um10 = _extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)
        ut = U.reshape((2,) * 6)
        if k != 0:
            ut = np.moveaxis(ut, k, 0)
            ut = np.moveaxis(ut, k + 3, 3)
        ud4 = ut.reshape(2, 4, 2, 4)
        np.testing.assert_allclose(um00, ud4[0, :, 0, :], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(um11, ud4[1, :, 1, :], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(um01, ud4[0, :, 1, :], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(um10, ud4[1, :, 0, :], rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_demultiplex_2q_all_s1_6():
    """_demultiplex on two generic 1-qubit unitaries produces a circuit
    implementing the multiplexed unitary."""
    um0 = _generic_unitary(2, seed=61)
    um1 = _generic_unitary(2, seed=62)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    U_expected = np.block([[um0, np.zeros((2, 2))], [np.zeros((2, 2)), um1]])
    _assert_circuit_implements(circ, U_expected)

def test_qsc_noobs_r1_demultiplex_2q_only_w_s1_7():
    """_demultiplex with _vw_type='only_w' returns a circuit that, when
    combined with the right gate, implements the multiplexer."""
    um0 = _generic_unitary(2, seed=71)
    um1 = _generic_unitary(2, seed=72)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='only_w')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    U = Operator(circ).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_demultiplex_2q_only_v_s1_8():
    """_demultiplex with _vw_type='only_v' returns a circuit that is unitary
    and whose vmat/wmat satisfy the multiplexer relation."""
    um0 = _generic_unitary(2, seed=81)
    um1 = _generic_unitary(2, seed=82)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='only_v')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    U = Operator(circ).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_demultiplex_3q_s1_9():
    """_demultiplex on two generic 2-qubit unitaries produces a 3-qubit
    circuit implementing the multiplexed unitary."""
    um0 = _generic_unitary(4, seed=91)
    um1 = _generic_unitary(4, seed=92)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)
    U_expected = np.block([[um0, np.zeros((4, 4))], [np.zeros((4, 4)), um1]])
    _assert_circuit_implements(circ, U_expected)

def test_qsc_noobs_r1_qs_decomp_1q_generic_s1_10():
    """qs_decomposition on a generic 1-qubit unitary implements it."""
    U = _generic_unitary(2, seed=101)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_1q_identity_s1_11():
    """qs_decomposition on identity returns an empty circuit."""
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_noobs_r1_qs_decomp_1q_with_decomposer_s1_12():
    """qs_decomposition with an explicit OneQubitEulerDecomposer."""
    U = _generic_unitary(2, seed=102)
    decomp = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(U, decomposer_1q=decomp)
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_2q_generic_s1_13():
    """qs_decomposition on a generic 2-qubit unitary implements it."""
    U = _generic_unitary(4, seed=111)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_2q_identity_s1_14():
    """qs_decomposition on 4x4 identity returns an empty 2-qubit circuit."""
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_noobs_r1_qs_decomp_2q_with_decomposer_s1_15():
    """qs_decomposition with an explicit TwoQubitBasisDecomposer."""
    U = _generic_unitary(4, seed=112)
    decomp = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(U, decomposer_2q=decomp)
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_3q_generic_s1_16():
    """qs_decomposition on a generic 3-qubit unitary implements it."""
    U = _generic_unitary(8, seed=121)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_3q_identity_s1_17():
    """qs_decomposition on 8x8 identity returns an empty 3-qubit circuit."""
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsc_noobs_r1_qs_decomp_3q_block_diagonal_s1_18():
    """qs_decomposition on a block-diagonal 3-qubit unitary (multiplexer)
    takes the fast path and implements it."""
    um0 = _generic_unitary(4, seed=131)
    um1 = _generic_unitary(4, seed=132)
    U = np.block([[um0, np.zeros((4, 4))], [np.zeros((4, 4)), um1]])
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_3q_opt_a1_false_s1_19():
    """qs_decomposition with opt_a1=False on a generic 3-qubit unitary."""
    U = _generic_unitary(8, seed=141)
    circ = qs_decomposition(U, opt_a1=False)
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_3q_opt_a2_false_s1_20():
    """qs_decomposition with opt_a2=False on a generic 3-qubit unitary."""
    U = _generic_unitary(8, seed=142)
    circ = qs_decomposition(U, opt_a2=False)
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_3q_opt_a1_a2_false_s1_21():
    """qs_decomposition with both optimizations disabled."""
    U = _generic_unitary(8, seed=143)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_deprecated_callable_1q_s1_22():
    """Passing a non-OneQubitEulerDecomposer callable as decomposer_1q
    emits a DeprecationWarning and still works."""
    U = _generic_unitary(2, seed=151)

    def custom_1q(mat):
        qc = QuantumCircuit(1)
        qc.append(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=custom_1q)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_deprecated_callable_2q_s1_23():
    """Passing a non-TwoQubitBasisDecomposer callable as decomposer_2q
    emits a DeprecationWarning and still works."""
    U = _generic_unitary(4, seed=152)

    def custom_2q(mat):
        qc = QuantumCircuit(2)
        qc.append(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=custom_2q)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_qs_decomp_cross_path_opt_consistency_s1_24():
    """Different optimization flags on the same 3-qubit unitary all implement
    the same unitary (up to global phase)."""
    U = _generic_unitary(8, seed=171)
    c1 = qs_decomposition(U, opt_a1=True, opt_a2=True)
    c2 = qs_decomposition(U, opt_a1=False, opt_a2=True)
    c3 = qs_decomposition(U, opt_a1=True, opt_a2=False)
    c4 = qs_decomposition(U, opt_a1=False, opt_a2=False)
    U1 = Operator(c1).data
    for c in (c2, c3, c4):
        _assert_unitary_close(Operator(c).data, U1)

def test_qsc_noobs_r1_qs_decomp_4q_generic_s1_25():
    """qs_decomposition on a generic 4-qubit unitary implements it."""
    U = _generic_unitary(16, seed=181)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 4
    _assert_circuit_implements(circ, U)

def test_qsc_noobs_r1_eps_constant_s1_26():
    """_EPS is a small positive threshold used for angle pruning."""
    assert _EPS == 1e-10
    assert _EPS > 0

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _EPS, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary(d: int, seed: int) -> np.ndarray:
    """Generic complex unitary with entry-wise phases (recipe I3)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_close_s2(U: np.ndarray, V: np.ndarray, atol: float=1e-07) -> None:
    """Compare two unitaries up to a global phase (gauge-free)."""
    d = U.shape[0]
    overlap = abs(np.trace(V.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def _assert_circuit_implements_s2(qc: QuantumCircuit, U: np.ndarray, atol: float=1e-07) -> None:
    """Assert a circuit implements U up to global phase."""
    _assert_unitary_close_s2(Operator(qc).data, U, atol=atol)

def _dummy_2q_decomp(mat):
    qc = QuantumCircuit(2)
    qc.unitary(UnitaryGate(mat), [0, 1])
    return qc

def test_qsc_noobs_r2_qs_decomposition_1q_custom_callable_s2_1():
    """Line 175: dim==2 with a custom (non-OneQubitEulerDecomposer) callable."""
    U = _rand_unitary(2, seed=101)
    calls = []

    def my_1q_decomp(mat):
        calls.append(np.array(mat, copy=True))
        qc = QuantumCircuit(1)
        qc.unitary(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_1q=my_1q_decomp)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], U, rtol=1e-12, atol=1e-12)
    assert circ.num_qubits == 1
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_2q_custom_callable_s2_2():
    """Lines 180-193: dim==4 with a custom 2q callable (opt_a2 default)."""
    U = _rand_unitary(4, seed=102)
    calls = []

    def my_2q_decomp(mat):
        calls.append(np.array(mat, copy=True))
        qc = QuantumCircuit(2)
        qc.unitary(UnitaryGate(mat), [0, 1])
        return qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, decomposer_2q=my_2q_decomp)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], _closest_unitary(U), rtol=1e-10, atol=1e-10)
    assert circ.num_qubits == 2
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_2q_opt_a2_depth_gt0_s2_3():
    """Lines 181-189: dim==4, opt_a2 True and _depth>0 -> UnitaryGate wrapper."""
    U = _rand_unitary(4, seed=103)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 2
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_2q_opt_a2_false_depth0_s2_4():
    """Line 191: dim==4, opt_a2 False -> TwoQubitBasisDecomposer(CXGate())."""
    U = _rand_unitary(4, seed=104)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 2
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_block_diagonal_opt_a2_false_s2_5():
    """Lines 202-217: 3q block-diagonal matrix with opt_a2=False -> demultiplex path."""
    U0 = _rand_unitary(4, seed=105)
    U1 = _rand_unitary(4, seed=106)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    assert _off_diagonals_are_zero(um01, um10)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_block_diagonal_opt_a2_auto_s2_6():
    """Lines 199-202: 3q block-diagonal matrix with opt_a2=None auto-detects False."""
    U0 = _rand_unitary(4, seed=107)
    U1 = _rand_unitary(4, seed=108)
    U = np.zeros((8, 8), dtype=complex)
    U[:4, :4] = U0
    U[4:, 4:] = U1
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=None, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_generic_opt_a1_false_s2_7():
    """Line 240: 3q generic unitary with opt_a1=False (B2 without zmat)."""
    U = _rand_unitary(8, seed=109)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_generic_opt_a1_true_s2_8():
    """Line 238: 3q generic unitary with opt_a1=True (B2 with zmat)."""
    U = _rand_unitary(8, seed=110)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_apply_a2_s2_9():
    """Line 255: 3q generic unitary with opt_a2=True, _depth==0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=111)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth_gt0_s2_10():
    """Line 255 (return circ): 3q generic unitary with opt_a2=True, _depth>0."""
    U = _rand_unitary(8, seed=112)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_apply_a2_no_qsd2q_returns_ccirc_s2_11():
    """Lines 421-425: circuit with no qsd2q gates -> returns ccirc unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    res = _apply_a2(qc)
    assert res.num_qubits == 2
    _assert_circuit_implements_s2(res, Operator(qc).data)

def test_qsc_noobs_r2_apply_a2_two_qsd2q_merged_s2_12():
    """Lines 431-446: two qsd2q gates -> first decomposed, second merged & decomposed."""
    U1 = _rand_unitary(4, seed=114)
    U2 = _rand_unitary(4, seed=115)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(U2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    names = [instr.operation.name for instr in res.data]
    assert 'qsd2q' not in names
    _assert_circuit_implements_s2(res, U2 @ U1)

def test_qsc_noobs_r2_apply_a2_three_qsd2q_merged_s2_13():
    """Lines 431-446: three qsd2q gates -> pairwise merge loop + final decomposition."""
    U1 = _rand_unitary(4, seed=116)
    U2 = _rand_unitary(4, seed=117)
    U3 = _rand_unitary(4, seed=118)
    qc = QuantumCircuit(2)
    for U in (U1, U2, U3):
        qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    for i in range(3):
        qc.data[i].operation.name = 'qsd2q'
    res = _apply_a2(qc)
    names = [instr.operation.name for instr in res.data]
    assert 'qsd2q' not in names
    _assert_circuit_implements_s2(res, U3 @ U2 @ U1)

def test_qsc_noobs_r2_qs_decomposition_identity_shortcut_s2_14():
    """Identity matrix returns empty circuit (lines 170-171)."""
    for n in (1, 2, 3):
        dim = 2 ** n
        circ = qs_decomposition(np.eye(dim, dtype=complex))
        assert circ.num_qubits == n
        assert len(circ.data) == 0
        _assert_circuit_implements_s2(circ, np.eye(dim, dtype=complex))

def test_qsc_noobs_r2_qs_decomposition_1q_default_decomposer_s2_15():
    """dim==2 with default decomposer (fast path via Rust)."""
    U = _rand_unitary(2, seed=119)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_2q_default_decomposer_s2_16():
    """dim==4 with default decomposer (fast path via Rust)."""
    U = _rand_unitary(4, seed=120)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_default_decomposer_s2_17():
    """dim==8 with default decomposer (fast path via Rust)."""
    U = _rand_unitary(8, seed=121)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a1_false_opt_a2_true_s2_18():
    """3q generic with opt_a1=False, opt_a2=True (auto path)."""
    U = _rand_unitary(8, seed=122)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_block_diagonal_ctrl_index_1_s2_19():
    """3q block-diagonal on middle qubit (ctrl_index=1) with opt_a2=False."""
    U0 = _rand_unitary(4, seed=123)
    U1 = _rand_unitary(4, seed=124)
    U = np.zeros((8, 8), dtype=complex)
    idx0 = [0, 1, 4, 5]
    idx1 = [2, 3, 6, 7]
    U[np.ix_(idx0, idx0)] = U0
    U[np.ix_(idx1, idx1)] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 1)
    assert _off_diagonals_are_zero(um01, um10)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_block_diagonal_ctrl_index_2_s2_20():
    """3q block-diagonal on last qubit (ctrl_index=2) with opt_a2=False."""
    U0 = _rand_unitary(4, seed=125)
    U1 = _rand_unitary(4, seed=126)
    U = np.zeros((8, 8), dtype=complex)
    idx0 = [0, 2, 4, 6]
    idx1 = [1, 3, 5, 7]
    U[np.ix_(idx0, idx0)] = U0
    U[np.ix_(idx1, idx1)] = U1
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 2)
    assert _off_diagonals_are_zero(um01, um10)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_non_block_diagonal_opt_a2_auto_s2_21():
    """3q generic (non-block-diagonal) with opt_a2=None -> auto stays True."""
    U = _rand_unitary(8, seed=127)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=None, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_false_non_block_diagonal_s2_22():
    """3q generic with opt_a2=False (no block-diagonal found) -> full QSD path."""
    U = _rand_unitary(8, seed=128)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a1_false_opt_a2_false_s2_23():
    """3q generic with opt_a1=False, opt_a2=False -> B2 without zmat."""
    U = _rand_unitary(8, seed=129)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a1_true_opt_a2_false_s2_24():
    """3q generic with opt_a1=True, opt_a2=False -> B2 with zmat."""
    U = _rand_unitary(8, seed=130)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=False, decomposer_2q=_dummy_2q_decomp)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_s2_25():
    """3q generic with opt_a2=True, _depth=0 -> _apply_a2 path (line 255)."""
    U = _rand_unitary(8, seed=131)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_s2_26():
    """3q generic with opt_a2=True, _depth=1 -> returns circ (line 255)."""
    U = _rand_unitary(8, seed=132)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth2_s2_27():
    """3q generic with opt_a2=True, _depth=2 -> returns circ (line 255)."""
    U = _rand_unitary(8, seed=133)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=2)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_s2_28():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=134)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_s2_29():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=135)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_s2_30():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=136)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_s2_31():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=137)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_s2_32():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=138)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_s2_33():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=139)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_2_s2_34():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=140)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_2_s2_35():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=141)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_2_s2_36():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=142)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_2_s2_37():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=143)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_2_s2_38():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=144)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_2_s2_39():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=145)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_3_s2_40():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=146)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_3_s2_41():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=147)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_3_s2_42():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=148)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_3_s2_43():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=149)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_3_s2_44():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=150)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_3_s2_45():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=151)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_4_s2_46():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=152)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_4_s2_47():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=153)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_4_s2_48():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=154)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_4_s2_49():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=155)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_4_s2_50():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=156)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_4_s2_51():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=157)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_5_s2_52():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=158)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_5_s2_53():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=159)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_5_s2_54():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=160)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_5_s2_55():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=161)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_5_s2_56():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=162)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_5_s2_57():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=163)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_6_s2_58():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=164)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_6_s2_59():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=165)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_6_s2_60():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=166)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_6_s2_61():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=167)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_6_s2_62():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=168)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_6_s2_63():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=169)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_7_s2_64():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=170)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_7_s2_65():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=171)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_7_s2_66():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=172)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_7_s2_67():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=173)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_7_s2_68():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=174)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_7_s2_69():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=175)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_8_s2_70():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=176)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_8_s2_71():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=177)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_8_s2_72():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=178)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_8_s2_73():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=179)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_8_s2_74():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=180)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_8_s2_75():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=181)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_false_9_s2_76():
    """3q generic with opt_a1=False, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=182)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_false_9_s2_77():
    """3q generic with opt_a1=False, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=183)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=False, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_true_9_s2_78():
    """3q generic with opt_a1=True, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=184)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_true_9_s2_79():
    """3q generic with opt_a1=True, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=185)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth0_opt_a1_none_9_s2_80():
    """3q generic with opt_a1=None, opt_a2=True, _depth=0 -> _apply_a2 path."""
    U = _rand_unitary(8, seed=186)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=0)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)

def test_qsc_noobs_r2_qs_decomposition_3q_opt_a2_true_depth1_opt_a1_none_9_s2_81():
    """3q generic with opt_a1=None, opt_a2=True, _depth=1 -> returns circ."""
    U = _rand_unitary(8, seed=187)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ = qs_decomposition(U, opt_a1=None, opt_a2=True, decomposer_2q=_dummy_2q_decomp, _depth=1)
    assert circ.num_qubits == 3
    _assert_circuit_implements_s2(circ, U)
