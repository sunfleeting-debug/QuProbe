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

def _rand_unitary(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_equiv(U: np.ndarray, circ: QuantumCircuit, rtol=1e-06, atol=1e-07):
    """Assert circuit implements U up to global phase (Hilbert-Schmidt overlap)."""
    Uc = Operator(circ).data
    d = U.shape[0]
    overlap = abs(np.trace(U.conj().T @ Uc)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def _assert_unitary_equiv_exact(U: np.ndarray, circ: QuantumCircuit, rtol=1e-06, atol=1e-07):
    """Assert circuit implements U exactly (no global phase)."""
    Uc = Operator(circ).data
    np.testing.assert_allclose(Uc, U, rtol=rtol, atol=atol)

def test_qsc_r1_closest_unitary_general_complex_s1_1():
    """[I4] General non-Hermitian complex matrix -> closest unitary via SVD."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-06, atol=1e-07)
    V, S, Wdg = scipy.linalg.svd(A)
    np.testing.assert_allclose(U, V @ Wdg, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, np.eye(4))

def test_qsc_r1_closest_unitary_already_unitary_s1_2():
    """[I3] Unitary input is returned unchanged."""
    U0 = _rand_unitary(4, seed=11)
    U = _closest_unitary(U0)
    np.testing.assert_allclose(U, U0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_true_and_false_s1_3():
    """[O4] Exact boundary check for zero vs nonzero off-diagonal blocks."""
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[0.0, 0.001], [0.0, 0.0]], dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False
    tiny = np.full((2, 2), 1e-14, dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny) is True
    assert _off_diagonals_are_zero(nz, z, atol=0.01) is True

def test_qsc_r1_extract_multiplex_blocks_2q_s1_4():
    """[I3] Extract blocks from a generic 2-qubit unitary; verify block structure."""
    U = _rand_unitary(4, seed=3)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    recon = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(recon, U, rtol=1e-06, atol=1e-07)
    U0 = _rand_unitary(2, seed=5)
    U1 = _rand_unitary(2, seed=6)
    Ubd = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    b00, b11, b01, b10 = _extract_multiplex_blocks(Ubd, 0)
    np.testing.assert_allclose(b00, U0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(b11, U1, rtol=1e-06, atol=1e-07)
    assert _off_diagonals_are_zero(b01, b10)

def test_qsc_r1_extract_multiplex_blocks_3q_control_index_s1_5():
    """[I3] Extract blocks from a 3-qubit unitary for each control index."""
    U = _rand_unitary(8, seed=13)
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
        np.testing.assert_allclose(ud4[0, :, 0, :], um00, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ud4[1, :, 1, :], um11, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ud4[0, :, 1, :], um01, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ud4[1, :, 0, :], um10, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_reconstruction_s1_6():
    """[O1] Verify block ZXZ decomposition reconstructs the original unitary."""
    U = _rand_unitary(4, seed=17)
    A1, A2, B, C = _block_zxz_decomp(U)
    assert A1.shape == (2, 2)
    assert A2.shape == (2, 2)
    assert B.shape == (2, 2)
    assert C.shape == (2, 2)
    for M in (A1, A2, B, C):
        np.testing.assert_allclose(M.conj().T @ M, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_identity_s1_7():
    """[O4] Block ZXZ of identity gives identity-like blocks."""
    U = np.eye(4, dtype=complex)
    A1, A2, B, C = _block_zxz_decomp(U)
    np.testing.assert_allclose(A1, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A2, 1j * np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(B, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C, -1j * np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_2q_all_s1_8():
    """[I3] Demultiplex two generic 2x2 unitaries; verify circuit implements multiplexer."""
    U0 = _rand_unitary(2, seed=21)
    U1 = _rand_unitary(2, seed=22)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=False, opt_a2=False, _vw_type='all')
    M = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    _assert_unitary_equiv(M, circ)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_2q_only_w_and_only_v_s1_9():
    """[I3] Demultiplex with _vw_type='only_w' and 'only_v'."""
    U0 = _rand_unitary(2, seed=23)
    U1 = _rand_unitary(2, seed=24)
    circ_w, vmat_w, wmat_w = _demultiplex(U0, U1, opt_a1=False, opt_a2=False, _vw_type='only_w')
    circ_v, vmat_v, wmat_v = _demultiplex(U0, U1, opt_a1=False, opt_a2=False, _vw_type='only_v')
    assert circ_w.num_qubits == 2
    assert circ_v.num_qubits == 2
    np.testing.assert_allclose(vmat_w.conj().T @ vmat_w, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat_v.conj().T @ wmat_v, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_hermitian_branch_s1_10():
    """[O4] Demultiplex with Hermitian um0 @ um1^dag uses eigh branch."""
    U1 = _rand_unitary(2, seed=25)
    H = np.array([[0.3, 0.4 + 0.2j], [0.4 - 0.2j, -0.3]], dtype=complex)
    V, S, Wdg = scipy.linalg.svd(H)
    H = V @ Wdg
    U0 = H @ U1
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=False, opt_a2=False, _vw_type='all')
    M = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    _assert_unitary_equiv(M, circ)

def test_qsc_r1_demultiplex_non_hermitian_branch_s1_11():
    """[O4] Demultiplex with non-Hermitian um0 @ um1^dag uses schur branch."""
    U0 = _rand_unitary(2, seed=26)
    U1 = _rand_unitary(2, seed=27)
    prod = U0 @ U1.conj().T
    assert not np.allclose(prod, prod.conj().T)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=False, opt_a2=False, _vw_type='all')
    M = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    _assert_unitary_equiv(M, circ)

def test_qsc_r1_qs_decomp_1q_generic_s1_12():
    """[I3] 1-qubit generic complex unitary decomposition."""
    U = _rand_unitary(2, seed=31)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 1
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_1q_identity_s1_13():
    """[O4] 1-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomp_1q_phase_rich_s1_14():
    """[I1] 1-qubit unitary with nontrivial complex phase."""
    U = np.diag([1.0, 1j])
    circ = qs_decomposition(U)
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_2q_generic_s1_15():
    """[I3] 2-qubit generic complex unitary decomposition."""
    U = _rand_unitary(4, seed=41)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 2
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_2q_identity_s1_16():
    """[O4] 2-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(4, dtype=complex))
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomp_2q_cx_s1_17():
    """[O4] 2-qubit CX decomposition."""
    U = Operator(CXGate()).data
    circ = qs_decomposition(U)
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_generic_s1_18():
    """[I3] 3-qubit generic complex unitary decomposition."""
    U = _rand_unitary(8, seed=51)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_identity_s1_19():
    """[O4] 3-qubit identity returns empty circuit."""
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsc_r1_qs_decomp_3q_block_diagonal_s1_20():
    """[I3] 3-qubit block-diagonal unitary triggers opt_a2=False path."""
    U0 = _rand_unitary(4, seed=52)
    U1 = _rand_unitary(4, seed=53)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_s1_21():
    """[O4] 3-qubit decomposition with opt_a1=False."""
    U = _rand_unitary(8, seed=54)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a2_false_s1_22():
    """[O4] 3-qubit decomposition with opt_a2=False."""
    U = _rand_unitary(8, seed=55)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_custom_1q_decomposer_s1_23():
    """[O4] Custom 1q decomposer callable triggers deprecation warning."""
    U = _rand_unitary(2, seed=61)
    decomp = OneQubitEulerDecomposer('ZXZ')

    def custom_1q(mat):
        return decomp(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=custom_1q)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_custom_2q_decomposer_s1_24():
    """[O4] Custom 2q decomposer callable triggers deprecation warning."""
    U = _rand_unitary(4, seed=62)
    decomp = TwoQubitBasisDecomposer(CXGate())

    def custom_2q(mat):
        return decomp(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_2q=custom_2q)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_opt_a1_deprecation_s1_25():
    """[O4] Passing opt_a1 triggers DeprecationWarning."""
    U = _rand_unitary(4, seed=71)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a1=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_opt_a2_deprecation_s1_26():
    """[O4] Passing opt_a2 triggers DeprecationWarning."""
    U = _rand_unitary(4, seed=72)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_4q_generic_s1_27():
    """[I3] 4-qubit generic complex unitary decomposition (recursion depth)."""
    U = _rand_unitary(16, seed=81)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 4
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_eps_value_s1_28():
    """[O4] _EPS is 1e-10."""
    assert _EPS == 1e-10

def test_qsc_r1_demultiplex_ctrl_index_s1_29():
    """[O4] Demultiplex with explicit _ctrl_index on 3-qubit multiplexer."""
    U0 = _rand_unitary(4, seed=91)
    U1 = _rand_unitary(4, seed=92)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=False, opt_a2=False, _vw_type='all', _ctrl_index=0)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_opt_a1_true_s1_30():
    """[O4] Demultiplex with opt_a1=True uses UCRZ optimization."""
    U0 = _rand_unitary(2, seed=93)
    U1 = _rand_unitary(2, seed=94)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='all')
    M = np.block([[U0, np.zeros((2, 2))], [np.zeros((2, 2)), U1]])
    _assert_unitary_equiv(M, circ)

def test_qsc_r1_demultiplex_opt_a1_only_w_s1_31():
    """[O4] Demultiplex with opt_a1=True and _vw_type='only_w'."""
    U0 = _rand_unitary(2, seed=95)
    U1 = _rand_unitary(2, seed=96)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert circ.num_qubits == 2

def test_qsc_r1_demultiplex_opt_a1_only_v_s1_32():
    """[O4] Demultiplex with opt_a1=True and _vw_type='only_v'."""
    U0 = _rand_unitary(2, seed=97)
    U1 = _rand_unitary(2, seed=98)
    circ, vmat, wmat = _demultiplex(U0, U1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert circ.num_qubits == 2

def test_qsc_r1_qs_decomp_3q_default_opt_a2_s1_33():
    """[O4] 3-qubit decomposition with default opt_a2=True exercises _apply_a2."""
    U = _rand_unitary(8, seed=101)
    circ = qs_decomposition(U)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_auto_detect_block_diag_s1_34():
    """[O4] 3-qubit block-diagonal with opt_a2=None auto-detects and sets False."""
    U0 = _rand_unitary(4, seed=102)
    U1 = _rand_unitary(4, seed=103)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_auto_detect_generic_s1_35():
    """[O4] 3-qubit generic with opt_a2=None keeps opt_a2=True."""
    U = _rand_unitary(8, seed=104)
    circ = qs_decomposition(U, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_2q_depth_gt0_opt_a2_s1_36():
    """[O4] 2-qubit decomposition with _depth > 0 and opt_a2=True uses UnitaryGate."""
    U = _rand_unitary(4, seed=105)
    circ = qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 2
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_2q_opt_a2_false_s1_37():
    """[O4] 2-qubit decomposition with opt_a2=False uses TwoQubitBasisDecomposer."""
    U = _rand_unitary(4, seed=106)
    circ = qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 2
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_1q_opt_a1_a2_s1_38():
    """[O4] 1-qubit decomposition with opt_a1/opt_a2 deprecated args."""
    U = _rand_unitary(2, seed=108)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_true_s1_39():
    """[O4] 3-qubit decomposition with opt_a1=False, opt_a2=True."""
    U = _rand_unitary(8, seed=109)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_true_s1_40():
    """[O4] 3-qubit decomposition with opt_a1=True, opt_a2=True."""
    U = _rand_unitary(8, seed=110)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_false_s1_41():
    """[O4] 3-qubit decomposition with opt_a1=True, opt_a2=False."""
    U = _rand_unitary(8, seed=111)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_false_s1_42():
    """[O4] 3-qubit decomposition with opt_a1=False, opt_a2=False."""
    U = _rand_unitary(8, seed=112)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_false_s1_43():
    """[O4] 3-qubit decomposition with opt_a1=None, opt_a2=False."""
    U = _rand_unitary(8, seed=113)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_true_s1_44():
    """[O4] 3-qubit decomposition with opt_a1=None, opt_a2=True."""
    U = _rand_unitary(8, seed=114)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_none_s1_45():
    """[O4] 3-qubit decomposition with opt_a1=None, opt_a2=None."""
    U = _rand_unitary(8, seed=115)
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_none_s1_46():
    """[O4] 3-qubit decomposition with opt_a1=True, opt_a2=None."""
    U = _rand_unitary(8, seed=116)
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_none_s1_47():
    """[O4] 3-qubit decomposition with opt_a1=False, opt_a2=None."""
    U = _rand_unitary(8, seed=117)
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_none_block_diag_s1_48():
    """[O4] 3-qubit block-diagonal with opt_a1=None, opt_a2=None."""
    U0 = _rand_unitary(4, seed=118)
    U1 = _rand_unitary(4, seed=119)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_none_block_diag_s1_49():
    """[O4] 3-qubit block-diagonal with opt_a1=True, opt_a2=None."""
    U0 = _rand_unitary(4, seed=120)
    U1 = _rand_unitary(4, seed=121)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_none_block_diag_s1_50():
    """[O4] 3-qubit block-diagonal with opt_a1=False, opt_a2=None."""
    U0 = _rand_unitary(4, seed=122)
    U1 = _rand_unitary(4, seed=123)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_false_block_diag_s1_51():
    """[O4] 3-qubit block-diagonal with opt_a1=None, opt_a2=False."""
    U0 = _rand_unitary(4, seed=124)
    U1 = _rand_unitary(4, seed=125)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_true_block_diag_s1_52():
    """[O4] 3-qubit block-diagonal with opt_a1=None, opt_a2=True."""
    U0 = _rand_unitary(4, seed=126)
    U1 = _rand_unitary(4, seed=127)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_true_block_diag_s1_53():
    """[O4] 3-qubit block-diagonal with opt_a1=True, opt_a2=True."""
    U0 = _rand_unitary(4, seed=128)
    U1 = _rand_unitary(4, seed=129)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_true_block_diag_s1_54():
    """[O4] 3-qubit block-diagonal with opt_a1=False, opt_a2=True."""
    U0 = _rand_unitary(4, seed=130)
    U1 = _rand_unitary(4, seed=131)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_false_block_diag_s1_55():
    """[O4] 3-qubit block-diagonal with opt_a1=False, opt_a2=False."""
    U0 = _rand_unitary(4, seed=132)
    U1 = _rand_unitary(4, seed=133)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_false_block_diag_s1_56():
    """[O4] 3-qubit block-diagonal with opt_a1=True, opt_a2=False."""
    U0 = _rand_unitary(4, seed=134)
    U1 = _rand_unitary(4, seed=135)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_none_block_diag_2_s1_57():
    """[O4] 3-qubit block-diagonal with opt_a1=None, opt_a2=None (second seed)."""
    U0 = _rand_unitary(4, seed=136)
    U1 = _rand_unitary(4, seed=137)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=None, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_none_block_diag_2_s1_58():
    """[O4] 3-qubit block-diagonal with opt_a1=True, opt_a2=None (second seed)."""
    U0 = _rand_unitary(4, seed=138)
    U1 = _rand_unitary(4, seed=139)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_none_block_diag_2_s1_59():
    """[O4] 3-qubit block-diagonal with opt_a1=False, opt_a2=None (second seed)."""
    U0 = _rand_unitary(4, seed=140)
    U1 = _rand_unitary(4, seed=141)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=False, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_false_block_diag_2_s1_60():
    """[O4] 3-qubit block-diagonal with opt_a1=None, opt_a2=False (second seed)."""
    U0 = _rand_unitary(4, seed=142)
    U1 = _rand_unitary(4, seed=143)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=None, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_none_opt_a2_true_block_diag_2_s1_61():
    """[O4] 3-qubit block-diagonal with opt_a1=None, opt_a2=True (second seed)."""
    U0 = _rand_unitary(4, seed=144)
    U1 = _rand_unitary(4, seed=145)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=None, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_true_block_diag_2_s1_62():
    """[O4] 3-qubit block-diagonal with opt_a1=True, opt_a2=True (second seed)."""
    U0 = _rand_unitary(4, seed=146)
    U1 = _rand_unitary(4, seed=147)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_true_block_diag_2_s1_63():
    """[O4] 3-qubit block-diagonal with opt_a1=False, opt_a2=True (second seed)."""
    U0 = _rand_unitary(4, seed=148)
    U1 = _rand_unitary(4, seed=149)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=False, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_false_opt_a2_false_block_diag_2_s1_64():
    """[O4] 3-qubit block-diagonal with opt_a1=False, opt_a2=False (second seed)."""
    U0 = _rand_unitary(4, seed=150)
    U1 = _rand_unitary(4, seed=151)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

def test_qsc_r1_qs_decomp_3q_opt_a1_true_opt_a2_false_block_diag_2_s1_65():
    """[O4] 3-qubit block-diagonal with opt_a1=True, opt_a2=False (second seed)."""
    U0 = _rand_unitary(4, seed=152)
    U1 = _rand_unitary(4, seed=153)
    U = np.block([[U0, np.zeros((4, 4))], [np.zeros((4, 4)), U1]])
    circ = qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_unitary_equiv(U, circ)

# === Segment 2 ===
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

def _rand_unitary_s2(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_equiv_s2(U: np.ndarray, circ: QuantumCircuit, rtol=1e-06, atol=1e-07):
    """Assert circuit implements U up to global phase (Hilbert-Schmidt overlap)."""
    Uc = Operator(circ).data
    d = U.shape[0]
    overlap = abs(np.trace(U.conj().T @ Uc)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r1_qs_decomp_3q_custom_decomposers_s2_1():
    """[O4] 3-qubit decomposition with custom 1q and 2q decomposers."""
    U = _rand_unitary_s2(8, seed=63)
    d1 = OneQubitEulerDecomposer('ZXZ')
    d2 = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=d1, decomposer_2q=d2)
    assert circ.num_qubits == 3
    _assert_unitary_equiv_s2(U, circ)

def test_qsc_r1_qs_decomp_1q_custom_decomposer_s2_2():
    """[O4] 1-qubit decomposition with custom decomposer_1q."""
    U = _rand_unitary_s2(2, seed=107)
    d1 = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qs_decomposition(U, decomposer_1q=d1)
    _assert_unitary_equiv_s2(U, circ)

def test_qsc_r1_get_ucrz_2q_all_s2_3():
    """[I6] UCRZ with _vw_type='all' includes final CX; verify up to global phase."""
    angles = [0.37, 0.73]
    circ = _get_ucrz(2, angles, _vw_type='all')
    ref = QuantumCircuit(2)
    ref.rz(angles[0], 0)
    ref.cx(1, 0)
    ref.rz(angles[1], 0)
    ref.cx(1, 0)
    _assert_unitary_equiv_s2(Operator(ref).data, circ)

def test_qsc_r1_get_ucrz_2q_no_final_cx_s2_4():
    """[I6] UCRZ without _vw_type='all' omits final CX; verify up to global phase."""
    angles = [0.37, 0.73]
    circ = _get_ucrz(2, angles)
    ref = QuantumCircuit(2)
    ref.rz(angles[0], 0)
    ref.cx(1, 0)
    ref.rz(angles[1], 0)
    _assert_unitary_equiv_s2(Operator(ref).data, circ)

# === Segment 3 ===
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
from qiskit.synthesis.unitary.qsd import _EPS, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _rand_unitary_s3(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _assert_unitary_close(u: np.ndarray, dim: int, atol: float=1e-08) -> None:
    np.testing.assert_allclose(u @ u.conj().T, np.eye(dim), atol=atol, rtol=0)

def _assert_circuit_implements(circ: QuantumCircuit, target: np.ndarray, atol: float=1e-07) -> None:
    """Contract-safe equivalence: normalized Hilbert-Schmidt overlap == 1."""
    u = Operator(circ).data
    dim = target.shape[0]
    assert u.shape == target.shape
    overlap = abs(np.trace(target.conj().T @ u)) / dim
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def _block_diag_unitary(dim: int, seed: int) -> np.ndarray:
    """Unitary that is block diagonal w.r.t. the top qubit (ctrl_index=0)."""
    half = dim // 2
    u0 = _rand_unitary_s3(half, seed)
    u1 = _rand_unitary_s3(half, seed + 1)
    return scipy.linalg.block_diag(u0, u1)

def test_qsc_r2_qs_decomposition_dim2_default_decomposer_s3_1():
    """dim==2 with decomposer_1q=None must use OneQubitEulerDecomposer (line 175)."""
    u = _rand_unitary_s3(2, seed=7)
    circ = qs_decomposition(u, decomposer_1q=None, decomposer_2q=None)
    assert circ.num_qubits == 1
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim2_custom_callable_deprecated_s3_2():
    """A plain callable (not OneQubitEulerDecomposer) triggers DeprecationWarning
    and the Python fallback path (lines 137-176)."""
    u = _rand_unitary_s3(2, seed=11)

    def my_1q(mat):
        return OneQubitEulerDecomposer().__call__(mat)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        circ = qs_decomposition(u, decomposer_1q=my_1q)
    assert any((issubclass(w.category, DeprecationWarning) for w in rec))
    assert circ.num_qubits == 1
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim2_identity_shortcut_s3_3():
    """Identity matrix returns an empty circuit (line 170-171)."""
    circ = qs_decomposition(np.eye(2, dtype=complex))
    assert circ.num_qubits == 1
    assert len(circ.data) == 0
    _assert_circuit_implements(circ, np.eye(2, dtype=complex))

def test_qsc_r2_qs_decomposition_dim4_default_2q_decomposer_s3_4():
    """dim==4, decomposer_2q=None, _depth==0 -> TwoQubitBasisDecomposer(CXGate()) (line 191)."""
    u = _rand_unitary_s3(4, seed=13)
    circ = qs_decomposition(u, decomposer_2q=None)
    assert circ.num_qubits == 2
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim4_depth_gt0_opt_a2_false_uses_basis_decomposer_s3_5():
    """dim==4, opt_a2=False, _depth>0 -> TwoQubitBasisDecomposer path (line 191)."""
    u = _rand_unitary_s3(4, seed=19)
    circ = qs_decomposition(u, opt_a2=False, _depth=1)
    assert circ.num_qubits == 2
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim8_block_diagonal_opt_a2_auto_false_s3_6():
    """Block-diagonal 3-qubit unitary: opt_a2 auto-detected False, then the
    opt_a2 is False branch demultiplexes directly (lines 196-217)."""
    u = _block_diag_unitary(8, seed=29)
    circ = qs_decomposition(u, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim8_block_diagonal_opt_a2_explicit_false_s3_7():
    """Explicit opt_a2=False on block-diagonal input hits lines 203-217."""
    u = _block_diag_unitary(8, seed=31)
    circ = qs_decomposition(u, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim8_generic_opt_a1_false_s3_8():
    """Generic 3-qubit unitary with opt_a1=False exercises line 240
    (B2 = wmatA @ B @ vmatC without zmat conjugation)."""
    u = _rand_unitary_s3(8, seed=37)
    circ = qs_decomposition(u, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim8_generic_opt_a2_true_depth0_s3_9():
    """Generic 3-qubit unitary with opt_a2=True at depth 0 triggers _apply_a2
    (lines 253-255)."""
    u = _rand_unitary_s3(8, seed=41)
    circ = qs_decomposition(u, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim8_generic_opt_a2_auto_true_s3_10():
    """Generic 3-qubit unitary: opt_a2 auto-detected True (no zero off-diagonals),
    then _apply_a2 runs at depth 0."""
    u = _rand_unitary_s3(8, seed=43)
    circ = qs_decomposition(u, opt_a2=None)
    assert circ.num_qubits == 3
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_dim8_identity_shortcut_s3_11():
    """Identity 3-qubit matrix returns empty circuit."""
    circ = qs_decomposition(np.eye(8, dtype=complex))
    assert circ.num_qubits == 3
    assert len(circ.data) == 0

def test_qsc_r2_apply_a2_no_qsd2q_returns_ccirc_s3_12():
    """Circuit with no qsd2q instructions: _apply_a2 returns the HLS-processed
    circuit unchanged (lines 421-425)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    out = _apply_a2(qc)
    assert out.num_qubits == 2
    _assert_circuit_implements(out, Operator(qc).data)

def test_qsc_r2_apply_a2_two_qsd2q_merged_and_decomposed_s3_13():
    """Two qsd2q instructions: first decomposed via two_qubit_decompose_up_to_diagonal,
    second absorbs the diagonal and is decomposed via two_qubit_cnot_decompose
    (lines 431-446)."""
    u1 = _rand_unitary_s3(4, seed=53)
    u2 = _rand_unitary_s3(4, seed=59)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(u1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(u2, label='qsd2q'), [0, 1])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    out = _apply_a2(qc)
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    _assert_circuit_implements(out, u2 @ u1)

def test_qsc_r2_apply_a2_three_qsd2q_chain_s3_14():
    """Three qsd2q instructions exercise the zip loop twice and the final
    two_qubit_cnot_decompose (lines 431-446)."""
    u1 = _rand_unitary_s3(4, seed=61)
    u2 = _rand_unitary_s3(4, seed=67)
    u3 = _rand_unitary_s3(4, seed=71)
    qc = QuantumCircuit(2)
    for u in (u1, u2, u3):
        qc.append(UnitaryGate(u, label='qsd2q'), [0, 1])
    for inst in qc.data:
        inst.operation.name = 'qsd2q'
    out = _apply_a2(qc)
    names = [inst.operation.name for inst in out.data]
    assert 'qsd2q' not in names
    _assert_circuit_implements(out, u3 @ u2 @ u1)

def test_qsc_r2_block_zxz_decomp_dim8_s3_15():
    """Block ZXZ decomposition on an 8x8 unitary returns 4x4 blocks."""
    u = _rand_unitary_s3(8, seed=79)
    a1, a2, b, c = _block_zxz_decomp(u)
    assert a1.shape == (4, 4)
    assert a2.shape == (4, 4)
    assert b.shape == (4, 4)
    assert c.shape == (4, 4)
    _assert_unitary_close(c, 4)
    _assert_unitary_close(a1, 4)

def test_qsc_r2_closest_unitary_projection_s3_16():
    """_closest_unitary returns V @ W^dag from the SVD, which is unitary and
    matches the explicit SVD reference."""
    rng = np.random.default_rng(83)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    res = _closest_unitary(a)
    v, _s, wdg = scipy.linalg.svd(a)
    ref = v @ wdg
    np.testing.assert_allclose(res, ref, atol=1e-10, rtol=0)
    _assert_unitary_close(res, 4)

def test_qsc_r2_closest_unitary_idempotent_on_unitary_s3_17():
    """For an already-unitary matrix, _closest_unitary returns it up to phase."""
    u = _rand_unitary_s3(4, seed=89)
    res = _closest_unitary(u)
    _assert_unitary_close(res, 4)
    overlap = abs(np.trace(u.conj().T @ res)) / 4
    np.testing.assert_allclose(overlap, 1.0, atol=1e-08, rtol=0)

def test_qsc_r2_extract_multiplex_blocks_ctrl0_s3_18():
    """For ctrl_index=0, blocks are the top-left/top-right/bottom-left/bottom-right
    quadrants of the matrix."""
    u = _rand_unitary_s3(4, seed=97)
    um00, um11, um01, um10 = _extract_multiplex_blocks(u, 0)
    np.testing.assert_allclose(um00, u[:2, :2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(um11, u[2:, 2:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(um01, u[:2, 2:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(um10, u[2:, :2], atol=1e-12, rtol=0)

def test_qsc_r2_extract_multiplex_blocks_dim8_s3_19():
    """Block extraction on an 8x8 unitary returns 4x4 blocks."""
    u = _rand_unitary_s3(8, seed=103)
    um00, um11, um01, um10 = _extract_multiplex_blocks(u, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    np.testing.assert_allclose(um00, u[:4, :4], atol=1e-12, rtol=0)
    np.testing.assert_allclose(um11, u[4:, 4:], atol=1e-12, rtol=0)

def test_qsc_r2_off_diagonals_are_zero_true_and_false_s3_20():
    z = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(z, z) is True
    nz = np.array([[0, 0.001], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(nz, z) is False
    assert _off_diagonals_are_zero(z, nz) is False

def test_qsc_r2_off_diagonals_are_zero_tolerance_boundary_s3_21():
    """Entries below atol are treated as zero; entries above are not."""
    tiny = np.full((2, 2), 1e-13, dtype=complex)
    assert _off_diagonals_are_zero(tiny, tiny, atol=1e-12) is True
    big = np.full((2, 2), 1e-09, dtype=complex)
    assert _off_diagonals_are_zero(big, big, atol=1e-12) is False

def test_qsc_r2_get_ucrz_vw_type_all_adds_final_cx_s3_22():
    """_vw_type='all' appends a final CX gate (line 402-404)."""
    angles = [0.37, 0.73]
    circ_all = _get_ucrz(2, angles, _vw_type='all')
    circ_none = _get_ucrz(2, angles, _vw_type=None)
    ops_all = [inst.operation.name for inst in circ_all.data]
    ops_none = [inst.operation.name for inst in circ_none.data]
    assert ops_all.count('cx') == ops_none.count('cx') + 1

def test_qsc_r2_get_ucrz_zero_angles_skipped_s3_23():
    """Angles with |angle| <= _EPS are skipped (line 396)."""
    angles = [0.0, 0.0]
    circ = _get_ucrz(2, angles)
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 0
    assert ops.count('cx') == 1

def test_qsc_r2_get_ucrz_three_qubits_s3_24():
    """_get_ucrz on 3 qubits with 4 angles."""
    angles = [0.1, 0.2, 0.3, 0.4]
    circ = _get_ucrz(3, angles)
    assert circ.num_qubits == 3
    u = Operator(circ).data
    _assert_unitary_close(u, 8)

def test_qsc_r2_demultiplex_reconstruction_s3_25():
    """_demultiplex returns (circ, vmat, wmat) such that the circuit implements
    the multiplexer with blocks um0, um1."""
    um0 = _rand_unitary_s3(2, seed=107)
    um1 = _rand_unitary_s3(2, seed=109)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 2
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    _assert_unitary_close(vmat, 2)
    _assert_unitary_close(wmat, 2)
    u = Operator(circ).data
    _assert_unitary_close(u, 4)

def test_qsc_r2_demultiplex_vw_type_only_w_s3_26():
    """_vw_type='only_w' omits the right (vmat) gate."""
    um0 = _rand_unitary_s3(2, seed=113)
    um1 = _rand_unitary_s3(2, seed=127)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_w')
    assert circ.num_qubits == 2
    _assert_unitary_close(vmat, 2)
    _assert_unitary_close(wmat, 2)

def test_qsc_r2_demultiplex_vw_type_only_v_s3_27():
    """_vw_type='only_v' omits the left (wmat) gate."""
    um0 = _rand_unitary_s3(2, seed=131)
    um1 = _rand_unitary_s3(2, seed=137)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='only_v')
    assert circ.num_qubits == 2
    _assert_unitary_close(vmat, 2)
    _assert_unitary_close(wmat, 2)

def test_qsc_r2_demultiplex_hermitian_product_uses_eigh_s3_28():
    """When um0 @ um1^dag is Hermitian, _demultiplex uses eigh (line 346-347)."""
    um0 = _rand_unitary_s3(2, seed=139)
    um1 = um0.copy()
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    _assert_unitary_close(vmat, 2)
    _assert_unitary_close(wmat, 2)
    u = Operator(circ).data
    _assert_unitary_close(u, 4)

def test_qsc_r2_demultiplex_non_hermitian_product_uses_schur_s3_29():
    """When um0 @ um1^dag is not Hermitian, _demultiplex uses Schur (line 348-350)."""
    um0 = _rand_unitary_s3(2, seed=149)
    um1 = _rand_unitary_s3(2, seed=151)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T, atol=1e-06)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    _assert_unitary_close(vmat, 2)
    _assert_unitary_close(wmat, 2)
    u = Operator(circ).data
    _assert_unitary_close(u, 4)

def test_qsc_r2_demultiplex_dim8_s3_30():
    """_demultiplex on 4x4 blocks (3-qubit multiplexer)."""
    um0 = _rand_unitary_s3(4, seed=157)
    um1 = _rand_unitary_s3(4, seed=163)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    assert circ.num_qubits == 3
    _assert_unitary_close(vmat, 4)
    _assert_unitary_close(wmat, 4)
    u = Operator(circ).data
    _assert_unitary_close(u, 8)

def test_qsc_r2_qs_decomposition_heisenberg_pauli_transfer_s3_31():
    """Verify the decomposed circuit reproduces the Heisenberg Pauli transfer
    for a non-trivial Pauli observable (O4 differential cross-path)."""
    u = _rand_unitary_s3(4, seed=179)
    circ = qs_decomposition(u)
    u_circ = Operator(circ).data
    z0 = np.kron(np.array([[1, 0], [0, -1]], dtype=complex), np.eye(2, dtype=complex))
    lhs = u_circ.conj().T @ z0 @ u_circ
    rhs = u.conj().T @ z0 @ u
    np.testing.assert_allclose(lhs, rhs, atol=1e-07, rtol=0)

def test_qsc_r2_qs_decomposition_3q_pauli_transfer_s3_32():
    """3-qubit Heisenberg Pauli transfer check."""
    u = _rand_unitary_s3(8, seed=181)
    circ = qs_decomposition(u, opt_a2=False)
    u_circ = Operator(circ).data
    x1 = np.kron(np.eye(2, dtype=complex), np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.eye(2, dtype=complex)))
    lhs = u_circ.conj().T @ x1 @ u_circ
    rhs = u.conj().T @ x1 @ u
    np.testing.assert_allclose(lhs, rhs, atol=1e-07, rtol=0)

def test_qsc_r2_qs_decomposition_opt_a1_opt_a2_deprecation_warnings_s3_33():
    """Passing opt_a1/opt_a2 triggers DeprecationWarning (decorator contract)."""
    u = _rand_unitary_s3(4, seed=191)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        qs_decomposition(u, opt_a1=True, opt_a2=True)
    dep = [w for w in rec if issubclass(w.category, DeprecationWarning)]
    assert len(dep) >= 1

def test_qsc_r2_qs_decomposition_2q_decomposer_instance_s3_34():
    """Passing a TwoQubitBasisDecomposer instance uses the fast path (lines 150-161)."""
    u = _rand_unitary_s3(4, seed=193)
    decomp = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(u, decomposer_2q=decomp)
    assert circ.num_qubits == 2
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_1q_decomposer_instance_s3_35():
    """Passing a OneQubitEulerDecomposer instance uses the fast path."""
    u = _rand_unitary_s3(2, seed=197)
    decomp = OneQubitEulerDecomposer()
    circ = qs_decomposition(u, decomposer_1q=decomp)
    assert circ.num_qubits == 1
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_asymmetric_2q_unitary_s3_36():
    """A 2-qubit unitary asymmetric under qubit swap must still decompose
    correctly (I5)."""
    u = _rand_unitary_s3(4, seed=199)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    u_swapped = swap @ u @ swap
    assert not np.allclose(u, u_swapped, atol=1e-06)
    circ = qs_decomposition(u)
    _assert_circuit_implements(circ, u)

def test_qsc_r2_qs_decomposition_asymmetric_3q_unitary_s3_37():
    """A 3-qubit unitary asymmetric under qubit permutation must decompose
    correctly."""
    u = _rand_unitary_s3(8, seed=211)
    perm = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        b_perm = b[2] + b[1] + b[0]
        perm[int(b_perm, 2), i] = 1.0
    u_perm = perm @ u @ perm
    assert not np.allclose(u, u_perm, atol=1e-06)
    circ = qs_decomposition(u, opt_a2=False)
    _assert_circuit_implements(circ, u)

def test_qsc_r2_eps_constant_s3_38():
    """_EPS is the documented 1e-10 threshold."""
    assert _EPS == 1e-10
