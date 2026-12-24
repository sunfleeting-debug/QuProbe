# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _EPS, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    qmat, rmat = np.linalg.qr(matrix)
    diagonal = np.diag(rmat)
    return qmat * (diagonal / np.abs(diagonal))

def _without_deprecation_warnings(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return function(*args, **kwargs)

def _assert_unitary(matrix, atol=2e-10):
    identity = np.eye(matrix.shape[0], dtype=complex)
    np.testing.assert_allclose(matrix.conj().T @ matrix, identity, rtol=0, atol=atol)
    np.testing.assert_allclose(matrix @ matrix.conj().T, identity, rtol=0, atol=atol)

def _assert_circuit_matches(circuit, expected, atol=2e-08):
    assert circuit.num_qubits == expected.shape[0].bit_length() - 1
    assert circuit.num_clbits == 0
    actual = Operator(circuit).data
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    _assert_unitary(actual, atol=atol)

def _cx_count(circuit):
    return circuit.decompose(reps=8).count_ops().get('cx', 0)

def _controlled_block_matrix(um0, um1, control):
    """Embed blocks using Qiskit's little-endian physical qubit numbering."""
    dim = 2 * um0.shape[0]
    zero_indices = [index for index in range(dim) if not index >> control & 1]
    one_indices = [index for index in range(dim) if index >> control & 1]
    matrix = np.zeros((dim, dim), dtype=complex)
    matrix[np.ix_(zero_indices, zero_indices)] = um0
    matrix[np.ix_(one_indices, one_indices)] = um1
    return matrix

def _multiplexer_pair(block_dim, hermitian):
    eigenvectors = _random_unitary(block_dim, seed=42)
    if hermitian:
        eigenvalues = np.where(np.arange(block_dim) % 2, -1.0, 1.0)
    else:
        eigenvalues = np.exp(1j * np.linspace(0.23, 2.31, block_dim))
    relative = eigenvectors * eigenvalues @ eigenvectors.conj().T
    um1 = _random_unitary(block_dim, seed=43)
    return (relative @ um1, um1)

def _qsd2q_gate(matrix):
    circuit = QuantumCircuit(2, name='qsd2q')
    circuit.append(UnitaryGate(matrix), [0, 1])
    return circuit.to_gate()

@pytest.mark.parametrize('nqubits', [1, 2, 3])
@pytest.mark.parametrize('use_callable_fallback', [False, True])
def test_qs_decomposition_identity_is_empty_s0_1(nqubits, use_callable_fallback):

    def unexpected_decomposer_call(_matrix):
        pytest.fail('Identity synthesis must not invoke a custom decomposer.')
    kwargs = {}
    if use_callable_fallback:
        kwargs['decomposer_1q'] = unexpected_decomposer_call
    matrix = np.eye(1 << nqubits, dtype=complex)
    circuit = _without_deprecation_warnings(qs_decomposition, matrix, **kwargs)
    _assert_circuit_matches(circuit, matrix, atol=0)
    assert len(circuit.data) == 0
    assert float(circuit.global_phase) == 0.0

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_decomposition_dense_complex_unitary_s0_2(nqubits):
    matrix = np.exp(0.371j) * _random_unitary(1 << nqubits, seed=42 + nqubits)
    original = matrix.copy()
    circuit = qs_decomposition(matrix)
    _assert_circuit_matches(circuit, matrix)
    np.testing.assert_array_equal(matrix, original)
    if nqubits == 1:
        assert _cx_count(circuit) == 0
    elif nqubits == 2:
        assert _cx_count(circuit) == 3
    else:
        assert 0 < _cx_count(circuit) <= 24

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_decomposition_preserves_nontrivial_global_phase_s0_3(nqubits):
    phase = 0.437
    matrix = np.exp(1j * phase) * np.eye(1 << nqubits, dtype=complex)
    circuit = qs_decomposition(matrix)
    _assert_circuit_matches(circuit, matrix)
    np.testing.assert_allclose(Operator(circuit).data[0, 0], np.exp(1j * phase), rtol=0, atol=2e-08)

@pytest.mark.parametrize('basis', ['ZYZ', 'ZXZ'])
@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_decomposition_accepts_typed_decomposers_without_deprecation_s0_4(basis, nqubits):
    matrix = _random_unitary(1 << nqubits, seed=47)
    kwargs = {}
    if nqubits in (1, 3):
        kwargs['decomposer_1q'] = OneQubitEulerDecomposer(basis)
    if nqubits in (2, 3):
        kwargs['decomposer_2q'] = TwoQubitBasisDecomposer(CXGate(), euler_basis=basis)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', DeprecationWarning)
        circuit = qs_decomposition(matrix, **kwargs)
    assert [str(item.message) for item in caught if issubclass(item.category, DeprecationWarning)] == []
    _assert_circuit_matches(circuit, matrix)
    if nqubits == 1:
        middle_rotation = 'ry' if basis == 'ZYZ' else 'rx'
        assert dict(circuit.count_ops()) == {'rz': 2, middle_rotation: 1}
    elif nqubits == 2:
        assert _cx_count(circuit) == 3

@pytest.mark.parametrize('use_callable_fallback', [False, True])
def test_qs_decomposition_optimization_flags_preserve_matrix_and_reduce_cx_s0_5(use_callable_fallback):
    matrix = _random_unitary(8, seed=42)
    kwargs = {}
    if use_callable_fallback:

        def decompose_1q(block):
            return OneQubitEulerDecomposer('ZYZ')(block)
        kwargs['decomposer_1q'] = decompose_1q
    counts = {}
    for opt_a1, opt_a2 in [(False, False), (True, False), (False, True), (True, True)]:
        circuit = _without_deprecation_warnings(qs_decomposition, matrix, opt_a1=opt_a1, opt_a2=opt_a2, **kwargs)
        _assert_circuit_matches(circuit, matrix)
        counts[opt_a1, opt_a2] = _cx_count(circuit)
    default_circuit = _without_deprecation_warnings(qs_decomposition, matrix, **kwargs)
    _assert_circuit_matches(default_circuit, matrix)
    assert 0 < counts[True, True] < counts[False, False] <= 24
    assert counts[True, False] < counts[False, False]
    assert counts[False, True] <= counts[False, False]
    assert counts[True, True] <= counts[True, False]
    assert counts[True, True] <= counts[False, True]
    assert _cx_count(default_circuit) == counts[True, True]

def test_qs_decomposition_callable_1q_is_warned_and_receives_original_matrix_s0_6():
    matrix = np.exp(0.29j) * _random_unitary(2)
    received = []

    def decompose_1q(block):
        received.append(block.copy())
        return OneQubitEulerDecomposer('ZXZ')(block)
    with pytest.warns(DeprecationWarning, match='OneQubitEulerDecomposer.*decomposer_1q') as caught:
        circuit = qs_decomposition(matrix, decomposer_1q=decompose_1q)
    assert len(caught) == 1
    assert len(received) == 1
    np.testing.assert_array_equal(received[0], matrix)
    _assert_circuit_matches(circuit, matrix)

def test_qs_decomposition_callable_2q_receives_closest_unitary_s0_7():
    unitary = _random_unitary(4)
    matrix = unitary @ np.diag([0.94, 1.03, 1.08, 0.97])
    original = matrix.copy()
    received = []

    def decompose_2q(block):
        received.append(block.copy())
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(block), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning, match='TwoQubitBasisDecomposer.*decomposer_2q') as caught:
        circuit = qs_decomposition(matrix, decomposer_2q=decompose_2q)
    assert len(caught) == 1
    assert len(received) == 1
    np.testing.assert_allclose(received[0], unitary, rtol=0, atol=2e-12)
    _assert_unitary(received[0], atol=2e-12)
    _assert_circuit_matches(circuit, unitary)
    np.testing.assert_array_equal(matrix, original)

@pytest.mark.parametrize('nqubits', [1, 2])
def test_qs_decomposition_fallback_uses_default_for_other_base_case_s0_8(nqubits):
    matrix = _random_unitary(1 << nqubits)

    def unexpected_decomposer_call(_matrix):
        pytest.fail('A decomposer for the other base-case size was called.')
    argument = 'decomposer_2q' if nqubits == 1 else 'decomposer_1q'
    with pytest.warns(DeprecationWarning, match=argument):
        circuit = qs_decomposition(matrix, **{argument: unexpected_decomposer_call})
    _assert_circuit_matches(circuit, matrix)
    assert _cx_count(circuit) == (0 if nqubits == 1 else 3)

def test_qs_decomposition_recursive_2q_a2_defers_synthesis_s0_9():
    matrix = _random_unitary(4)

    def unexpected_decomposer_call(_matrix):
        pytest.fail('The one-qubit decomposer must not handle a two-qubit block.')
    circuit = _without_deprecation_warnings(qs_decomposition, matrix, decomposer_1q=unexpected_decomposer_call, opt_a2=True, _depth=1)
    _assert_circuit_matches(circuit, matrix)
    assert circuit.name == 'qsd2q'
    assert dict(circuit.count_ops()) == {'unitary': 1}
    np.testing.assert_allclose(Operator(circuit.data[0].operation).data, matrix, rtol=0, atol=2e-12)

@pytest.mark.parametrize('argument', ['opt_a1', 'opt_a2'])
@pytest.mark.parametrize('value', [False, True])
def test_qs_decomposition_explicit_optimization_option_is_deprecated_s0_10(argument, value):
    matrix = _random_unitary(2)
    with pytest.warns(DeprecationWarning, match=argument):
        circuit = qs_decomposition(matrix, **{argument: value})
    _assert_circuit_matches(circuit, matrix)

@pytest.mark.parametrize('matrix', [pytest.param(np.ones(2, dtype=complex), id='one-dimensional'), pytest.param(np.ones((2, 2, 2), dtype=complex), id='three-dimensional')])
def test_qs_decomposition_rejects_invalid_matrix_rank_s0_11(matrix):
    with pytest.raises((TypeError, ValueError)):
        qs_decomposition(matrix)

def test_qs_decomposition_rejects_nonnumeric_matrix_entries_s0_12():
    with pytest.raises(ValueError, match='complex|convert'):
        qs_decomposition([['not-a-number', 0], [0, 1]])

@pytest.mark.parametrize('argument,nqubits', [('decomposer_1q', 1), ('decomposer_2q', 2)])
def test_qs_decomposition_rejects_noncallable_decomposer_s0_13(argument, nqubits):
    matrix = _random_unitary(1 << nqubits)
    with pytest.raises(TypeError, match='not callable'):
        qs_decomposition(matrix, **{argument: object()})

@pytest.mark.parametrize('control', [0, 1, 2])
def test_qs_decomposition_native_multiplexer_all_control_positions_s0_14(control):
    um0 = _random_unitary(4, seed=42)
    um1 = _random_unitary(4, seed=43)
    matrix = _controlled_block_matrix(um0, um1, control)
    circuit = qs_decomposition(matrix)
    _assert_circuit_matches(circuit, matrix)

@pytest.mark.parametrize('control', [0, 1, 2])
@pytest.mark.parametrize('opt_a2', [None, False])
def test_qs_decomposition_fallback_multiplexer_fast_path_s0_15(monkeypatch, control, opt_a2):
    um0 = _random_unitary(4, seed=42)
    um1 = _random_unitary(4, seed=43)
    matrix = _controlled_block_matrix(um0, um1, control)
    calls = []

    def decompose_1q(block):
        return OneQubitEulerDecomposer()(block)

    def record_demultiplex(*args, **kwargs):
        calls.append((args[0].copy(), args[1].copy(), kwargs.copy()))
        return _demultiplex(*args, **kwargs)
    monkeypatch.setattr('qiskit.synthesis.unitary.qsd._demultiplex', record_demultiplex)
    circuit = _without_deprecation_warnings(qs_decomposition, matrix, decomposer_1q=decompose_1q, opt_a2=opt_a2)
    _assert_circuit_matches(circuit, matrix)
    assert len(calls) == 1
    actual_um0, actual_um1, options = calls[0]
    np.testing.assert_array_equal(actual_um0, um0)
    np.testing.assert_array_equal(actual_um1, um1)
    assert options['_ctrl_index'] == control
    assert options['_vw_type'] == 'all'
    assert options['opt_a1'] is True
    assert options['opt_a2'] is False

@pytest.mark.parametrize('singular_values', [pytest.param([0.2, 0.7, 1.5, 2.3], id='invertible'), pytest.param([1.0, 1.0, 1.0, 1.0], id='already-unitary'), pytest.param([0.0, 0.0, 0.8, 1.7], id='rank-deficient'), pytest.param([0.0, 0.0, 0.0, 0.0], id='zero')])
def test_closest_unitary_polar_factor_and_optimal_distance_s0_16(singular_values):
    singular_values = np.asarray(singular_values)
    left = _random_unitary(4, seed=42)
    right = _random_unitary(4, seed=43)
    matrix = left @ np.diag(singular_values) @ right.conj().T
    original = matrix.copy()
    result = _closest_unitary(matrix)
    _assert_unitary(result, atol=2e-12)
    np.testing.assert_array_equal(matrix, original)
    np.testing.assert_allclose(_closest_unitary(result), result, rtol=0, atol=2e-12)
    positive_factor = result.conj().T @ matrix
    np.testing.assert_allclose(positive_factor, positive_factor.conj().T, rtol=0, atol=2e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(positive_factor), np.sort(singular_values), rtol=0, atol=2e-12)
    assert np.linalg.norm(matrix - result, 'fro') == pytest.approx(np.linalg.norm(singular_values - 1), rel=0, abs=2e-12)
    if np.all(singular_values > 0):
        np.testing.assert_allclose(result, left @ right.conj().T, rtol=0, atol=2e-12)

@pytest.mark.parametrize('dim', [2, 4, 8])
@pytest.mark.parametrize('structure', ['dense', 'identity', 'block_diagonal', 'block_off_diagonal'])
def test_block_zxz_unitary_factors_reconstruct_input_s0_17(dim, structure):
    half = dim // 2
    identity = np.eye(half, dtype=complex)
    zero = np.zeros((half, half), dtype=complex)
    if structure == 'dense':
        matrix = _random_unitary(dim)
    elif structure == 'identity':
        matrix = np.eye(dim, dtype=complex)
    else:
        block0 = _random_unitary(half, seed=42)
        block1 = _random_unitary(half, seed=43)
        if structure == 'block_diagonal':
            matrix = np.block([[block0, zero], [zero, block1]])
        else:
            matrix = np.block([[zero, block0], [block1, zero]])
    original = matrix.copy()
    a1, a2, bmat, cmat = _block_zxz_decomp(matrix)
    for factor in (a1, a2, bmat, cmat):
        _assert_unitary(factor, atol=3e-11)
    left = np.block([[a1, zero], [zero, a2]])
    middle = 0.5 * np.block([[identity + bmat, identity - bmat], [identity - bmat, identity + bmat]])
    right = np.block([[identity, zero], [zero, cmat]])
    np.testing.assert_allclose(left @ middle @ right, matrix, rtol=0, atol=3e-11)
    np.testing.assert_array_equal(matrix, original)

@pytest.mark.parametrize('nqubits,k', [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
def test_extract_multiplex_blocks_matches_computational_basis_slices_s0_18(nqubits, k):
    dim = 1 << nqubits
    entries = np.arange(dim * dim, dtype=float).reshape(dim, dim)
    matrix = entries + 1j * (np.flip(entries) + 0.25)
    original = matrix.copy()
    bit = nqubits - 1 - k
    zeros = [index for index in range(dim) if not index >> bit & 1]
    ones = [index for index in range(dim) if index >> bit & 1]
    expected = (matrix[np.ix_(zeros, zeros)], matrix[np.ix_(ones, ones)], matrix[np.ix_(zeros, ones)], matrix[np.ix_(ones, zeros)])
    actual = _extract_multiplex_blocks(matrix, k)
    for actual_block, expected_block in zip(actual, expected):
        np.testing.assert_array_equal(actual_block, expected_block)
    np.testing.assert_array_equal(matrix, original)

def test_extract_multiplex_blocks_rejects_non_power_of_two_dimension_s0_19():
    with pytest.raises(ValueError, match='reshape'):
        _extract_multiplex_blocks(np.ones((3, 3), dtype=complex), 0)

@pytest.mark.parametrize('value01,value10,expected', [(0j, 0j, True), (5e-13j, 7.5e-13, True), (1e-12, 0j, True), (1.01e-12, 0j, False), (0j, -1.01e-12j, False), (8e-13 + 8e-13j, 0j, False)])
def test_off_diagonals_are_zero_absolute_tolerance_s0_20(value01, value10, expected):
    block01 = np.zeros((2, 2), dtype=complex)
    block10 = np.zeros((2, 2), dtype=complex)
    block01[0, 1] = value01
    block10[1, 0] = value10
    assert _off_diagonals_are_zero(block01, block10) == expected
    assert _off_diagonals_are_zero(block10, block01) == expected
    assert _off_diagonals_are_zero(block01, block10, atol=2e-12)
    assert _off_diagonals_are_zero(block01, block10, atol=0) == (value01 == 0 and value10 == 0)

@pytest.mark.parametrize('hermitian', [False, True])
@pytest.mark.parametrize('block_dim,control', [(2, 0), (2, None), (4, 0), (4, 1), (4, None)])
def test_demultiplex_full_reconstruction_and_factor_identities_s0_21(block_dim, control, hermitian):
    um0, um1 = _multiplexer_pair(block_dim, hermitian)
    product = um0 @ um1.conj().T
    assert np.allclose(product, product.conj().T, rtol=0, atol=1e-12) == hermitian
    circuit, vmat, wmat = _without_deprecation_warnings(_demultiplex, um0, um1, opt_a1=True, opt_a2=False, _vw_type='all', _ctrl_index=control)
    _assert_unitary(vmat, atol=2e-12)
    _assert_unitary(wmat, atol=2e-12)
    dmat = vmat.conj().T @ um0 @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), rtol=0, atol=2e-12)
    np.testing.assert_allclose(np.abs(np.diag(dmat)), np.ones(block_dim), rtol=0, atol=2e-12)
    np.testing.assert_allclose(vmat @ dmat.conj().T @ wmat, um1, rtol=0, atol=2e-12)
    np.testing.assert_allclose(vmat @ dmat @ dmat @ vmat.conj().T, product, rtol=0, atol=2e-12)
    actual_control = block_dim.bit_length() - 1 if control is None else control
    expected = _controlled_block_matrix(um0, um1, actual_control)
    _assert_circuit_matches(circuit, expected)

@pytest.mark.parametrize('vw_type', ['all', 'only_w', 'only_v'])
@pytest.mark.parametrize('opt_a1', [False, True])
def test_demultiplex_partial_circuits_and_omitted_cx_s0_22(vw_type, opt_a1):
    um0, um1 = _multiplexer_pair(4, hermitian=False)
    circuit, vmat, wmat = _without_deprecation_warnings(_demultiplex, um0, um1, opt_a1=opt_a1, opt_a2=False, _vw_type=vw_type)
    dmat = vmat.conj().T @ um0 @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), rtol=0, atol=2e-12)
    zero = np.zeros((4, 4), dtype=complex)
    center = np.block([[dmat, zero], [zero, dmat.conj().T]])
    embedded_v = np.kron(np.eye(2), vmat)
    embedded_w = np.kron(np.eye(2), wmat)
    closing_cx = QuantumCircuit(3)
    closing_cx.cx(1, 2)
    cx_matrix = Operator(closing_cx).data
    if vw_type == 'all':
        expected = embedded_v @ center @ embedded_w
    elif vw_type == 'only_w':
        expected = center @ embedded_w
        if opt_a1:
            expected = cx_matrix @ expected
    else:
        expected = embedded_v @ center
        if opt_a1:
            expected = expected @ cx_matrix
    _assert_circuit_matches(circuit, expected)

@pytest.mark.parametrize('sign', [1, -1])
def test_demultiplex_degenerate_equal_or_opposite_blocks_s0_23(sign):
    um1 = _random_unitary(4)
    um0 = sign * um1
    circuit, vmat, wmat = _without_deprecation_warnings(_demultiplex, um0, um1, _vw_type='all')
    _assert_unitary(vmat, atol=2e-12)
    _assert_unitary(wmat, atol=2e-12)
    _assert_circuit_matches(circuit, _controlled_block_matrix(um0, um1, control=2))

@pytest.mark.parametrize('nqubits', [2, 3])
@pytest.mark.parametrize('complete', [False, True])
def test_get_ucrz_matches_controlled_rz_and_gray_code_cx_sequence_s0_24(nqubits, complete):
    original_angles = [0.27, -0.31] if nqubits == 2 else [0.17, -0.83, 1.12, 2.03]
    circuit = _get_ucrz(nqubits, original_angles.copy(), _vw_type='all' if complete else None)
    diagonal = [np.exp((1j if index & 1 else -1j) * original_angles[index >> 1] / 2) for index in range(1 << nqubits)]
    expected = np.diag(diagonal)
    if not complete:
        closing_cx = QuantumCircuit(nqubits)
        closing_cx.cx(nqubits - 1, 0)
        expected = Operator(closing_cx).data @ expected
    _assert_circuit_matches(circuit, expected, atol=2e-12)
    assert circuit.count_ops().get('rz', 0) == len(original_angles)
    assert circuit.count_ops().get('cx', 0) == len(original_angles) - (0 if complete else 1)
    actual_pairs = [tuple((circuit.find_bit(qubit).index for qubit in instruction.qubits)) for instruction in circuit.data if instruction.operation.name == 'cx']
    expected_pairs = [(1, 0), (1, 0)] if nqubits == 2 else [(1, 0), (2, 0), (1, 0), (2, 0)]
    if not complete:
        expected_pairs = expected_pairs[:-1]
    assert actual_pairs == expected_pairs

@pytest.mark.parametrize('angle', [0.0, _EPS / 2, _EPS, 2 * _EPS, -2 * _EPS])
@pytest.mark.parametrize('complete', [False, True])
def test_get_ucrz_rotation_threshold_and_zero_angle_cancellation_s0_25(angle, complete):
    circuit = _get_ucrz(3, [angle] * 4, _vw_type='all' if complete else None)
    retained = abs(angle) > _EPS
    reference = QuantumCircuit(3)
    if retained:
        reference.rz(angle, 0)
    if not complete:
        reference.cx(2, 0)
    _assert_circuit_matches(circuit, Operator(reference).data, atol=1e-14)
    assert circuit.count_ops().get('rz', 0) == int(retained)
    assert circuit.count_ops().get('cx', 0) == (4 if complete else 3)

def test_apply_a2_without_marked_blocks_preserves_operator_and_basis_s0_26():
    circuit = QuantumCircuit(3)
    circuit.global_phase = 0.317
    circuit.u(0.21, -0.38, 0.73, 0)
    circuit.cx(0, 1)
    circuit.u(-0.44, 0.19, 0.61, 2)
    circuit.cx(1, 2)
    circuit.rz(0.51, 1)
    expected = Operator(circuit).data
    result = _apply_a2(circuit)
    _assert_circuit_matches(result, expected)
    assert set(result.count_ops()) <= {'u', 'cx'}
    assert _cx_count(result) == 2

@pytest.mark.parametrize('nblocks', [2, 3])
def test_apply_a2_multiple_blocks_preserves_operator_and_saves_one_cx_per_link_s0_27(nblocks):
    circuit = QuantumCircuit(3)
    circuit.global_phase = 0.283
    for index in range(nblocks):
        matrix = _random_unitary(4, seed=42 + index)
        circuit.append(_qsd2q_gate(matrix), [0, 1])
        if index < nblocks - 1:
            circuit.rz(-0.13 * (index + 1), 0)
            circuit.ry(0.29 * (index + 1), 2)
    expected = Operator(circuit).data
    result = _apply_a2(circuit)
    _assert_circuit_matches(result, expected)
    assert result.count_ops().get('qsd2q', 0) == 0
    optimized_cx = _cx_count(result)
    assert optimized_cx == 2 * (nblocks - 1) + 3
    assert 3 * nblocks - optimized_cx == nblocks - 1

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.synthesis.unitary.qsd import _apply_a2, qs_decomposition

@pytest.mark.parametrize('representation', ['nested_list', 'real', 'negative_strides'])
def test_qs_decomposition_accepts_array_like_and_strided_inputs_s1_1(representation):
    rng = np.random.default_rng(42)
    if representation == 'real':
        matrix, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        supplied = matrix
    else:
        raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        matrix, triangular = np.linalg.qr(raw)
        diagonal = np.diag(triangular)
        matrix = matrix * (diagonal / np.abs(diagonal))
        if representation == 'nested_list':
            supplied = matrix.tolist()
        else:
            matrix = matrix[::-1, ::-1]
            supplied = matrix
            assert all((stride < 0 for stride in supplied.strides))
            assert not supplied.flags.c_contiguous
    normalized = np.ascontiguousarray(supplied, dtype=np.complex128)
    np.testing.assert_array_equal(normalized, matrix)
    assert normalized.flags.c_contiguous
    circuit = qs_decomposition(normalized)
    assert circuit.num_qubits == 2
    assert circuit.num_clbits == 0
    actual = Operator(circuit).data
    np.testing.assert_allclose(actual, matrix, rtol=0, atol=2e-08)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), rtol=0, atol=2e-08)

# === Segment 2 ===
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

def test_apply_a2_single_marked_block_is_renamed_without_changing_unitary_s2_1():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix, triangular = np.linalg.qr(raw)
    diagonal = np.diag(triangular)
    matrix = matrix * (diagonal / np.abs(diagonal))
    block = QuantumCircuit(2, name='qsd2q')
    block.append(UnitaryGate(matrix), [0, 1])
    circuit = QuantumCircuit(3)
    circuit.global_phase = -0.239
    circuit.h(2)
    circuit.append(block.to_gate(), [0, 1])
    circuit.rz(0.47, 2)
    expected = Operator(circuit).data.copy()
    result = _apply_a2(circuit)
    assert result.num_qubits == 3
    assert result.num_clbits == 0
    np.testing.assert_allclose(Operator(result).data, expected, rtol=0, atol=2e-08)
    assert sorted((len(instruction.qubits) for instruction in result.data)) == [1, 1, 2]
    two_qubit_instructions = [instruction for instruction in result.data if len(instruction.qubits) == 2]
    assert len(two_qubit_instructions) == 1
    retained_block = two_qubit_instructions[0]
    assert retained_block.operation.name != 'qsd2q'
    assert [result.find_bit(qubit).index for qubit in retained_block.qubits] == [0, 1]
    np.testing.assert_allclose(Operator(retained_block.operation).data, matrix, rtol=0, atol=2e-12)
    single_qubit_instructions = [instruction for instruction in result.data if len(instruction.qubits) == 1]
    assert [instruction.operation.name for instruction in single_qubit_instructions] == ['u', 'u']
    assert [result.find_bit(instruction.qubits[0]).index for instruction in single_qubit_instructions] == [2, 2]

# === Segment 3 ===
from functools import lru_cache
from itertools import product
import warnings
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, qs_decomposition
pytestmark = pytest.mark.filterwarnings('ignore:.*opt_a[12].*:DeprecationWarning')

def _qsc_haar(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

@lru_cache(maxsize=None)
def _qsc_pauli_basis(dim):
    single_qubit = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    matrices = []
    for factors in product(single_qubit, repeat=dim.bit_length() - 1):
        matrix = np.ones((1, 1), dtype=complex)
        for factor in factors:
            matrix = np.kron(matrix, factor)
        matrices.append(matrix)
    return np.stack(matrices)

def _qsc_assert_circuit_matches(circuit, reference):
    dim = reference.shape[0]
    assert 1 << circuit.num_qubits == dim
    assert circuit.num_clbits == 0
    actual = Operator(circuit).data
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dim), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dim, 1.0, rtol=1e-06, atol=1e-07)
    paulis = _qsc_pauli_basis(dim)
    actual_images = actual.conj().T @ paulis @ actual
    reference_images = reference.conj().T @ paulis @ reference
    actual_transfer = np.einsum('aij,bji->ab', actual_images, paulis).real / dim
    reference_transfer = np.einsum('aij,bji->ab', reference_images, paulis).real / dim
    np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('dim', [2, 4, 8])
def test_qsc_noobs_r1_default_generic_complex_unitaries_s3_1(dim):
    unitary = _qsc_haar(dim, 4200 + dim)
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.001
    assert np.linalg.norm(unitary - unitary.T) > 0.001
    assert np.linalg.norm(unitary - unitary.conj()) > 0.001
    assert np.linalg.norm(unitary @ unitary - np.eye(dim)) > 0.001
    _qsc_assert_circuit_matches(qs_decomposition(unitary), unitary)

@pytest.mark.parametrize('operation', ['adjoint', 'conjugate', 'transpose'])
def test_qsc_noobs_r1_transformed_unitaries_and_inverse_round_trip_s3_2(operation):
    unitary = _qsc_haar(4, 43)
    references = {'adjoint': unitary.conj().T, 'conjugate': unitary.conj(), 'transpose': unitary.T}
    reference = references[operation]
    assert np.linalg.norm(reference - unitary) > 0.001
    circuit = qs_decomposition(reference)
    _qsc_assert_circuit_matches(circuit, reference)
    if operation == 'adjoint':
        forward = qs_decomposition(unitary)
        _qsc_assert_circuit_matches(forward, unitary)
        _qsc_assert_circuit_matches(forward.compose(circuit), np.eye(4, dtype=complex))

@pytest.mark.parametrize('basis,axis', [('ZYZ', 'ry'), ('ZXZ', 'rx')])
def test_qsc_noobs_r1_typed_one_qubit_decomposer_basis_dispatch_s3_3(basis, axis):
    unitary = _qsc_haar(2, 101)
    decomposer = OneQubitEulerDecomposer(basis)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always', DeprecationWarning)
        circuit = qs_decomposition(unitary, decomposer_1q=decomposer)
    assert not any((issubclass(w.category, DeprecationWarning) for w in recorded))
    assert set(circuit.count_ops()) <= {'rz', axis}
    assert axis in circuit.count_ops()
    _qsc_assert_circuit_matches(circuit, unitary)

@pytest.mark.parametrize('dim', [4, 8])
def test_qsc_noobs_r1_typed_two_qubit_decomposer_and_recursive_synthesis_s3_4(dim):
    unitary = _qsc_haar(dim, 230 + dim)
    one = OneQubitEulerDecomposer('ZXZ')
    two = TwoQubitBasisDecomposer(CXGate(), euler_basis='ZXZ')
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always', DeprecationWarning)
        circuit = qs_decomposition(unitary, decomposer_1q=one, decomposer_2q=two)
    assert not any((issubclass(w.category, DeprecationWarning) for w in recorded))
    _qsc_assert_circuit_matches(circuit, unitary)
    if dim == 4:
        assert set(circuit.count_ops()) <= {'rx', 'rz', 'cx'}
        assert circuit.count_ops().get('cx', 0) > 0

@pytest.mark.parametrize('dim,argument,expected_type', [(2, 'decomposer_1q', 'OneQubitEulerDecomposer'), (4, 'decomposer_2q', 'TwoQubitBasisDecomposer')])
def test_qsc_noobs_r1_callable_dispatch_receives_complex_matrix_and_warns_s3_5(dim, argument, expected_type):
    unitary = _qsc_haar(dim, 350 + dim)
    received = []

    def custom_decomposer(matrix):
        received.append(matrix.copy())
        result = QuantumCircuit(dim.bit_length() - 1)
        result.unitary(matrix, list(range(result.num_qubits)))
        return result
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always', DeprecationWarning)
        circuit = qs_decomposition(unitary, **{argument: custom_decomposer})
    assert len(received) == 1
    np.testing.assert_allclose(received[0], unitary, rtol=1e-06, atol=1e-07)
    assert any((issubclass(w.category, DeprecationWarning) and argument in str(w.message) and (expected_type in str(w.message)) for w in recorded))
    _qsc_assert_circuit_matches(circuit, unitary)

@pytest.mark.parametrize('dim', [2, 8])
def test_qsc_noobs_r1_python_identity_boundary_does_not_invoke_decomposer_s3_6(dim):

    def must_not_run(matrix):
        raise AssertionError('Identity must bypass custom synthesis')
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always', DeprecationWarning)
        circuit = qs_decomposition(np.eye(dim, dtype=complex), decomposer_1q=must_not_run)
    assert any(('decomposer_1q' in str(w.message) for w in recorded))
    assert len(circuit.data) == 0
    _qsc_assert_circuit_matches(circuit, np.eye(dim, dtype=complex))

@pytest.mark.parametrize('opt_a1,opt_a2', [(None, None), (False, False), (True, False), (False, True), (True, True)])
def test_qsc_noobs_r1_python_recursive_path_optimization_equivalence_s3_7(opt_a1, opt_a2):
    unitary = _qsc_haar(8, 504)
    one = OneQubitEulerDecomposer('ZYZ')

    def custom_one(matrix):
        return one(matrix)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always', DeprecationWarning)
        circuit = qs_decomposition(unitary, opt_a1=opt_a1, opt_a2=opt_a2, decomposer_1q=custom_one)
    assert any(('decomposer_1q' in str(w.message) for w in recorded))
    for name, value in [('opt_a1', opt_a1), ('opt_a2', opt_a2)]:
        if value is not None:
            assert any((name in str(w.message) for w in recorded))
    _qsc_assert_circuit_matches(circuit, unitary)
