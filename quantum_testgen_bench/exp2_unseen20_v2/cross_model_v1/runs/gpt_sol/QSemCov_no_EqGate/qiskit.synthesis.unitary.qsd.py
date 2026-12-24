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
import warnings
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _EPS, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _qsc_r2_unitary(d, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _qsc_r2_assert_circuit(circuit, reference):
    actual = Operator(circuit).data
    d = reference.shape[0]
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / d, 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    n = d.bit_length() - 1
    observables = []
    for site in range(n):
        for index in (1, 2, 3):
            p = np.array([[1.0]], dtype=complex)
            for k in range(n):
                p = np.kron(p, paulis[index if k == site else 0])
            observables.append(p)
    if n > 1:
        p = np.array([[1.0]], dtype=complex)
        for k in range(n):
            p = np.kron(p, paulis[2 if k < 2 else 1])
        observables.append(p)
    for p in observables:
        expected_image = reference.conj().T @ p @ reference
        actual_image = actual.conj().T @ p @ actual
        np.testing.assert_allclose(actual_image, expected_image, rtol=1e-06, atol=1e-07)
        for q in observables:
            np.testing.assert_allclose(np.trace(actual_image @ q).real / d, np.trace(expected_image @ q).real / d, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('d', [2, 4, 8])
@pytest.mark.parametrize('custom', [False, True])
def test_qsc_r2_generic_unitary_native_and_callable_paths_s3_1(d, custom):
    u = _qsc_r2_unitary(d, 410 + d)
    kwargs = {}
    if custom:
        one = OneQubitEulerDecomposer('ZYZ')
        two = TwoQubitBasisDecomposer(CXGate())
        kwargs = {'decomposer_1q': lambda matrix: one(matrix), 'decomposer_2q': lambda matrix: two(matrix)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = qs_decomposition(u, **kwargs)
        inverse = qs_decomposition(u.conj().T, **kwargs)
    assert circuit.num_qubits == d.bit_length() - 1
    _qsc_r2_assert_circuit(circuit, u)
    _qsc_r2_assert_circuit(inverse, u.conj().T)
    _qsc_r2_assert_circuit(circuit.compose(inverse), np.eye(d))

@pytest.mark.parametrize('opt_a1,opt_a2', [(False, False), (True, False), (False, True), (True, True)])
def test_qsc_r2_optimization_flags_preserve_complex_three_qubit_action_s3_2(opt_a1, opt_a2):
    u = _qsc_r2_unitary(8, 522)
    one = OneQubitEulerDecomposer()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        native = qs_decomposition(u, opt_a1=opt_a1, opt_a2=opt_a2)
        fallback = qs_decomposition(u, opt_a1=opt_a1, opt_a2=opt_a2, decomposer_1q=lambda matrix: one(matrix))
    _qsc_r2_assert_circuit(native, u)
    _qsc_r2_assert_circuit(fallback, u)
    _qsc_r2_assert_circuit(fallback, Operator(native).data)

def test_qsc_r2_explicit_decomposer_instances_and_identity_s3_3():
    u = _qsc_r2_unitary(4, 530)
    circuit = qs_decomposition(u, decomposer_1q=OneQubitEulerDecomposer('ZXZ'), decomposer_2q=TwoQubitBasisDecomposer(CXGate()))
    _qsc_r2_assert_circuit(circuit, u)
    one = OneQubitEulerDecomposer()
    for d in (2, 4, 8):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            identity = qs_decomposition(np.eye(d, dtype=complex), decomposer_1q=lambda matrix: one(matrix))
        assert len(identity.data) == 0
        _qsc_r2_assert_circuit(identity, np.eye(d))

@pytest.mark.parametrize('k', [0, 1, 2])
def test_qsc_r2_extract_blocks_matches_explicit_bit_indices_s3_4(k):
    u = _qsc_r2_unitary(8, 601)
    bit = 2 - k
    indices = [[index for index in range(8) if index >> bit & 1 == value] for value in (0, 1)]
    actual = _extract_multiplex_blocks(u, k)
    for block, (row, col) in zip(actual, [(0, 0), (1, 1), (0, 1), (1, 0)]):
        np.testing.assert_allclose(block, u[np.ix_(indices[row], indices[col])], rtol=1e-12, atol=1e-12)

def test_qsc_r2_extract_blocks_rejects_non_power_of_two_shape_s3_5():
    with pytest.raises(ValueError):
        _extract_multiplex_blocks(np.ones((3, 3), dtype=complex), 0)

def test_qsc_r2_zero_off_blocks_checks_both_blocks_and_absolute_tolerance_s3_6():
    zero = np.zeros((2, 2), dtype=complex)
    near = zero.copy()
    near[0, 1] = 6e-13 + 6e-13j
    far = zero.copy()
    far[1, 0] = 9e-13 + 9e-13j
    assert _off_diagonals_are_zero(zero, zero)
    assert _off_diagonals_are_zero(near, near)
    assert not _off_diagonals_are_zero(far, zero)
    assert not _off_diagonals_are_zero(zero, far)
    assert _off_diagonals_are_zero(far, far, atol=2e-12)
    assert not _off_diagonals_are_zero(near, zero, atol=5e-13)

@pytest.mark.parametrize('d', [4, 8])
def test_qsc_r2_block_zxz_reconstructs_all_complex_blocks_s3_7(d):
    u = _qsc_r2_unitary(d, 700 + d)
    a1, a2, b, c = _block_zxz_decomp(u)
    m = d // 2
    eye = np.eye(m)
    zero = np.zeros((m, m))
    for factor in (a1, a2, b, c):
        np.testing.assert_allclose(factor.conj().T @ factor, eye, rtol=1e-06, atol=1e-07)
    h = np.block([[eye, eye], [eye, -eye]]) / np.sqrt(2)
    left = np.block([[a1, zero], [zero, a2]])
    middle = np.block([[eye, zero], [zero, b]])
    right = np.block([[eye, zero], [zero, c]])
    np.testing.assert_allclose(left @ h @ middle @ h @ right, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_closest_unitary_polar_factor_and_covariance_s3_8():
    u = _qsc_r2_unitary(4, 801)
    v = _qsc_r2_unitary(4, 802)
    positive = v @ np.diag([0.17, 0.61, 1.43, 2.19]) @ v.conj().T
    matrix = u @ positive
    result = _closest_unitary(matrix)
    np.testing.assert_allclose(result, u, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result.conj().T @ matrix, positive, rtol=1e-06, atol=1e-07)
    left = _qsc_r2_unitary(4, 803)
    right = _qsc_r2_unitary(4, 804)
    np.testing.assert_allclose(_closest_unitary(left @ matrix @ right), left @ result @ right, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_closest_unitary(matrix.conj().T), result.conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('n', [2, 3])
def test_qsc_r2_ucrz_matches_analytical_controlled_rotations_s3_9(n):
    angles = np.array([0.37, -0.73, 1.19, -2.03][:2 ** (n - 1)])
    diagonal = np.empty(2 ** n, dtype=complex)
    for control, angle in enumerate(angles):
        diagonal[2 * control] = np.exp(-0.5j * angle)
        diagonal[2 * control + 1] = np.exp(0.5j * angle)
    full = _get_ucrz(n, angles.copy(), _vw_type='all')
    _qsc_r2_assert_circuit(full, np.diag(diagonal))
    truncated = _get_ucrz(n, angles.copy())
    restored = truncated.copy()
    restored.cx(n - 1, 0)
    _qsc_r2_assert_circuit(restored, np.diag(diagonal))
    assert full.count_ops().get('cx', 0) == 2 ** (n - 1)
    assert truncated.count_ops().get('cx', 0) == 2 ** (n - 1) - 1

def test_qsc_r2_ucrz_skips_zero_and_subthreshold_rotations_s3_10():
    for angle in (0.0, _EPS / 4):
        circuit = _get_ucrz(3, np.full(4, angle), _vw_type='all')
        assert circuit.count_ops().get('rz', 0) == 0
        _qsc_r2_assert_circuit(circuit, np.eye(8))

@pytest.mark.parametrize('hermitian_product', [False, True])
@pytest.mark.parametrize('mode', ['all', 'only_w', 'only_v'])
def test_qsc_r2_demultiplex_factorization_and_partial_circuits_s3_11(hermitian_product, mode):
    u1 = _qsc_r2_unitary(4, 901)
    if hermitian_product:
        basis = _qsc_r2_unitary(4, 902)
        reflection = basis @ np.diag([-1, -1, 1, 1]) @ basis.conj().T
        u0 = reflection @ u1
    else:
        u0 = _qsc_r2_unitary(4, 903)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit, v, w = _demultiplex(u0, u1, opt_a1=False, opt_a2=False, _vw_type=mode)
    for factor in (v, w):
        np.testing.assert_allclose(factor.conj().T @ factor, np.eye(4), rtol=1e-06, atol=1e-07)
    d = v.conj().T @ u0 @ w.conj().T
    np.testing.assert_allclose(d, np.diag(np.diag(d)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(v @ d.conj().T @ w, u1, rtol=1e-06, atol=1e-07)
    completed = QuantumCircuit(3)
    if mode == 'only_v':
        completed.append(UnitaryGate(w), [0, 1])
    completed.compose(circuit, inplace=True)
    if mode == 'only_w':
        completed.append(UnitaryGate(v), [0, 1])
    zero = np.zeros((4, 4), dtype=complex)
    reference = np.block([[u0, zero], [zero, u1]])
    _qsc_r2_assert_circuit(completed, reference)

@pytest.mark.parametrize('control', [0, 1, 2])
def test_qsc_r2_multiplexer_control_layout_and_structured_qsd_s3_12(control):
    u0 = _qsc_r2_unitary(4, 950)
    u1 = _qsc_r2_unitary(4, 951)
    targets = [q for q in range(3) if q != control]
    reference = np.zeros((8, 8), dtype=complex)
    for column in range(8):
        block = u1 if column >> control & 1 else u0
        local_column = sum(((column >> q & 1) << j for j, q in enumerate(targets)))
        for local_row in range(4):
            row = column & 1 << control
            row |= sum(((local_row >> j & 1) << q for j, q in enumerate(targets)))
            reference[row, column] = block[local_row, local_column]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit, _, _ = _demultiplex(u0, u1, _ctrl_index=control)
        one = OneQubitEulerDecomposer()
        synthesized = qs_decomposition(reference, decomposer_1q=lambda matrix: one(matrix))
    _qsc_r2_assert_circuit(circuit, reference)
    _qsc_r2_assert_circuit(synthesized, reference)

@pytest.mark.parametrize('block_count', [0, 1, 3])
def test_qsc_r2_apply_a2_preserves_interleaved_marked_unitaries_s3_13(block_count):
    circuit = QuantumCircuit(3)
    circuit.ry(0.37, 0)
    circuit.h(2)
    circuit.rz(-0.73, 1)
    for index in range(block_count):
        block = QuantumCircuit(2, name='qsd2q')
        block.append(UnitaryGate(_qsc_r2_unitary(4, 1000 + index)), [0, 1])
        circuit.append(block.to_gate(), [0, 1])
        circuit.ry(0.29 + 0.11 * index, 2)
    circuit.cx(2, 0)
    reference = Operator(circuit).data
    optimized = _apply_a2(circuit)
    assert optimized.num_qubits == 3
    _qsc_r2_assert_circuit(optimized, reference)
