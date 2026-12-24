# === Segment 0 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _EPS, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition
pytestmark = pytest.mark.filterwarnings('ignore:.*qs_decomposition.*:DeprecationWarning')
ATOL = 2e-09

def _random_unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r)
    return q * (phases / np.abs(phases))[None, :]

def _assert_unitary(matrix, atol=ATOL):
    identity = np.eye(matrix.shape[0], dtype=complex)
    np.testing.assert_allclose(matrix.conj().T @ matrix, identity, atol=atol, rtol=0)
    np.testing.assert_allclose(matrix @ matrix.conj().T, identity, atol=atol, rtol=0)

def _assert_implements(circuit, expected, atol=ATOL):
    assert circuit.num_qubits == expected.shape[0].bit_length() - 1
    assert circuit.num_clbits == 0
    actual = Operator(circuit).data
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
    _assert_unitary(actual, atol)

def _matrix_circuit(matrix, name=None):
    circuit = QuantumCircuit(matrix.shape[0].bit_length() - 1, name=name)
    circuit.append(UnitaryGate(matrix), list(range(circuit.num_qubits)))
    return circuit

def _flat_circuit(circuit):
    return circuit.decompose(reps=8)

def _cx_count(circuit):
    return _flat_circuit(circuit).count_ops().get('cx', 0)

def _block_diag(a, b):
    zero = np.zeros_like(a)
    return np.block([[a, zero], [zero, b]])

def _multiplexer_matrix(um0, um1, control):
    """Independent oracle using little-endian computational-basis indices."""
    dim = 2 * um0.shape[0]
    result = np.zeros((dim, dim), dtype=complex)
    for bit, block in enumerate((um0, um1)):
        indices = [i for i in range(dim) if i >> control & 1 == bit]
        result[np.ix_(indices, indices)] = block
    return result

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_identity_is_an_empty_exact_circuit_s0_1(nqubits):
    matrix = np.eye(2 ** nqubits, dtype=complex)
    circuit = qs_decomposition(matrix)
    _assert_implements(circuit, matrix)
    assert len(circuit.data) == 0
    assert float(circuit.global_phase) == pytest.approx(0, abs=1e-14)

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_dense_complex_unitary_preserves_global_phase_and_input_s0_2(nqubits):
    matrix = np.exp(0.371j) * _random_unitary(2 ** nqubits)
    original = matrix.copy()
    circuit = qs_decomposition(matrix)
    _assert_implements(circuit, matrix)
    np.testing.assert_array_equal(matrix, original)
    flat = _flat_circuit(circuit)
    _assert_implements(flat, matrix)
    assert all((item.operation.num_qubits <= 2 for item in flat.data))
    assert all((item.operation.num_clbits == 0 for item in flat.data))
    cx_count = flat.count_ops().get('cx', 0)
    if nqubits == 1:
        assert cx_count == 0
    elif nqubits == 2:
        assert cx_count == 3
    else:
        assert 0 < cx_count <= 24

@pytest.mark.parametrize('representation', ['list', 'tuple', 'fortran', 'strided'])
def test_qs_accepts_array_like_and_noncontiguous_inputs_s0_3(representation):
    expected = _random_unitary(4)
    if representation == 'list':
        supplied = expected.tolist()
    elif representation == 'tuple':
        supplied = tuple((tuple(row) for row in expected))
    elif representation == 'fortran':
        supplied = np.asfortranarray(expected)
        assert supplied.flags.f_contiguous
    else:
        storage = np.zeros((8, 8), dtype=complex)
        storage[::2, ::2] = expected
        supplied = storage[::2, ::2]
        assert not supplied.flags.c_contiguous
    _assert_implements(qs_decomposition(supplied), expected)
    np.testing.assert_array_equal(np.asarray(supplied), expected)

def test_qs_accepts_real_array_like_input_s0_4():
    expected = np.array([[0, 1], [1, 0]], dtype=complex)
    _assert_implements(qs_decomposition([[0.0, 1.0], [1.0, 0.0]]), expected)

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_supported_decomposer_instances_s0_5(nqubits):
    matrix = _random_unitary(2 ** nqubits)
    circuit = qs_decomposition(matrix, decomposer_1q=OneQubitEulerDecomposer('ZYZ'), decomposer_2q=TwoQubitBasisDecomposer(CXGate(), euler_basis='ZYZ'))
    _assert_implements(circuit, matrix)
    if nqubits == 1:
        assert set(circuit.count_ops()) <= {'rz', 'ry'}
        assert len(circuit.data) > 0
    elif nqubits == 2:
        assert set(circuit.count_ops()) <= {'rz', 'ry', 'cx'}
        assert circuit.count_ops().get('cx', 0) == 3
    else:
        assert 0 < _cx_count(circuit) <= 24

def test_qs_optimization_flags_warn_and_reduce_entangling_cost_s0_6():
    matrix = _random_unitary(8)
    counts = {}
    for opt_a1 in (False, True):
        for opt_a2 in (False, True):
            with pytest.warns(DeprecationWarning) as captured:
                circuit = qs_decomposition(matrix, opt_a1=opt_a1, opt_a2=opt_a2)
            messages = [str(item.message) for item in captured]
            assert any(('opt_a1' in message for message in messages))
            assert any(('opt_a2' in message for message in messages))
            _assert_implements(circuit, matrix)
            counts[opt_a1, opt_a2] = _cx_count(circuit)
    assert 0 < counts[False, False] <= 24
    assert counts[True, False] <= counts[False, False]
    assert counts[False, True] <= counts[False, False]
    assert counts[True, True] <= min(counts[True, False], counts[False, True])
    assert counts[True, True] < counts[False, False]

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_qs_python_identity_shortcut_does_not_call_decomposers_s0_7(nqubits):
    calls = []

    def forbidden_decomposer(matrix):
        calls.append(matrix.copy())
        raise AssertionError('Identity synthesis must not invoke a decomposer')
    with pytest.warns(DeprecationWarning) as captured:
        circuit = qs_decomposition(np.eye(2 ** nqubits), decomposer_1q=forbidden_decomposer, decomposer_2q=forbidden_decomposer)
    messages = [str(item.message) for item in captured]
    assert len(messages) == 2
    assert any(('OneQubitEulerDecomposer' in message for message in messages))
    assert any(('TwoQubitBasisDecomposer' in message for message in messages))
    assert calls == []
    assert len(circuit.data) == 0
    _assert_implements(circuit, np.eye(2 ** nqubits))

@pytest.mark.parametrize('dim,argument,expected_calls', [(2, 'decomposer_1q', 1), (2, 'decomposer_2q', 0), (4, 'decomposer_1q', 0), (4, 'decomposer_2q', 1)])
def test_qs_python_small_dimension_dispatch_and_projection_s0_8(dim, argument, expected_calls):
    expected = _random_unitary(dim)
    supplied = expected @ np.diag([0.7, 1.2, 0.9, 1.4]) if dim == 4 else expected.copy()
    original = supplied.copy()
    calls = []

    def recording_decomposer(matrix):
        calls.append(matrix.copy())
        return _matrix_circuit(matrix)
    with pytest.warns(DeprecationWarning, match=argument):
        circuit = qs_decomposition(supplied, **{argument: recording_decomposer})
    _assert_implements(circuit, expected)
    np.testing.assert_array_equal(supplied, original)
    assert len(calls) == expected_calls
    for received in calls:
        np.testing.assert_allclose(received, expected, atol=1e-12, rtol=0)
        _assert_unitary(received)

@pytest.mark.parametrize('opt_a2,depth,deferred', [(True, 1, True), (True, 0, False), (False, 1, False), (None, 1, False)])
def test_qs_python_two_qubit_deferred_synthesis_s0_9(opt_a2, depth, deferred):
    matrix = _random_unitary(4)

    def unused_decomposer(_):
        raise AssertionError('The two-qubit branch must not use this callback')
    circuit = qs_decomposition(matrix, opt_a2=opt_a2, decomposer_1q=unused_decomposer, _depth=depth)
    _assert_implements(circuit, matrix)
    if deferred:
        assert circuit.name == 'qsd2q'
        assert len(circuit.data) == 1
        assert circuit.data[0].operation.name == 'unitary'
        np.testing.assert_allclose(Operator(circuit.data[0].operation).data, matrix, atol=1e-12, rtol=0)
    else:
        assert circuit.name != 'qsd2q'
        assert _cx_count(circuit) == 3

@pytest.mark.parametrize('opt_a1', [False, True])
@pytest.mark.parametrize('opt_a2', [None, False, True])
def test_qs_python_general_recursive_branch_s0_10(opt_a1, opt_a2):
    matrix = np.exp(-0.217j) * _random_unitary(8)
    original = matrix.copy()
    circuit = qs_decomposition(matrix, opt_a1=opt_a1, opt_a2=opt_a2, decomposer_1q=_matrix_circuit)
    _assert_implements(circuit, matrix)
    np.testing.assert_array_equal(matrix, original)
    flat = _flat_circuit(circuit)
    assert all((item.operation.num_qubits <= 2 for item in flat.data))
    assert 0 < flat.count_ops().get('cx', 0) <= 24

@pytest.mark.parametrize('control', [0, 1, 2])
@pytest.mark.parametrize('opt_a2', [None, False])
@pytest.mark.parametrize('python_fallback', [False, True])
def test_qs_detects_multiplexers_on_each_control_s0_11(control, opt_a2, python_fallback):
    um0 = _random_unitary(4)
    um1 = np.exp(0.29j) * _random_unitary(4, seed=43)
    matrix = _multiplexer_matrix(um0, um1, control)
    kwargs = {'decomposer_1q': _matrix_circuit} if python_fallback else {}
    circuit = qs_decomposition(matrix, opt_a2=opt_a2, **kwargs)
    _assert_implements(circuit, matrix)
    assert 0 < _cx_count(circuit) <= 10
    if python_fallback:
        assert len(circuit.data) == 3
        remaining = [q for q in range(3) if q != control]
        layouts = [[circuit.find_bit(q).index for q in item.qubits] for item in circuit.data]
        assert layouts == [remaining, [control] + remaining, remaining]

def test_qs_propagates_callback_failure_s0_12():
    matrix = _random_unitary(2)
    calls = []

    def failing_decomposer(received):
        calls.append(received.copy())
        raise ValueError('deliberate decomposer failure')
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        with pytest.raises(ValueError, match='deliberate decomposer failure'):
            qs_decomposition(matrix, decomposer_1q=failing_decomposer)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], matrix)

@pytest.mark.parametrize('matrix', [[['not-a-number', 0], [0, 1]], [[object(), 0], [0, 1]]], ids=['nonnumeric-string', 'nonconvertible-object'])
def test_qs_rejects_non_numeric_entries_s0_13(matrix):
    with pytest.raises((TypeError, ValueError)):
        qs_decomposition(matrix)

@pytest.mark.parametrize('dim,argument', [(2, 'decomposer_1q'), (4, 'decomposer_2q')])
def test_qs_rejects_noncallable_decomposer_s0_14(dim, argument):
    with pytest.raises(TypeError, match='not callable'):
        qs_decomposition(_random_unitary(dim), **{argument: object()})

@pytest.mark.parametrize('dim,kind', [(2, 'dense'), (4, 'dense'), (8, 'dense'), (4, 'identity'), (4, 'diagonal'), (4, 'antidiagonal')])
def test_block_zxz_unitary_factors_and_reconstruction_s0_15(dim, kind):
    half = dim // 2
    if kind == 'dense':
        matrix = _random_unitary(dim)
    elif kind == 'identity':
        matrix = np.eye(dim, dtype=complex)
    else:
        a, b = (_random_unitary(half), _random_unitary(half, seed=43))
        zero = np.zeros_like(a)
        matrix = _block_diag(a, b) if kind == 'diagonal' else np.block([[zero, a], [b, zero]])
    original = matrix.copy()
    a1, a2, b, c = _block_zxz_decomp(matrix)
    for factor in (a1, a2, b, c):
        assert factor.shape == (half, half)
        _assert_unitary(factor)
    identity = np.eye(half, dtype=complex)
    hadamard = np.kron(np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2), identity)
    reconstructed = _block_diag(a1, a2) @ hadamard @ _block_diag(identity, b) @ hadamard @ _block_diag(identity, c)
    np.testing.assert_allclose(reconstructed, matrix, atol=ATOL, rtol=0)
    np.testing.assert_array_equal(matrix, original)

@pytest.mark.parametrize('dim', [2, 4, 8])
def test_closest_unitary_polar_factor_and_optimal_distance_s0_16(dim):
    left, right = (_random_unitary(dim), _random_unitary(dim, seed=43))
    singular_values = np.linspace(0.3, 1.8, dim)
    matrix = left @ np.diag(singular_values) @ right.conj().T
    original = matrix.copy()
    projected = _closest_unitary(matrix)
    _assert_unitary(projected, atol=1e-12)
    np.testing.assert_allclose(projected, left @ right.conj().T, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(matrix, original)
    np.testing.assert_allclose(_closest_unitary(projected), projected, atol=1e-12, rtol=0)
    assert np.linalg.norm(matrix - projected, 'fro') ** 2 == pytest.approx(np.sum((singular_values - 1) ** 2), abs=1e-12)
    positive = projected.conj().T @ matrix
    np.testing.assert_allclose(positive, positive.conj().T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.eigvalsh(positive), singular_values, atol=1e-12, rtol=0)

@pytest.mark.parametrize('singular_values', [np.zeros(4), np.array([0.0, 0.4, 1.6, 2.0])])
def test_closest_unitary_rank_deficient_projection_s0_17(singular_values):
    matrix = _random_unitary(4) @ np.diag(singular_values) @ _random_unitary(4, seed=43).conj().T
    projected = _closest_unitary(matrix)
    _assert_unitary(projected, atol=1e-12)
    assert np.linalg.norm(matrix - projected, 'fro') ** 2 == pytest.approx(np.sum((singular_values - 1) ** 2), abs=1e-12)

@pytest.mark.parametrize('matrix', [np.ones(3), np.array([[np.nan, 0], [0, 1]]), np.array([[np.inf, 0], [0, 1]])], ids=['one-dimensional', 'nan', 'infinity'])
def test_closest_unitary_rejects_invalid_svd_inputs_s0_18(matrix):
    with pytest.raises(ValueError):
        _closest_unitary(matrix)

@pytest.mark.parametrize('block_dim,control', [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, None)])
@pytest.mark.parametrize('hermitian_product', [False, True])
def test_demultiplex_eigensolver_branches_and_layout_s0_19(block_dim, control, hermitian_product):
    um1 = _random_unitary(block_dim, seed=43)
    if hermitian_product:
        eigenvectors = _random_unitary(block_dim)
        reflection = eigenvectors @ np.diag([-1, 1] * (block_dim // 2)) @ eigenvectors.conj().T
        um0 = reflection @ um1
    else:
        um0 = _random_unitary(block_dim)
    product = um0 @ um1.conj().T
    assert bool(np.allclose(product, product.conj().T)) == hermitian_product
    original0, original1 = (um0.copy(), um1.copy())
    circuit, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='all', _ctrl_index=control)
    _assert_unitary(vmat)
    _assert_unitary(wmat)
    dmat = vmat.conj().T @ um0 @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), atol=ATOL, rtol=0)
    np.testing.assert_allclose(np.abs(np.diag(dmat)), np.ones(block_dim), atol=ATOL, rtol=0)
    np.testing.assert_allclose(vmat @ dmat @ wmat, um0, atol=ATOL, rtol=0)
    np.testing.assert_allclose(vmat @ dmat.conj() @ wmat, um1, atol=ATOL, rtol=0)
    actual_control = block_dim.bit_length() - 1 if control is None else control
    _assert_implements(circuit, _multiplexer_matrix(um0, um1, actual_control))
    np.testing.assert_array_equal(um0, original0)
    np.testing.assert_array_equal(um1, original1)

@pytest.mark.parametrize('vw_type', ['only_w', 'only_v'])
@pytest.mark.parametrize('opt_a1', [False, True])
def test_demultiplex_partial_factors_and_omitted_cnot_s0_20(vw_type, opt_a1):
    um0, um1 = (_random_unitary(4), _random_unitary(4, seed=43))
    control = 1
    circuit, vmat, wmat = _demultiplex(um0, um1, opt_a1=opt_a1, opt_a2=False, _vw_type=vw_type, _ctrl_index=control)
    _assert_unitary(vmat)
    _assert_unitary(wmat)
    dmat = vmat.conj().T @ um0 @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), atol=ATOL, rtol=0)
    rotation = _multiplexer_matrix(dmat, dmat.conj(), control)
    embedded_v = _multiplexer_matrix(vmat, vmat, control)
    embedded_w = _multiplexer_matrix(wmat, wmat, control)
    final_cx = QuantumCircuit(3)
    final_cx.cx(2, control)
    cx_matrix = Operator(final_cx).data
    if vw_type == 'only_w':
        expected = rotation @ embedded_w
        if opt_a1:
            expected = cx_matrix @ expected
    else:
        expected = embedded_v @ rotation
        if opt_a1:
            expected = expected @ cx_matrix
    _assert_implements(circuit, expected)
    assert len(circuit.data) == 2

def test_demultiplex_rejects_incompatible_dimensions_s0_21():
    with pytest.raises(ValueError):
        _demultiplex(np.eye(2), np.eye(4))

@pytest.mark.parametrize('nqubits', [2, 3])
@pytest.mark.parametrize('kind', ['generic', 'zero', 'constant', 'below', 'boundary', 'above'])
def test_get_ucrz_analytic_operator_threshold_and_gray_code_s0_22(nqubits, kind):
    size = 2 ** (nqubits - 1)
    constants = {'zero': 0.0, 'constant': 0.42, 'below': _EPS / 4, 'boundary': _EPS, 'above': 2 * _EPS}
    original = np.array([0.31, -0.72, 1.27, -1.91])[:size] if kind == 'generic' else np.full(size, constants[kind])
    transformed = np.array([sum(((-1) ** (j & (i ^ i >> 1)).bit_count() * original[j] for j in range(size))) / size for i in range(size)])
    ideal = np.diag(np.column_stack((np.exp(-0.5j * original), np.exp(0.5j * original))).ravel())
    final_cx = QuantumCircuit(nqubits)
    final_cx.cx(nqubits - 1, 0)
    final_cx_matrix = Operator(final_cx).data
    for full in (False, True):
        angles = original.copy()
        circuit = _get_ucrz(nqubits, angles, _vw_type='all' if full else None)
        np.testing.assert_allclose(angles, transformed, atol=1e-15, rtol=0)
        expected = ideal if full else final_cx_matrix @ ideal
        _assert_implements(circuit, expected, atol=1e-10)
        expected_angles = transformed[np.abs(transformed) > _EPS]
        actual_angles = [float(item.operation.params[0]) for item in circuit.data if item.operation.name == 'rz']
        np.testing.assert_allclose(actual_angles, expected_angles, atol=1e-15, rtol=0)
        assert circuit.count_ops().get('rz', 0) == len(expected_angles)
        assert circuit.count_ops().get('cx', 0) == size - 1 + int(full)
        assert set(circuit.count_ops()) <= {'rz', 'cx'}
        expected_pairs = [((k & -k).bit_length(), 0) for k in range(1, size)]
        if full:
            expected_pairs.append((nqubits - 1, 0))
        actual_pairs = [tuple((circuit.find_bit(q).index for q in item.qubits)) for item in circuit.data if item.operation.name == 'cx']
        assert actual_pairs == expected_pairs

def test_apply_a2_without_deferred_blocks_s0_23():
    circuit = QuantumCircuit(3)
    circuit.global_phase = 0.173
    circuit.h(0)
    circuit.ry(0.31, 1)
    circuit.cx(0, 2)
    circuit.rz(-0.29, 2)
    expected = Operator(circuit).data.copy()
    optimized = _apply_a2(circuit)
    _assert_implements(optimized, expected)
    assert set(optimized.count_ops()) <= {'u', 'cx'}
    assert optimized.count_ops().get('cx', 0) == 1

@pytest.mark.parametrize('block_count', [2, 3])
def test_apply_a2_absorbs_diagonals_between_deferred_blocks_s0_24(block_count):
    circuit = QuantumCircuit(3)
    circuit.global_phase = -0.193
    for index in range(block_count):
        block = _matrix_circuit(_random_unitary(4, seed=42 + index), name='qsd2q')
        circuit.append(block.to_gate(), [0, 1])
        if index < block_count - 1:
            circuit.rz(0.23 * (index + 1), 0)
            circuit.h(2)
            circuit.cx(1, 2)
    expected = Operator(circuit).data.copy()
    optimized = _apply_a2(circuit)
    _assert_implements(optimized, expected)
    assert optimized.count_ops().get('qsd2q', 0) == 0
    flat = _flat_circuit(optimized)
    _assert_implements(flat, expected)
    assert all((item.operation.num_qubits <= 2 for item in flat.data))
    bound = 2 * (block_count - 1) + 3 + (block_count - 1)
    assert 0 < flat.count_ops().get('cx', 0) <= bound
    assert flat.count_ops().get('cx', 0) < 3 * block_count + block_count - 1

@pytest.mark.parametrize('nqubits', [1, 2, 3])
def test_extract_multiplex_blocks_matches_independent_indexing_s0_25(nqubits):
    dim = 2 ** nqubits
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    original = matrix.copy()
    for k in range(nqubits):
        blocks = _extract_multiplex_blocks(matrix, k)
        bit = nqubits - 1 - k
        zeros = [i for i in range(dim) if i >> bit & 1 == 0]
        ones = [i for i in range(dim) if i >> bit & 1 == 1]
        index_pairs = [(zeros, zeros), (ones, ones), (zeros, ones), (ones, zeros)]
        reconstructed = np.zeros_like(matrix)
        assert len(blocks) == 4
        for block, (rows, columns) in zip(blocks, index_pairs):
            expected = matrix[np.ix_(rows, columns)]
            np.testing.assert_array_equal(block, expected)
            reconstructed[np.ix_(rows, columns)] = block
        np.testing.assert_array_equal(reconstructed, matrix)
    np.testing.assert_array_equal(matrix, original)

@pytest.mark.parametrize('matrix', [np.eye(6), np.ones((4, 3))])
def test_extract_multiplex_blocks_rejects_incompatible_shape_s0_26(matrix):
    with pytest.raises(ValueError):
        _extract_multiplex_blocks(matrix, 0)

@pytest.mark.parametrize('left,right,atol,expected', [(0.0, 0.0, 1e-12, True), (5e-13, -5e-13j, 1e-12, True), (1e-12, -1e-12j, 1e-12, True), (1.01e-12, 0.0, 1e-12, False), (0.0, 1.01e-12j, 1e-12, False), (1e-08, -1e-08j, 1e-07, True), (1e-08, 0.0, 1e-09, False), (0.0, 0.0, 0.0, True), (0.0, 1e-16, 0.0, False), (np.nan, 0.0, 1e-12, False), (0.0, np.inf, 1e-12, False)])
def test_off_diagonals_zero_tolerance_and_both_operands_s0_27(left, right, atol, expected):
    um01 = np.zeros((4, 4), dtype=complex)
    um10 = np.zeros((4, 4), dtype=complex)
    um01[1, 3] = left
    um10[2, 0] = right
    assert bool(_off_diagonals_are_zero(um01, um10, atol=atol)) == expected

def test_off_diagonals_zero_default_tolerance_s0_28():
    zero = np.zeros((2, 2), dtype=complex)
    boundary = zero.copy()
    boundary[0, 1] = 1e-12
    outside = zero.copy()
    outside[1, 0] = 2e-12j
    assert _off_diagonals_are_zero(boundary, zero)
    assert not _off_diagonals_are_zero(outside, zero)
    assert not _off_diagonals_are_zero(zero, outside)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def test_qsc_r1_closest_unitary_complex_polar_oracle_and_invalid_dimension_s1_1():
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    left, _singular_values, right_dagger = scipy.linalg.svd(mat)
    reference = left @ right_dagger
    result = _closest_unitary(mat)
    np.testing.assert_allclose(result, reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result.conj().T @ result, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(result.imag)) > 0.001
    assert not np.allclose(result, mat)
    with pytest.raises(ValueError):
        _closest_unitary(np.ones(3, dtype=complex))

def test_qsc_r1_extract_multiplex_blocks_matches_explicit_tensor_partial_slices_s1_2():
    values = np.arange(64, dtype=float).reshape(8, 8)
    umat = values + 1j * (values[::-1, ::-1] + 0.37)
    for k in (0, 1, 2):
        blocks = _extract_multiplex_blocks(umat, k)
        tensor = umat.reshape((2,) * 6)
        if k != 0:
            tensor = np.moveaxis(tensor, k, 0)
            tensor = np.moveaxis(tensor, k + 3, 3)
        reference = tensor.reshape(2, 4, 2, 4)
        np.testing.assert_allclose(blocks[0], reference[0, :, 0, :], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(blocks[1], reference[1, :, 1, :], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(blocks[2], reference[0, :, 1, :], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(blocks[3], reference[1, :, 0, :], rtol=1e-06, atol=1e-07)
    diagonal_block = np.zeros((4, 4), dtype=complex)
    diagonal_block[:2, :2] = np.array([[0.3 + 0.2j, -0.4 + 0.1j], [0.7 - 0.8j, 0.2 + 0.6j]])
    diagonal_block[2:, 2:] = np.array([[-0.1 + 0.5j, 0.9 - 0.3j], [0.4 + 0.7j, -0.6 - 0.2j]])
    extracted = _extract_multiplex_blocks(diagonal_block, 0)
    np.testing.assert_allclose(extracted[2], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(extracted[3], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonal_zero_contract_is_complex_and_atol_sensitive_s1_3():
    zero_upper = np.array([[0.0 + 0j, 1e-13j], [-2e-13, 0.0]], dtype=complex)
    zero_lower = np.array([[0.0, -1e-13j], [3e-13j, 0.0]], dtype=complex)
    assert _off_diagonals_are_zero(zero_upper, zero_lower)
    assert not _off_diagonals_are_zero(zero_upper, zero_lower, atol=1e-14)
    nonzero_upper = zero_upper.copy()
    nonzero_upper[0, 1] = 0.031 + 0.047j
    assert not _off_diagonals_are_zero(nonzero_upper, zero_lower)
    nonzero_lower = zero_lower.copy()
    nonzero_lower[1, 0] = -0.021 + 0.059j
    assert not _off_diagonals_are_zero(zero_upper, nonzero_lower)

def test_qsc_r1_block_zxz_decomposition_matches_svd_reference_and_unitarity_s1_4():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    umat = q * phases
    a1, a2, b, c = _block_zxz_decomp(umat)
    n = 4
    x = umat[:n, :n]
    y = umat[:n, n:]
    u21 = umat[n:, :n]
    u22 = umat[n:, n:]
    vx, sx, wx_dagger = scipy.linalg.svd(x)
    sx_matrix = vx @ np.diag(sx) @ vx.conj().T
    ux = vx @ wx_dagger
    vy, sy, wy_dagger = scipy.linalg.svd(y)
    sy_matrix = vy @ np.diag(sy) @ vy.conj().T
    uy = vy @ wy_dagger
    uy_dagger = uy.conj().T
    expected_c_dagger = 1j * uy_dagger @ ux
    expected_a1 = (sx_matrix + 1j * sy_matrix) @ ux
    expected_a2 = u21 + u22 @ (1j * (uy_dagger @ ux))
    expected_b = 2 * (expected_a1.conj().T @ x) - np.eye(n)
    expected_c = expected_c_dagger.conj().T
    np.testing.assert_allclose(a1, expected_a1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(a2, expected_a2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(b, expected_b, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(c, expected_c, rtol=1e-06, atol=1e-07)
    for matrix in (a1, a2, b, c):
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(matrix @ matrix.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(a1.imag)) > 0.001
    assert np.max(np.abs(a2.imag)) > 0.001
    assert np.max(np.abs(c.imag)) > 0.001

def test_qsc_r1_demultiplex_returns_factorization_for_hermitian_and_schur_paths_s1_5():
    rng = np.random.default_rng(42)
    z1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q1, r1 = np.linalg.qr(z1)
    p1 = np.diag(r1) / np.abs(np.diag(r1))
    unitary_one = q1 * p1
    hermitian_unitary = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)
    hermitian_um0 = hermitian_unitary @ unitary_one
    hermitian_um1 = unitary_one
    z2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q2, r2 = np.linalg.qr(z2)
    p2 = np.diag(r2) / np.abs(np.diag(r2))
    unitary_two = q2 * p2

    def check_factorization(um0, um1, *, opt_a1, vw_type, ctrl_index=None):
        kwargs = {'opt_a1': opt_a1, 'opt_a2': False, '_vw_type': vw_type}
        if ctrl_index is not None:
            kwargs['_ctrl_index'] = ctrl_index
        circuit, vmat, wmat = _demultiplex(um0, um1, **kwargs)
        result = Operator(circuit).data
        np.testing.assert_allclose(result.conj().T @ result, np.eye(8), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(4), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(4), rtol=1e-06, atol=1e-07)
        product = um0 @ um1.conj().T
        diagonalized = vmat.conj().T @ product @ vmat
        np.testing.assert_allclose(diagonalized, np.diag(np.diag(diagonalized)), rtol=1e-06, atol=1e-07)
        dmat = np.diag(np.emath.sqrt(np.diag(diagonalized)))
        np.testing.assert_allclose(vmat @ dmat @ wmat, um0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(vmat @ np.linalg.inv(dmat) @ wmat, um1, rtol=1e-06, atol=1e-07)
        return circuit
    all_circuit = check_factorization(hermitian_um0, hermitian_um1, opt_a1=False, vw_type='all')
    only_w_circuit = check_factorization(hermitian_um0, hermitian_um1, opt_a1=True, vw_type='only_w')
    only_v_circuit = check_factorization(hermitian_um0, hermitian_um1, opt_a1=True, vw_type='only_v', ctrl_index=1)
    for circuit in (all_circuit, only_w_circuit, only_v_circuit):
        assert circuit.num_qubits == 3
        assert len(circuit.data) > 0
    nonhermitian_um0 = unitary_two
    nonhermitian_um1 = unitary_one
    nonhermitian_product = nonhermitian_um0 @ nonhermitian_um1.conj().T
    assert not np.allclose(nonhermitian_product, nonhermitian_product.conj().T, rtol=1e-06, atol=1e-07)
    check_factorization(nonhermitian_um0, nonhermitian_um1, opt_a1=False, vw_type='all')

def test_qsc_r1_apply_a2_preserves_complex_three_qubit_circuit_action_s1_6():
    rng = np.random.default_rng(42)
    z1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q1, r1 = np.linalg.qr(z1)
    p1 = np.diag(r1) / np.abs(np.diag(r1))
    unitary_one = q1 * p1
    z2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q2, r2 = np.linalg.qr(z2)
    p2 = np.diag(r2) / np.abs(np.diag(r2))
    unitary_two = q2 * p2
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.rz(0.37, 1)
    circuit.append(UnitaryGate(unitary_one), [0, 1])
    circuit.append(UnitaryGate(unitary_two), [1, 2])
    circuit.cx(2, 0)
    circuit.rz(-0.73, 2)
    before = Operator(circuit).data
    optimized = _apply_a2(circuit)
    after = Operator(optimized).data
    assert optimized.num_qubits == 3
    np.testing.assert_allclose(after.conj().T @ after, np.eye(8), rtol=1e-06, atol=1e-07)
    overlap = abs(np.trace(before.conj().T @ after)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1, -1]).astype(complex)
    for pmat, qmat in ((np.kron(np.kron(pauli_x, pauli_y), pauli_z), np.kron(np.kron(pauli_y, pauli_z), pauli_x)), (np.kron(np.kron(pauli_z, identity), pauli_y), np.kron(np.kron(pauli_x, pauli_y), identity))):
        before_transfer = np.real(np.trace(before.conj().T @ pmat @ before @ qmat)) / 8
        after_transfer = np.real(np.trace(after.conj().T @ pmat @ after @ qmat)) / 8
        np.testing.assert_allclose(after_transfer, before_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_default_instances_and_identity_semantics_s1_7():
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q2, r2 = np.linalg.qr(z2)
    p2 = np.diag(r2) / np.abs(np.diag(r2))
    unitary_two = q2 * p2
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q4, r4 = np.linalg.qr(z4)
    p4 = np.diag(r4) / np.abs(np.diag(r4))
    unitary_four = q4 * p4
    identity_circuit = qs_decomposition(np.eye(2, dtype=complex))
    assert identity_circuit.num_qubits == 1
    assert len(identity_circuit.data) == 0
    np.testing.assert_allclose(Operator(identity_circuit).data, np.eye(2), rtol=1e-06, atol=1e-07)
    one_qubit_circuit = qs_decomposition(unitary_two, decomposer_1q=OneQubitEulerDecomposer())
    one_qubit_result = Operator(one_qubit_circuit).data
    one_overlap = abs(np.trace(unitary_two.conj().T @ one_qubit_result)) / 2
    np.testing.assert_allclose(one_overlap, 1.0, rtol=1e-06, atol=1e-07)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1, -1]).astype(complex)
    for pmat, qmat in ((pauli_x, pauli_y), (pauli_y, pauli_z), (pauli_z, pauli_x)):
        expected_transfer = np.real(np.trace(unitary_two.conj().T @ pmat @ unitary_two @ qmat)) / 2
        actual_transfer = np.real(np.trace(one_qubit_result.conj().T @ pmat @ one_qubit_result @ qmat)) / 2
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
    two_qubit_circuit = qs_decomposition(unitary_four, decomposer_2q=TwoQubitBasisDecomposer(CXGate()))
    two_qubit_result = Operator(two_qubit_circuit).data
    two_overlap = abs(np.trace(unitary_four.conj().T @ two_qubit_result)) / 4
    np.testing.assert_allclose(two_overlap, 1.0, rtol=1e-06, atol=1e-07)
    pmat = np.kron(pauli_x, pauli_y)
    qmat = np.kron(pauli_y, pauli_z)
    expected_transfer = np.real(np.trace(unitary_four.conj().T @ pmat @ unitary_four @ qmat)) / 4
    actual_transfer = np.real(np.trace(two_qubit_result.conj().T @ pmat @ two_qubit_result @ qmat)) / 4
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_custom_callable_contracts_and_depth_fallback_s1_8():
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q2, r2 = np.linalg.qr(z2)
    p2 = np.diag(r2) / np.abs(np.diag(r2))
    unitary_two = q2 * p2
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q4, r4 = np.linalg.qr(z4)
    p4 = np.diag(r4) / np.abs(np.diag(r4))
    unitary_four = q4 * p4
    seen_one_qubit = []

    def custom_one_qubit(mat):
        seen_one_qubit.append(np.array(mat, copy=True))
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(mat), [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        custom_one_circuit = qs_decomposition(unitary_two, decomposer_1q=custom_one_qubit)
    np.testing.assert_allclose(Operator(custom_one_circuit).data, unitary_two, rtol=1e-06, atol=1e-07)
    assert len(seen_one_qubit) == 1
    np.testing.assert_allclose(seen_one_qubit[0], unitary_two, rtol=1e-06, atol=1e-07)
    seen_two_qubit = []

    def custom_two_qubit(mat):
        seen_two_qubit.append(np.array(mat, copy=True))
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(mat), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        custom_two_circuit = qs_decomposition(unitary_four, decomposer_2q=custom_two_qubit)
    np.testing.assert_allclose(Operator(custom_two_circuit).data, unitary_four, rtol=1e-06, atol=1e-07)
    assert len(seen_two_qubit) == 1
    np.testing.assert_allclose(seen_two_qubit[0], unitary_four, rtol=1e-06, atol=1e-07)
    with pytest.warns(DeprecationWarning):
        depth_fallback = qs_decomposition(unitary_four, decomposer_1q=custom_one_qubit, opt_a2=True, _depth=1)
    np.testing.assert_allclose(Operator(depth_fallback).data, unitary_four, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_python_control_paths_and_complex_three_qubit_oracle_s1_9():
    rng = np.random.default_rng(42)
    phases_a = np.array([0.17, 0.37, 0.73, -0.41])
    phases_b = np.array([-0.29, 0.53, -0.67, 0.89])
    block_a = np.diag(np.exp(1j * phases_a))
    block_b = np.diag(np.exp(1j * phases_b))
    block_unitary = np.zeros((8, 8), dtype=complex)
    block_unitary[:4, :4] = block_a
    block_unitary[4:, 4:] = block_b

    def custom_one_qubit(mat):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(mat), [0])
        return circuit
    with pytest.warns(DeprecationWarning):
        block_circuit = qs_decomposition(block_unitary, decomposer_1q=custom_one_qubit, opt_a1=False, opt_a2=False)
    block_result = Operator(block_circuit).data
    np.testing.assert_allclose(block_result.conj().T @ block_result, np.eye(8), rtol=1e-06, atol=1e-07)
    block_overlap = abs(np.trace(block_unitary.conj().T @ block_result)) / 8
    np.testing.assert_allclose(block_overlap, 1.0, rtol=1e-06, atol=1e-07)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1, -1]).astype(complex)
    for pmat, qmat in ((np.kron(np.kron(pauli_x, pauli_y), pauli_z), np.kron(np.kron(pauli_y, pauli_z), pauli_x)), (np.kron(np.kron(pauli_z, pauli_x), pauli_y), np.kron(np.kron(pauli_y, pauli_x), pauli_z))):
        expected_transfer = np.real(np.trace(block_unitary.conj().T @ pmat @ block_unitary @ qmat)) / 8
        actual_transfer = np.real(np.trace(block_result.conj().T @ pmat @ block_result @ qmat)) / 8
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    generic_three_qubit_unitary = q * phases
    with pytest.warns(DeprecationWarning):
        generic_circuit = qs_decomposition(generic_three_qubit_unitary, decomposer_1q=custom_one_qubit, opt_a1=True, opt_a2=True)
    generic_result = Operator(generic_circuit).data
    np.testing.assert_allclose(generic_result.conj().T @ generic_result, np.eye(8), rtol=1e-06, atol=1e-07)
    generic_overlap = abs(np.trace(generic_three_qubit_unitary.conj().T @ generic_result)) / 8
    np.testing.assert_allclose(generic_overlap, 1.0, rtol=1e-06, atol=1e-07)
    expected_transfer = np.real(np.trace(generic_three_qubit_unitary.conj().T @ np.kron(np.kron(pauli_x, pauli_y), pauli_z) @ generic_three_qubit_unitary @ np.kron(np.kron(pauli_y, pauli_z), pauli_x))) / 8
    actual_transfer = np.real(np.trace(generic_result.conj().T @ np.kron(np.kron(pauli_x, pauli_y), pauli_z) @ generic_result @ np.kron(np.kron(pauli_y, pauli_z), pauli_x))) / 8
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _get_ucrz, qs_decomposition

def test_qsc_r1_get_ucrz_exact_phase_and_cnot_semantics_s2_1():
    angle_a = 0.37
    angle_b = -0.73

    def rz(theta):
        return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(complex)
    cnot_control_q1_target_q0 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    reference_with_final_cx = np.zeros((4, 4), dtype=complex)
    reference_with_final_cx[:2, :2] = rz(angle_a)
    reference_with_final_cx[2:, 2:] = rz(angle_b)
    reference_without_final_cx = cnot_control_q1_target_q0 @ reference_with_final_cx
    cases = []
    for mode in (None, 'only_w', 'only_v'):
        kwargs = {} if mode is None else {'_vw_type': mode}
        circuit = _get_ucrz(2, np.array([angle_a, angle_b]), **kwargs)
        cases.append((circuit, reference_without_final_cx))
    all_circuit = _get_ucrz(2, np.array([angle_a, angle_b]), _vw_type='all')
    cases.append((all_circuit, reference_with_final_cx))
    no_rotation = _get_ucrz(2, np.array([0.0, 0.0]))
    cases.append((no_rotation, cnot_control_q1_target_q0))
    all_no_rotation = _get_ucrz(2, np.array([0.0, 0.0]), _vw_type='all')
    cases.append((all_no_rotation, np.eye(4, dtype=complex)))
    three_qubit_angles = np.array([0.37, -0.73, 0.19, 0.61])
    reference_three = np.diag(np.exp(-0.5j * np.column_stack((three_qubit_angles, -three_qubit_angles)).ravel()))
    three_qubit_circuit = _get_ucrz(3, three_qubit_angles, _vw_type='all')
    cases.append((three_qubit_circuit, reference_three))
    single_qubit_paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for circuit, reference in cases:
        result = Operator(circuit).data
        dimension = reference.shape[0]
        assert result.shape == reference.shape
        assert 2 ** circuit.num_qubits == dimension
        np.testing.assert_allclose(result.conj().T @ result, np.eye(dimension), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ result)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
        paulis = [np.ones((1, 1), dtype=complex)]
        for _ in range(circuit.num_qubits):
            paulis = [np.kron(left, right) for left in paulis for right in single_qubit_paulis]
        paulis = np.asarray(paulis)
        expected_transfer = np.einsum('aij,bji->ab', reference.conj().T @ paulis @ reference, paulis).real / dimension
        actual_transfer = np.einsum('aij,bji->ab', result.conj().T @ paulis @ result, paulis).real / dimension
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_default_instances_and_identity_semantics_s2_2():
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q2, r2 = np.linalg.qr(z2)
    p2 = np.diag(r2) / np.abs(np.diag(r2))
    unitary_two = q2 * p2
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q4, r4 = np.linalg.qr(z4)
    p4 = np.diag(r4) / np.abs(np.diag(r4))
    unitary_four = q4 * p4
    identity_circuit = qs_decomposition(np.eye(2, dtype=complex))
    assert identity_circuit.num_qubits == 1
    assert len(identity_circuit.data) == 0
    one_qubit_circuit = qs_decomposition(unitary_two, decomposer_1q=OneQubitEulerDecomposer())
    two_qubit_circuit = qs_decomposition(unitary_four, decomposer_2q=TwoQubitBasisDecomposer(CXGate()))
    single_qubit_paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for circuit, reference in ((identity_circuit, np.eye(2, dtype=complex)), (one_qubit_circuit, unitary_two), (two_qubit_circuit, unitary_four)):
        result = Operator(circuit).data
        dimension = reference.shape[0]
        assert result.shape == reference.shape
        assert 2 ** circuit.num_qubits == dimension
        np.testing.assert_allclose(result.conj().T @ result, np.eye(dimension), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ result)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
        paulis = [np.ones((1, 1), dtype=complex)]
        for _ in range(circuit.num_qubits):
            paulis = [np.kron(left, right) for left in paulis for right in single_qubit_paulis]
        paulis = np.asarray(paulis)
        expected_transfer = np.einsum('aij,bji->ab', reference.conj().T @ paulis @ reference, paulis).real / dimension
        actual_transfer = np.einsum('aij,bji->ab', result.conj().T @ paulis @ result, paulis).real / dimension
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_custom_callable_contracts_and_depth_fallback_s2_3():
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q2, r2 = np.linalg.qr(z2)
    p2 = np.diag(r2) / np.abs(np.diag(r2))
    unitary_two = q2 * p2
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q4, r4 = np.linalg.qr(z4)
    p4 = np.diag(r4) / np.abs(np.diag(r4))
    unitary_four = q4 * p4
    seen_one_qubit = []

    def custom_one_qubit(mat):
        seen_one_qubit.append(np.array(mat, copy=True))
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(mat), [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        custom_one_circuit = qs_decomposition(unitary_two, decomposer_1q=custom_one_qubit)
    assert len(seen_one_qubit) == 1
    np.testing.assert_allclose(seen_one_qubit[0], unitary_two, rtol=1e-06, atol=1e-07)
    seen_two_qubit = []

    def custom_two_qubit(mat):
        seen_two_qubit.append(np.array(mat, copy=True))
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(mat), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        custom_two_circuit = qs_decomposition(unitary_four, decomposer_2q=custom_two_qubit)
    assert len(seen_two_qubit) == 1
    np.testing.assert_allclose(seen_two_qubit[0], unitary_four, rtol=1e-06, atol=1e-07)
    with pytest.warns(DeprecationWarning):
        depth_fallback = qs_decomposition(unitary_four, decomposer_1q=custom_one_qubit, opt_a2=True, _depth=1)
    single_qubit_paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for circuit, reference in ((custom_one_circuit, unitary_two), (custom_two_circuit, unitary_four), (depth_fallback, unitary_four)):
        result = Operator(circuit).data
        dimension = reference.shape[0]
        assert result.shape == reference.shape
        assert 2 ** circuit.num_qubits == dimension
        np.testing.assert_allclose(result.conj().T @ result, np.eye(dimension), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ result)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
        paulis = [np.ones((1, 1), dtype=complex)]
        for _ in range(circuit.num_qubits):
            paulis = [np.kron(left, right) for left in paulis for right in single_qubit_paulis]
        paulis = np.asarray(paulis)
        expected_transfer = np.einsum('aij,bji->ab', reference.conj().T @ paulis @ reference, paulis).real / dimension
        actual_transfer = np.einsum('aij,bji->ab', result.conj().T @ paulis @ result, paulis).real / dimension
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
