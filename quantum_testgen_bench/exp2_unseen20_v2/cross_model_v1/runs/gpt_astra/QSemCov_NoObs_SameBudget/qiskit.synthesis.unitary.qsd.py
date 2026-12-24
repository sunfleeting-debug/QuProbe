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
from itertools import product
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import Operator, QuantumCircuit, UnitaryGate, _apply_a2

@pytest.mark.parametrize('as_gate', [False, True], ids=['instruction', 'gate'])
def test_qsc_noobs_r2_apply_a2_single_block_renames_and_resynthesizes_s1_1(as_gate):
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    diagonal = np.diag(r)
    unitary = q * (diagonal / np.abs(diagonal))
    swap = np.eye(4)[[0, 2, 1, 3]]
    assert np.linalg.norm(unitary.imag) > 0.1
    assert np.linalg.norm(unitary - swap @ unitary @ swap) > 0.1
    block = QuantumCircuit(2, name='qsd2q')
    block.append(UnitaryGate(unitary), [0, 1])
    marked = QuantumCircuit(2)
    marked.append(block.to_gate() if as_gate else block.to_instruction(), [0, 1])
    result = _apply_a2(marked)
    assert result.num_qubits == 2
    assert result.num_clbits == 0
    assert len(result.data) == 1
    instruction = result.data[0]
    assert instruction.operation.num_qubits == 2
    assert instruction.operation.num_clbits == 0
    assert instruction.clbits == ()
    assert tuple((result.find_bit(bit).index for bit in instruction.qubits)) == (0, 1)
    retained_matrix = Operator(result).data.copy()
    resynthesized = _apply_a2(result)
    direct = QuantumCircuit(2)
    direct.append(UnitaryGate(unitary), [0, 1])
    directly_synthesized = _apply_a2(direct)
    for circuit in (resynthesized, directly_synthesized):
        assert circuit.num_qubits == 2
        assert circuit.num_clbits == 0
    assert set(directly_synthesized.count_ops()) <= {'u', 'cx'}
    assert 1 <= directly_synthesized.count_ops().get('cx', 0) <= 3
    single_paulis = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
    paulis = np.array([np.kron(left, right) for left, right in product(single_paulis, repeat=2)])
    expected_transfer = np.einsum('pij,qji->pq', unitary.conj().T @ paulis @ unitary, paulis).real / 4
    for actual in (retained_matrix, Operator(resynthesized).data, Operator(directly_synthesized).data):
        np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.trace(unitary.conj().T @ actual)) / 4, 1.0, rtol=1e-06, atol=1e-07)
        actual_transfer = np.einsum('pij,qji->pq', actual.conj().T @ paulis @ actual, paulis).real / 4
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('qargs', [(0, 2), (2, 0)], ids=['nonadjacent', 'reversed'])
def test_qsc_noobs_r2_apply_a2_single_nested_block_preserves_layout_and_action_s1_2(qargs):
    rng = np.random.default_rng(73)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    diagonal = np.diag(r)
    unitary = q * (diagonal / np.abs(diagonal))
    block = QuantumCircuit(2, name='qsd2q')
    block.append(UnitaryGate(unitary), [0, 1])
    body = QuantumCircuit(3, name='phase_rich_wrapper')
    body.h(1)
    body.ry(0.37, 0)
    body.rz(0.73, 2)
    body.cx(1, 2)
    body.append(block.to_instruction(), qargs)
    body.rz(-0.41, qargs[0])
    body.cx(0, 1)
    body.rx(0.29, 2)
    circuit = QuantumCircuit(3)
    circuit.append(body.to_instruction(), [0, 1, 2])
    result = _apply_a2(circuit)
    assert result.num_qubits == 3
    assert result.num_clbits == 0
    assert result.count_ops().get('cx', 0) == 2
    retained = [instruction for instruction in result.data if instruction.operation.name not in {'u', 'cx'}]
    assert len(retained) == 1
    assert retained[0].operation.num_qubits == 2
    assert retained[0].operation.num_clbits == 0
    assert retained[0].clbits == ()
    assert tuple((result.find_bit(bit).index for bit in retained[0].qubits)) == qargs
    embedded = np.zeros((8, 8), dtype=complex)
    target_mask = 1 << qargs[0] | 1 << qargs[1]
    for column in range(8):
        local_column = column >> qargs[0] & 1 | (column >> qargs[1] & 1) << 1
        spectator_bits = column & ~target_mask
        for local_row in range(4):
            row = spectator_bits | (local_row & 1) << qargs[0] | (local_row >> 1 & 1) << qargs[1]
            embedded[row, column] = unitary[local_row, local_column]
    cx_12 = np.zeros((8, 8), dtype=complex)
    cx_01 = np.zeros((8, 8), dtype=complex)
    for column in range(8):
        cx_12[column ^ (column >> 1 & 1) << 2, column] = 1
        cx_01[column ^ (column & 1) << 1, column] = 1
    assert np.linalg.norm(embedded @ cx_12 - cx_12 @ embedded) > 0.1
    identity = np.eye(2, dtype=complex)
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    ry = np.array([[np.cos(0.37 / 2), -np.sin(0.37 / 2)], [np.sin(0.37 / 2), np.cos(0.37 / 2)]], dtype=complex)
    rz_before = np.diag(np.exp(-0.5j * 0.73 * np.array([1, -1])))
    rz_after = np.diag(np.exp(-0.5j * -0.41 * np.array([1, -1])))
    rx = np.array([[np.cos(0.29 / 2), -1j * np.sin(0.29 / 2)], [-1j * np.sin(0.29 / 2), np.cos(0.29 / 2)]], dtype=complex)
    after_factors = [identity, identity, identity]
    after_factors[2 - qargs[0]] = rz_after
    embedded_rz_after = np.kron(np.kron(after_factors[0], after_factors[1]), after_factors[2])
    expected = np.kron(rx, np.eye(4)) @ cx_01 @ embedded_rz_after @ embedded @ cx_12 @ np.kron(rz_before, np.kron(hadamard, ry))
    single_paulis = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
    paulis = np.array([np.kron(np.kron(a, b), c) for a, b, c in product(single_paulis, repeat=3)])
    expected_transfer = np.einsum('pij,qji->pq', expected.conj().T @ paulis @ expected, paulis).real / 8
    for actual in (Operator(circuit).data, Operator(result).data):
        np.testing.assert_allclose(actual.conj().T @ actual, np.eye(8), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 8, 1.0, rtol=1e-06, atol=1e-07)
        actual_transfer = np.einsum('pij,qji->pq', actual.conj().T @ paulis @ actual, paulis).real / 8
        np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
