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
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _EPS, _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def test_qsc_r1_closest_unitary_complex_polar_oracle_and_invalid_dimension_s1_1():
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat[0, 0] += 0.37 + 0.21j
    left, _singular_values, right_dagger = scipy.linalg.svd(mat)
    expected = left @ right_dagger
    actual = _closest_unitary(mat)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), rtol=1e-06, atol=1e-07)
    assert np.linalg.norm(actual - mat) > 0.001
    assert abs(np.trace(actual.conj().T @ expected)) / 4.0 > 1.0 - 1e-10
    with pytest.raises(ValueError, match='ndim'):
        _closest_unitary(np.ones(3, dtype=complex))

def test_qsc_r1_extract_multiplex_blocks_all_control_axes_and_zero_predicate_s1_2():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    umat = q * (phases / np.abs(phases))
    nqubits = 3

    def bits_to_index(bits):
        value = 0
        for bit in bits:
            value = value << 1 | int(bit)
        return value
    for control_axis in (0, 1):
        actual_blocks = _extract_multiplex_blocks(umat, control_axis)
        expected_tensor = np.empty((2, 4, 2, 4), dtype=complex)
        for row in range(8):
            row_bits = np.unravel_index(row, (2,) * nqubits)
            remaining_row = bits_to_index(row_bits[:control_axis] + row_bits[control_axis + 1:])
            for col in range(8):
                col_bits = np.unravel_index(col, (2,) * nqubits)
                remaining_col = bits_to_index(col_bits[:control_axis] + col_bits[control_axis + 1:])
                expected_tensor[row_bits[control_axis], remaining_row, col_bits[control_axis], remaining_col] = umat[row, col]
        expected_blocks = (expected_tensor[0, :, 0, :], expected_tensor[1, :, 1, :], expected_tensor[0, :, 1, :], expected_tensor[1, :, 0, :])
        for actual, expected in zip(actual_blocks, expected_blocks):
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    zero_block = np.zeros((2, 2), dtype=complex)
    nonzero_block = np.array([[0.0, 1j * 2e-12], [0.0, 0.0]], dtype=complex)
    np.testing.assert_equal(_off_diagonals_are_zero(zero_block, zero_block), True)
    np.testing.assert_equal(_off_diagonals_are_zero(nonzero_block, zero_block), False)
    np.testing.assert_equal(_off_diagonals_are_zero(nonzero_block, zero_block, atol=3e-12), True)

def test_qsc_r1_block_zxz_decomposition_reconstructs_generic_complex_unitary_s1_3():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    umat = q * (phases / np.abs(phases))
    a1, a2, bmat, cmat = _block_zxz_decomp(umat)
    half_dim = 4
    identity = np.eye(half_dim, dtype=complex)
    plus = (identity + bmat) / 2.0
    minus = (identity - bmat) / 2.0
    reconstructed = np.block([[a1 @ plus, a1 @ minus @ cmat], [a2 @ minus, a2 @ plus @ cmat]])
    np.testing.assert_allclose(reconstructed, umat, rtol=1e-06, atol=1e-07)
    for factor in (a1, a2, bmat, cmat):
        np.testing.assert_allclose(factor.conj().T @ factor, identity, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_three_qubit_block_multiplexer_path_s1_4():
    rng = np.random.default_rng(42)
    z0 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q0, r0 = np.linalg.qr(z0)
    u0 = q0 * (np.diag(r0) / np.abs(np.diag(r0)))
    z1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q1, r1 = np.linalg.qr(z1)
    u1 = q1 * (np.diag(r1) / np.abs(np.diag(r1)))
    block_unitary = np.zeros((8, 8), dtype=complex)
    block_unitary[:4, :4] = u0
    block_unitary[4:, 4:] = u1

    def custom_two_qubit(mat):
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(np.asarray(mat, dtype=complex)), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning) as records:
        circuit = qs_decomposition(block_unitary, decomposer_2q=custom_two_qubit)
    assert any(('decomposer_2q' in str(record.message) for record in records))
    actual = Operator(circuit).data
    np.testing.assert_allclose(abs(np.trace(block_unitary.conj().T @ actual)) / 8.0, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    pauli_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    pauli_strings = [np.kron(np.kron(pauli_y, pauli_x), pauli_z), np.kron(np.kron(pauli_x, pauli_y), identity), np.kron(np.kron(pauli_z, identity), pauli_y)]
    for pmat in pauli_strings:
        for qmat in pauli_strings:
            expected_transfer = np.real(np.trace(block_unitary.conj().T @ pmat @ block_unitary @ qmat)) / 8.0
            actual_transfer = np.real(np.trace(actual.conj().T @ pmat @ actual @ qmat)) / 8.0
            np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_three_qubit_general_path_and_a2_optimization_s1_5():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    unitary = q * (phases / np.abs(phases))

    def custom_two_qubit(mat):
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(np.asarray(mat, dtype=complex)), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning) as records:
        circuit = qs_decomposition(unitary, opt_a1=False, opt_a2=True, decomposer_2q=custom_two_qubit)
    assert any(('decomposer_2q' in str(record.message) for record in records))
    assert circuit.num_qubits == 3
    actual = Operator(circuit).data
    np.testing.assert_allclose(abs(np.trace(unitary.conj().T @ actual)) / 8.0, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    pauli_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    pauli_strings = [np.kron(np.kron(pauli_y, pauli_x), pauli_z), np.kron(np.kron(pauli_x, pauli_y), identity), np.kron(np.kron(pauli_z, identity), pauli_y), np.kron(np.kron(pauli_y, pauli_y), pauli_x)]
    for pmat in pauli_strings:
        for qmat in pauli_strings:
            expected_transfer = np.real(np.trace(unitary.conj().T @ pmat @ unitary @ qmat)) / 8.0
            actual_transfer = np.real(np.trace(actual.conj().T @ pmat @ actual @ qmat)) / 8.0
            np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
    optimized = _apply_a2(circuit)
    optimized_data = Operator(optimized).data
    np.testing.assert_allclose(abs(np.trace(actual.conj().T @ optimized_data)) / 8.0, 1.0, rtol=1e-06, atol=1e-07)
    for pmat in pauli_strings:
        for qmat in pauli_strings:
            before = np.real(np.trace(actual.conj().T @ pmat @ actual @ qmat)) / 8.0
            after = np.real(np.trace(optimized_data.conj().T @ pmat @ optimized_data @ qmat)) / 8.0
            np.testing.assert_allclose(after, before, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import CXGate, OneQubitEulerDecomposer, Operator, QuantumCircuit, TwoQubitBasisDecomposer, UnitaryGate, _EPS, _demultiplex, _get_ucrz, qs_decomposition

def _assert_qsc_r1_circuit_equivalent(circuit, reference):
    """Compare unitary channels without fixing the circuit's global phase."""
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_clbits == 0
    actual = Operator(circuit).data
    reference = np.asarray(reference, dtype=complex)
    dimension = 2 ** circuit.num_qubits
    assert actual.shape == reference.shape == (dimension, dimension)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    single_qubit_paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    pauli_basis = [np.ones((1, 1), dtype=complex)]
    for _ in range(circuit.num_qubits):
        pauli_basis = [np.kron(prefix, pauli) for prefix in pauli_basis for pauli in single_qubit_paulis]
    pauli_basis = np.asarray(pauli_basis)
    actual_evolved = np.asarray([actual.conj().T @ pauli @ actual for pauli in pauli_basis])
    reference_evolved = np.asarray([reference.conj().T @ pauli @ reference for pauli in pauli_basis])
    actual_transfer = np.real(np.einsum('pij,qji->pq', actual_evolved, pauli_basis)) / dimension
    reference_transfer = np.real(np.einsum('pij,qji->pq', reference_evolved, pauli_basis)) / dimension
    np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_identity_default_and_custom_decomposer_paths_s2_1():
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q2, r2 = np.linalg.qr(z2)
    u2 = q2 * (np.diag(r2) / np.abs(np.diag(r2)))
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q4, r4 = np.linalg.qr(z4)
    u4 = q4 * (np.diag(r4) / np.abs(np.diag(r4)))
    identity_circuit = qs_decomposition(np.eye(2, dtype=complex))
    assert identity_circuit.num_qubits == 1
    assert len(identity_circuit.data) == 0
    _assert_qsc_r1_circuit_equivalent(identity_circuit, np.eye(2))
    default_one_qubit = qs_decomposition(u2)
    _assert_qsc_r1_circuit_equivalent(default_one_qubit, u2)
    one_euler = OneQubitEulerDecomposer()
    two_basis = TwoQubitBasisDecomposer(CXGate())
    configured = qs_decomposition(u4, decomposer_1q=one_euler, decomposer_2q=two_basis)
    _assert_qsc_r1_circuit_equivalent(configured, u4)

    def custom_one_qubit(mat):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(np.asarray(mat, dtype=complex)), [0])
        return circuit

    def custom_two_qubit(mat):
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(np.asarray(mat, dtype=complex)), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning) as one_records:
        custom_one = qs_decomposition(u2, decomposer_1q=custom_one_qubit)
    assert any(('decomposer_1q' in str(record.message) for record in one_records))
    _assert_qsc_r1_circuit_equivalent(custom_one, u2)
    with pytest.warns(DeprecationWarning) as two_records:
        custom_two = qs_decomposition(u4, decomposer_2q=custom_two_qubit)
    assert any(('decomposer_2q' in str(record.message) for record in two_records))
    _assert_qsc_r1_circuit_equivalent(custom_two, u4)
    with pytest.warns(DeprecationWarning) as depth_records:
        depth_one = qs_decomposition(u4, opt_a2=True, decomposer_1q=custom_one_qubit, _depth=1)
    assert any(('decomposer_1q' in str(record.message) for record in depth_records))
    _assert_qsc_r1_circuit_equivalent(depth_one, u4)
    with pytest.warns(DeprecationWarning) as option_records:
        option_identity = qs_decomposition(np.eye(2, dtype=complex), opt_a1=True, opt_a2=False)
    option_messages = [str(record.message) for record in option_records]
    assert any(('opt_a1' in message for message in option_messages))
    assert any(('opt_a2' in message for message in option_messages))
    assert len(option_identity.data) == 0
    _assert_qsc_r1_circuit_equivalent(option_identity, np.eye(2))
    nonunitary = np.array([[1.0, 1j], [0.0, 1.0]], dtype=complex)
    unchecked_circuit = qs_decomposition(nonunitary)
    assert isinstance(unchecked_circuit, QuantumCircuit)
    assert unchecked_circuit.num_qubits == 1
    assert unchecked_circuit.num_clbits == 0
    unchecked_operator = Operator(unchecked_circuit).data
    assert unchecked_operator.shape == (2, 2)
    np.testing.assert_allclose(unchecked_operator.conj().T @ unchecked_operator, np.eye(2), rtol=1e-06, atol=1e-07)
    failure_inputs = []

    def failing_one_qubit(mat):
        failure_inputs.append(np.array(mat, dtype=complex, copy=True))
        raise ValueError('deliberate decomposer failure')
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        with pytest.raises(ValueError, match='^deliberate decomposer failure$'):
            qs_decomposition(u2, decomposer_1q=failing_one_qubit)
    assert len(failure_inputs) == 1
    np.testing.assert_allclose(failure_inputs[0], u2, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import Operator, QuantumCircuit, UnitaryGate, _apply_a2
_QSC_R2_PAULIS = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))

def _qsc_r2_unitary(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    qmat, rmat = np.linalg.qr(matrix)
    diagonal = np.diag(rmat)
    return qmat * (diagonal / np.abs(diagonal))

def _qsc_r2_append_marker(circuit, matrix, qargs):
    block = QuantumCircuit(2, name='qsd2q')
    block.append(UnitaryGate(matrix), [0, 1])
    circuit.append(block.to_instruction(), list(qargs))

def _qsc_r2_embed(matrix, qargs, num_qubits):
    """Embed a two-qubit matrix using explicit little-endian bit indexing."""
    dimension = 1 << num_qubits
    embedded = np.zeros((dimension, dimension), dtype=complex)
    for column in range(dimension):
        local_column = sum(((column >> qubit & 1) << index for index, qubit in enumerate(qargs)))
        for local_row in range(4):
            row = column
            for index, qubit in enumerate(qargs):
                row = row & ~(1 << qubit) | (local_row >> index & 1) << qubit
            embedded[row, column] = matrix[local_row, local_column]
    return embedded

def _qsc_r2_rotation(pauli, angle):
    return np.cos(angle / 2) * _QSC_R2_PAULIS[0] - 1j * np.sin(angle / 2) * pauli

def _qsc_r2_assert_equivalent(circuit, reference):
    actual = Operator(circuit).data
    dimension = reference.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    basis = [np.ones((1, 1), dtype=complex)]
    for _ in range(circuit.num_qubits):
        basis = [np.kron(left, right) for left in basis for right in _QSC_R2_PAULIS]
    basis = np.asarray(basis)

    def pauli_transfer(unitary):
        heisenberg = unitary.conj().T @ basis @ unitary
        return np.einsum('aij,bji->ab', heisenberg, basis).real / dimension
    np.testing.assert_allclose(pauli_transfer(actual), pauli_transfer(reference), rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_a2_two_marker_boundary_s3_1():
    """Check the adjacent multiple-marker path with noncommuting unitaries."""
    first = _qsc_r2_unitary(42)
    second = _qsc_r2_unitary(43)
    assert np.linalg.norm(first @ second - second @ first) > 0.001
    qargs = (2, 0)
    circuit = QuantumCircuit(3)
    _qsc_r2_append_marker(circuit, first, qargs)
    circuit.ry(0.73, 1)
    circuit.rz(0.37, 1)
    _qsc_r2_append_marker(circuit, second, qargs)
    identity, _, ymat, zmat = _QSC_R2_PAULIS
    spectator = np.kron(identity, np.kron(_qsc_r2_rotation(zmat, 0.37) @ _qsc_r2_rotation(ymat, 0.73), identity))
    reference = _qsc_r2_embed(second, qargs, 3) @ spectator @ _qsc_r2_embed(first, qargs, 3)
    result = _apply_a2(circuit)
    assert result.count_ops().get('qsd2q', 0) == 0
    assert result.count_ops().get('Unitary', 0) == 0
    _qsc_r2_assert_equivalent(result, reference)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import Operator, QuantumCircuit, UnitaryGate, _apply_a2
_QSC_R2_PAULIS = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))

def _qsc_r2_unitary_s4(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    qmat, rmat = np.linalg.qr(matrix)
    diagonal = np.diag(rmat)
    return qmat * (diagonal / np.abs(diagonal))

def _qsc_r2_append_marker_s4(circuit, matrix, qargs):
    block = QuantumCircuit(2, name='qsd2q')
    block.append(UnitaryGate(matrix), [0, 1])
    circuit.append(block.to_instruction(), list(qargs))

def _qsc_r2_embed_s4(matrix, qargs, num_qubits):
    """Embed a two-qubit matrix using explicit little-endian bit indexing."""
    dimension = 1 << num_qubits
    embedded = np.zeros((dimension, dimension), dtype=complex)
    for column in range(dimension):
        local_column = sum(((column >> qubit & 1) << index for index, qubit in enumerate(qargs)))
        for local_row in range(4):
            row = column
            for index, qubit in enumerate(qargs):
                row = row & ~(1 << qubit) | (local_row >> index & 1) << qubit
            embedded[row, column] = matrix[local_row, local_column]
    return embedded

def _qsc_r2_rotation_s4(pauli, angle):
    return np.cos(angle / 2) * _QSC_R2_PAULIS[0] - 1j * np.sin(angle / 2) * pauli

def _qsc_r2_assert_equivalent_s4(circuit, reference):
    actual = Operator(circuit).data
    dimension = reference.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    basis = [np.ones((1, 1), dtype=complex)]
    for _ in range(circuit.num_qubits):
        basis = [np.kron(left, right) for left in basis for right in _QSC_R2_PAULIS]
    basis = np.asarray(basis)

    def pauli_transfer(unitary):
        heisenberg = unitary.conj().T @ basis @ unitary
        return np.einsum('aij,bji->ab', heisenberg, basis).real / dimension
    np.testing.assert_allclose(pauli_transfer(actual), pauli_transfer(reference), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('qargs', [(0, 1), (1, 0)])
def test_qsc_r2_apply_a2_single_marker_minimal_s4_1(qargs):
    """Exercise the single-marker early return, including reversed wires."""
    matrix = _qsc_r2_unitary_s4(42)
    circuit = QuantumCircuit(2)
    _qsc_r2_append_marker_s4(circuit, matrix, qargs)
    result = _apply_a2(circuit)
    assert result.num_qubits == 2
    assert result.num_clbits == 0
    _qsc_r2_assert_equivalent_s4(result, _qsc_r2_embed_s4(matrix, qargs, num_qubits=2))

@pytest.mark.parametrize('qargs', [(0, 2), (2, 0)])
def test_qsc_r2_apply_a2_single_marker_surrounded_and_cross_path_s4_2(qargs):
    """Preserve asymmetric, phase-rich action and agree with ordinary synthesis."""
    matrix = _qsc_r2_unitary_s4(314)
    marked = QuantumCircuit(3)
    ordinary = QuantumCircuit(3)
    for circuit in (marked, ordinary):
        circuit.rx(0.37, 0)
        circuit.ry(0.73, 1)
        circuit.rz(-0.41, 2)
    _qsc_r2_append_marker_s4(marked, matrix, qargs)
    ordinary.append(UnitaryGate(matrix), list(qargs))
    for circuit in (marked, ordinary):
        circuit.rz(0.29, 0)
        circuit.rx(-0.53, 1)
        circuit.ry(0.61, 2)
    _, xmat, ymat, zmat = _QSC_R2_PAULIS
    before = np.kron(_qsc_r2_rotation_s4(zmat, -0.41), np.kron(_qsc_r2_rotation_s4(ymat, 0.73), _qsc_r2_rotation_s4(xmat, 0.37)))
    after = np.kron(_qsc_r2_rotation_s4(ymat, 0.61), np.kron(_qsc_r2_rotation_s4(xmat, -0.53), _qsc_r2_rotation_s4(zmat, 0.29)))
    reference = after @ _qsc_r2_embed_s4(matrix, qargs, 3) @ before
    marked_result = _apply_a2(marked)
    ordinary_result = _apply_a2(ordinary)
    for result in (marked_result, ordinary_result):
        assert result.num_qubits == 3
        assert result.num_clbits == 0
        _qsc_r2_assert_equivalent_s4(result, reference)
