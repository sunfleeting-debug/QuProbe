# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Choi, Instruction, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix
ATOL = 1e-10
RTOL = 1e-10
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j]).astype(complex)
CX_0_TO_1 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)

def _unitary(theta=0.31, phase=0.43):
    c, s = (np.cos(theta), np.sin(theta))
    return np.array([[c, -np.exp(1j * phase) * s], [np.exp(-1j * phase) * s, c]], dtype=complex)

def _amplitude_damping(gamma):
    return [np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]

def _pure_state(dim):
    rng = np.random.default_rng(42)
    state = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return state / np.linalg.norm(state)

def _density_matrix(dim):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = matrix @ matrix.conj().T
    return rho / np.trace(rho)

def _expected_superop(left, right=None):
    """Independent column-vectorization oracle for E(A) = sum L A R†."""
    right = left if right is None else right
    assert len(left) == len(right)
    output_dim, input_dim = left[0].shape
    result = np.zeros((output_dim ** 2, input_dim ** 2), dtype=complex)
    for lhs, rhs in zip(left, right):
        result += np.kron(rhs.conj(), lhs)
    return result

def _expected_choi(left, right=None):
    right = left if right is None else right
    assert len(left) == len(right)
    size = left[0].size
    result = np.zeros((size, size), dtype=complex)
    for lhs, rhs in zip(left, right):
        result += np.outer(lhs.reshape(-1, order='F'), rhs.reshape(-1, order='F').conj())
    return result

def _apply(left, matrix, right=None):
    right = left if right is None else right
    assert len(left) == len(right)
    output_dim = left[0].shape[0]
    result = np.zeros((output_dim, output_dim), dtype=complex)
    for lhs, rhs in zip(left, right):
        result += lhs @ matrix @ rhs.conj().T
    return result

def _assert_channel(channel, left, right=None):
    np.testing.assert_allclose(SuperOp(channel).data, _expected_superop(left, right), atol=ATOL, rtol=RTOL)

def _assert_factors(channel, left, right=None):
    data = channel.data
    if right is None:
        assert isinstance(data, list)
        actual_left = data
    else:
        assert isinstance(data, tuple)
        assert len(data) == 2
        actual_left, actual_right = data
        assert len(actual_right) == len(right)
        for actual, expected in zip(actual_right, right):
            np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
    assert len(actual_left) == len(left)
    for actual, expected in zip(actual_left, left):
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
        assert np.issubdtype(actual.dtype, np.complexfloating)

def _assert_density_matrix(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(actual, actual.conj().T, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.trace(actual), 1, atol=ATOL, rtol=RTOL)
    assert np.linalg.eigvalsh(actual).min() >= -ATOL

def _make_channel(generalized=False, variant=0):
    before = _unitary(0.27 + 0.07 * variant, -0.63)
    after = _unitary(0.31 + 0.17 * variant, 0.43 + 0.19 * variant)
    left = [after @ operator @ before for operator in _amplitude_damping(0.21 + 0.13 * variant)]
    right = None
    if generalized:
        rotation = _unitary(0.19 + 0.11 * variant, 0.52)
        right = [(0.8 + 0.3j) * rotation @ left[0], (-0.2 + 0.65j) * rotation @ left[1]]
    channel = Kraus(left if right is None else (left, right))
    return (channel, left, right)

def _unitary_circuit():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.s(1)
    circuit.cx(0, 1)
    circuit.ry(0.37, 1)
    circuit.rz(-0.23, 0)
    return circuit

def _two_qubit_unitary():
    ry = np.array([[np.cos(0.37 / 2), -np.sin(0.37 / 2)], [np.sin(0.37 / 2), np.cos(0.37 / 2)]], dtype=complex)
    rz = np.diag([np.exp(0.23j / 2), np.exp(-0.23j / 2)])
    return np.kron(I2, rz) @ np.kron(ry, I2) @ CX_0_TO_1 @ np.kron(S, I2) @ np.kron(I2, H)

def _embed_operator(operator, qargs, num_qubits):
    """Embed using explicit little-endian basis indices, not Qiskit helpers."""
    dim = 2 ** num_qubits
    local_dim = 2 ** len(qargs)
    assert operator.shape == (local_dim, local_dim)
    result = np.zeros((dim, dim), dtype=complex)
    target_mask = sum((1 << qubit for qubit in qargs))
    for column in range(dim):
        local_column = sum(((column >> qubit & 1) << index for index, qubit in enumerate(qargs)))
        untouched_bits = column & ~target_mask
        for local_row in range(local_dim):
            row = untouched_bits | sum(((local_row >> index & 1) << qubit for index, qubit in enumerate(qargs)))
            result[row, column] = operator[local_row, local_column]
    return result

@pytest.mark.parametrize('data,expected', [(np.eye(2), True), ([[1, 2j], [3, 4]], True), (((1, 2), (3j, 4)), True), (np.ones((3, 2)), True), ([1, 2], False), (np.array([1, 2]), False), (np.zeros((2, 2, 2)), False), (([I2], None), False), ([], False), (3, False)])
def test_is_matrix_recognizes_exactly_two_dimensional_data_s0_1(data, expected):
    assert _is_matrix(data) == expected

@pytest.mark.parametrize('container', ['array', 'list', 'tuple'])
def test_constructor_accepts_single_complex_matrix_formats_s0_2(container):
    matrix = np.array([[0.3 + 0.4j, -0.2j], [0.7 - 0.1j, -0.5 + 0.2j]], dtype=complex)
    if container == 'array':
        data = matrix
    elif container == 'list':
        data = matrix.tolist()
    else:
        data = tuple((tuple(row) for row in matrix.tolist()))
    channel = Kraus(data)
    _assert_factors(channel, [matrix])
    _assert_channel(channel, [matrix])
    assert channel.dim == (2, 2)
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (2,)
    assert not channel.is_cptp()

def test_constructor_accepts_list_of_matrices_with_mixed_array_containers_s0_3():
    left = _amplitude_damping(0.37)
    channel = Kraus([left[0].tolist(), left[1]])
    _assert_factors(channel, left)
    _assert_channel(channel, left)
    np.testing.assert_allclose(sum((operator.conj().T @ operator for operator in channel.data)), I2, atol=ATOL, rtol=RTOL)
    assert channel.is_cptp()

@pytest.mark.parametrize('right_kind', ['none', 'equal', 'approximately_equal'])
def test_constructor_canonicalizes_standard_and_equal_generalized_factors_s0_4(right_kind):
    left = _amplitude_damping(0.29)
    if right_kind == 'none':
        right = None
    else:
        perturbation = 1e-10 if right_kind == 'approximately_equal' else 0
        right = [operator.copy() + perturbation for operator in left]
    channel = Kraus((left, right))
    _assert_factors(channel, left)
    _assert_channel(channel, left)
    assert channel.is_cptp()

def test_generalized_data_preserves_distinct_left_and_right_factors_s0_5():
    channel, left, right = _make_channel(generalized=True)
    _assert_factors(channel, left, right)
    _assert_channel(channel, left, right)
    np.testing.assert_allclose(Choi(channel).data, _expected_choi(left, right), atol=ATOL, rtol=RTOL)
    choi = _expected_choi(left, right)
    assert np.linalg.norm(choi - choi.conj().T) > 0.1
    assert not channel.is_cp()
    assert not channel.is_cptp()
    assert not channel.is_cptp(atol=100, rtol=100)

@pytest.mark.parametrize('rows,columns,input_dims,output_dims,num_qubits', [(2, 2, (2,), (2,), 1), (3, 3, (3,), (3,), None), (4, 4, (2, 2), (2, 2), 2), (8, 8, (2, 2, 2), (2, 2, 2), 3), (3, 2, (2,), (3,), None), (2, 4, (2, 2), (2,), None), (4, 2, (2,), (2, 2), None)])
def test_constructor_infers_square_rectangular_and_qudit_dimensions_s0_6(rows, columns, input_dims, output_dims, num_qubits):
    values = np.arange(1, rows * columns + 1).reshape(rows, columns)
    matrix = (values + 1j * values[::-1]) / (rows * columns)
    channel = Kraus(matrix)
    assert channel.dim == (columns, rows)
    assert channel.input_dims() == input_dims
    assert channel.output_dims() == output_dims
    assert channel.num_qubits == num_qubits
    _assert_factors(channel, [matrix])
    _assert_channel(channel, [matrix])

@pytest.mark.parametrize('input_dims,output_dims', [((4,), (2, 2)), ((2, 2), (3, 2)), ((2, 3), (2, 2))])
def test_constructor_respects_explicit_composite_dimensions_s0_7(input_dims, output_dims):
    input_dim = int(np.prod(input_dims))
    output_dim = int(np.prod(output_dims))
    matrix = np.arange(1, input_dim * output_dim + 1, dtype=float).reshape(output_dim, input_dim)
    matrix = (matrix + 1j * matrix[::-1]) / matrix.size
    channel = Kraus(matrix, input_dims=input_dims, output_dims=output_dims)
    assert channel.dim == (input_dim, output_dim)
    assert channel.input_dims() == input_dims
    assert channel.output_dims() == output_dims
    assert channel.input_dims([0]) == (input_dims[0],)
    assert channel.output_dims([0]) == (output_dims[0],)
    if len(input_dims) == 2:
        assert channel.input_dims([1, 0]) == input_dims[::-1]
    if len(output_dims) == 2:
        assert channel.output_dims([1, 0]) == output_dims[::-1]
    _assert_channel(channel, [matrix])

@pytest.mark.parametrize('representation', ['kraus', 'choi', 'superop'])
def test_constructor_preserves_nondefault_subsystem_metadata_on_conversion_s0_8(representation):
    source = Kraus(np.eye(4), input_dims=(4,), output_dims=(2, 2))
    if representation == 'choi':
        source = Choi(source)
    elif representation == 'superop':
        source = SuperOp(source)
    channel = Kraus(source)
    assert channel.input_dims() == (4,)
    assert channel.output_dims() == (2, 2)
    assert channel.dim == (4, 4)
    np.testing.assert_allclose(SuperOp(channel).data, np.eye(16), atol=ATOL, rtol=RTOL)
    assert channel.is_cptp()

@pytest.mark.parametrize('representation', ['circuit', 'instruction', 'operator', 'kraus', 'choi', 'superop'])
def test_constructor_converts_unitary_circuits_instructions_and_operators_s0_9(representation):
    unitary = _two_qubit_unitary()
    base = Kraus(unitary)
    if representation == 'circuit':
        source = _unitary_circuit()
    elif representation == 'instruction':
        source = _unitary_circuit().to_instruction()
    elif representation == 'operator':
        source = base.to_operator()
    elif representation == 'choi':
        source = Choi(base)
    elif representation == 'superop':
        source = SuperOp(base)
    else:
        source = base
    channel = Kraus(source)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(4), atol=ATOL)
    _assert_channel(channel, [unitary])
    assert channel.input_dims() == (2, 2)
    assert channel.output_dims() == (2, 2)
    assert channel.num_qubits == 2
    assert channel.is_cptp()
    rho = _density_matrix(4)
    _assert_density_matrix(channel._evolve(rho).data, unitary @ rho @ unitary.conj().T)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_constructor_converts_nonunitary_reset_circuit_s0_10(as_instruction):
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.reset(0)
    circuit.s(1)
    reset = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    before = CX_0_TO_1 @ np.kron(I2, H)
    expected = [np.kron(S, I2) @ np.kron(I2, op) @ before for op in reset]
    source = circuit.to_instruction() if as_instruction else circuit
    channel = Kraus(source)
    _assert_channel(channel, expected)
    assert channel.is_cptp()
    rho = _density_matrix(4)
    _assert_density_matrix(channel._evolve(rho).data, _apply(expected, rho))

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('output_dim', [2, 3])
@pytest.mark.parametrize('representation', ['kraus', 'choi', 'superop'])
def test_representation_roundtrips_preserve_general_complex_linear_maps_s0_11(generalized, output_dim, representation):
    rng = np.random.default_rng(42)
    left = [(rng.normal(size=(output_dim, 2)) + 1j * rng.normal(size=(output_dim, 2))) / 5 for _ in range(2)]
    right = None
    if generalized:
        right = [(rng.normal(size=(output_dim, 2)) + 1j * rng.normal(size=(output_dim, 2))) / 4 for _ in range(2)]
    original = Kraus(left if right is None else (left, right))
    if representation == 'choi':
        source = Choi(original)
    elif representation == 'superop':
        source = SuperOp(original)
    else:
        source = original
    converted = Kraus(source)
    assert converted.dim == (2, output_dim)
    assert converted.input_dims() == (2,)
    assert converted.output_dims() == (output_dim,)
    _assert_channel(converted, left, right)
    np.testing.assert_allclose(Choi(converted).data, _expected_choi(left, right), atol=ATOL, rtol=RTOL)
    assert bool(converted.is_cp()) == (not generalized)

@pytest.mark.parametrize('data', [[], (), np.array(3), np.array([1, 0]), np.zeros((2, 2, 2)), ([], None), ([I2],), ([I2], None, None)])
def test_constructor_rejects_invalid_raw_container_structure_s0_12(data):
    with pytest.raises(QiskitError, match='Invalid input for Kraus channel'):
        Kraus(data)

@pytest.mark.parametrize('data', [[I2, np.eye(3)], ([I2, np.eye(3)], None), ([I2, I2], [np.eye(3)])])
def test_constructor_rejects_inconsistent_left_or_right_matrix_shapes_s0_13(data):
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(data)

@pytest.mark.parametrize('kwargs', [{'input_dims': (3,)}, {'output_dims': (3,)}, {'input_dims': (2, 2)}, {'input_dims': (2,), 'output_dims': (2, 2)}])
def test_constructor_rejects_dimension_products_inconsistent_with_matrix_s0_14(kwargs):
    with pytest.raises(QiskitError):
        Kraus(I2, **kwargs)

@pytest.mark.parametrize('data', [None, 42, object()])
def test_constructor_rejects_nonconvertible_objects_s0_15(data):
    with pytest.raises(QiskitError):
        Kraus(data)

def test_constructor_rejects_nonnumeric_matrix_entries_s0_16():
    with pytest.raises(ValueError):
        Kraus([['not-a-number', 0], [0, 1]])

def test_constructor_rejects_undefined_instruction_s0_17():
    with pytest.raises(QiskitError):
        Kraus(Instruction('undefined_channel', 1, 0, []))

def test_constructor_rejects_circuit_with_measurement_s0_18():
    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    with pytest.raises(QiskitError):
        Kraus(circuit)

@pytest.mark.parametrize('gamma', [0.0, 0.37, 1.0])
def test_amplitude_damping_is_cptp_and_matches_analytic_evolution_s0_19(gamma):
    left = _amplitude_damping(gamma)
    channel = Kraus(left)
    psi = _pure_state(2)
    rho = np.outer(psi, psi.conj())
    coherence_scale = np.sqrt(1 - gamma)
    expected = np.array([[rho[0, 0] + gamma * rho[1, 1], coherence_scale * rho[0, 1]], [coherence_scale * rho[1, 0], (1 - gamma) * rho[1, 1]]])
    np.testing.assert_allclose(sum((operator.conj().T @ operator for operator in left)), I2, atol=ATOL)
    assert channel.is_cp()
    assert channel.is_tp()
    assert channel.is_cptp()
    _assert_density_matrix(channel._evolve(psi).data, expected)
    _assert_density_matrix(channel._evolve(rho).data, expected)
    np.testing.assert_allclose(channel._evolve(I2).data, np.diag([1 + gamma, 1 - gamma]), atol=ATOL, rtol=RTOL)

def test_rectangular_isometry_is_trace_preserving_and_swaps_dimensions_on_adjoint_s0_20():
    isometry = np.array([[1 / np.sqrt(2), 0], [1j / np.sqrt(2), 0], [0, np.exp(0.3j)]])
    channel = Kraus(isometry, input_dims=(2,), output_dims=(3,))
    psi = _pure_state(2)
    output_psi = isometry @ psi
    np.testing.assert_allclose(isometry.conj().T @ isometry, I2, atol=ATOL)
    assert channel.is_cp()
    assert channel.is_tp()
    assert channel.is_cptp()
    evolved = channel._evolve(psi)
    assert evolved.dims() == (3,)
    _assert_density_matrix(evolved.data, np.outer(output_psi, output_psi.conj()))
    adjoint = channel.adjoint()
    assert adjoint.input_dims() == (3,)
    assert adjoint.output_dims() == (2,)
    assert adjoint.is_cp()
    assert not adjoint.is_cptp()
    _assert_channel(adjoint, [isometry.conj().T])

def test_partial_trace_channel_and_its_adjoint_have_correct_composite_action_s0_21():
    zeros = np.zeros((2, 2), dtype=complex)
    left = [np.hstack([I2, zeros]), np.hstack([zeros, I2])]
    channel = Kraus(left, input_dims=(2, 2), output_dims=(2,))
    rho = _density_matrix(4)
    expected = rho[:2, :2] + rho[2:, 2:]
    assert channel.is_cptp()
    assert channel.dim == (4, 2)
    assert channel.input_dims() == (2, 2)
    assert channel.output_dims() == (2,)
    _assert_density_matrix(channel._evolve(rho).data, expected)
    observable = np.array([[0.7, 0.2 + 0.3j], [0.2 - 0.3j, -0.4]])
    adjoint = channel.adjoint()
    assert adjoint.input_dims() == (2,)
    assert adjoint.output_dims() == (2, 2)
    assert not adjoint.is_cptp()
    np.testing.assert_allclose(adjoint._evolve(observable).data, np.kron(I2, observable), atol=ATOL, rtol=RTOL)

def test_completely_positive_trace_decreasing_channel_is_not_cptp_s0_22():
    probability = 0.63
    operator = np.sqrt(probability) * _unitary()
    channel = Kraus(operator)
    rho = _density_matrix(2)
    actual = channel._evolve(rho).data
    np.testing.assert_allclose(operator.conj().T @ operator, probability * I2, atol=ATOL)
    np.testing.assert_allclose(np.trace(actual), probability, atol=ATOL)
    np.testing.assert_allclose(actual, operator @ rho @ operator.conj().T, atol=ATOL, rtol=RTOL)
    assert channel.is_cp()
    assert not channel.is_tp()
    assert not channel.is_cptp()

def test_is_cptp_honors_absolute_and_relative_tolerances_s0_23():
    delta = 2e-06
    channel = Kraus(np.sqrt(1 + delta) * I2)
    np.testing.assert_allclose(channel.data[0].conj().T @ channel.data[0], (1 + delta) * I2, atol=1e-14, rtol=1e-14)
    assert not channel.is_cptp(atol=1e-10, rtol=0)
    assert channel.is_cptp(atol=1e-05, rtol=0)
    assert not channel.is_cptp(atol=0, rtol=1e-08)
    assert channel.is_cptp(atol=0, rtol=1e-05)
    assert channel.is_cptp(atol=0.0001)
    assert channel.is_cptp(rtol=0.001)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_conjugate_transpose_and_adjoint_transform_rectangular_factors_s0_24(generalized, operation):
    rng = np.random.default_rng(42)
    left = [rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)) for _ in range(2)]
    right = None
    if generalized:
        right = [rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)) for _ in range(2)]
    channel = Kraus(left if right is None else (left, right))
    original_left = [operator.copy() for operator in left]
    original_right = None if right is None else [operator.copy() for operator in right]
    original_superop = _expected_superop(left, right)
    transforms = {'conjugate': lambda matrix: matrix.conj(), 'transpose': lambda matrix: matrix.T, 'adjoint': lambda matrix: matrix.conj().T}
    transform = transforms[operation]
    expected_left = [transform(operator).copy() for operator in left]
    expected_right = None if right is None else [transform(operator).copy() for operator in right]
    result = getattr(channel, operation)()
    _assert_factors(result, expected_left, expected_right)
    _assert_channel(result, expected_left, expected_right)
    np.testing.assert_allclose(SuperOp(result).data, transform(original_superop), atol=ATOL, rtol=RTOL)
    if operation == 'conjugate':
        assert result.dim == (2, 3)
        assert result.input_dims() == (2,)
        assert result.output_dims() == (3,)
    else:
        assert result.dim == (3, 2)
        assert result.input_dims() == (3,)
        assert result.output_dims() == (2,)
    restored = getattr(result, operation)()
    _assert_factors(restored, original_left, original_right)
    _assert_factors(channel, original_left, original_right)
    assert channel.dim == (2, 3)

@pytest.mark.parametrize('generalized', [False, True])
def test_adjoint_satisfies_hilbert_schmidt_duality_s0_25(generalized):
    channel, left, right = _make_channel(generalized=generalized)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    evolved_b = channel._evolve(b).data
    adjoint_a = channel.adjoint()._evolve(a).data
    np.testing.assert_allclose(evolved_b, _apply(left, b, right), atol=ATOL)
    np.testing.assert_allclose(np.vdot(a, evolved_b), np.vdot(adjoint_a, b), atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('left_generalized', [False, True])
@pytest.mark.parametrize('right_generalized', [False, True])
@pytest.mark.parametrize('front', [False, True])
def test_compose_all_standard_generalized_branches_and_orders_s0_26(left_generalized, right_generalized, front):
    a, al, ar = _make_channel(left_generalized, variant=0)
    b, bl, br = _make_channel(right_generalized, variant=1)
    sa = _expected_superop(al, ar)
    sb = _expected_superop(bl, br)
    outer_l, inner_l = (al, bl) if front else (bl, al)
    outer_r, inner_r = (al if ar is None else ar, bl if br is None else br) if front else (bl if br is None else br, al if ar is None else ar)
    expected_left = [outer @ inner for outer in outer_l for inner in inner_l]
    expected_right = None
    if left_generalized or right_generalized:
        expected_right = [outer @ inner for outer in outer_r for inner in inner_r]
    result = a.compose(b, front=front)
    _assert_factors(result, expected_left, expected_right)
    _assert_channel(result, expected_left, expected_right)
    np.testing.assert_allclose(SuperOp(result).data, sa @ sb if front else sb @ sa, atol=ATOL, rtol=RTOL)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (2,)
    np.testing.assert_allclose(SuperOp(a).data, sa, atol=ATOL)
    np.testing.assert_allclose(SuperOp(b).data, sb, atol=ATOL)
    if not left_generalized and (not right_generalized):
        assert result.is_cptp()

@pytest.mark.parametrize('front', [False, True])
def test_compose_rectangular_channels_tracks_input_and_output_dimensions_s0_27(front):
    a = np.array([[1, 0], [0, 1j], [0.2j, -0.3]], dtype=complex)
    b = np.array([[0.3, 0.4j, 0.2], [-0.1j, 0.7, 0.5j]], dtype=complex)
    first, second = (Kraus(a), Kraus(b))
    result = first.compose(second, front=front)
    expected = a @ b if front else b @ a
    expected_dim = 3 if front else 2
    assert result.dim == (expected_dim, expected_dim)
    assert result.input_dims() == (expected_dim,)
    assert result.output_dims() == (expected_dim,)
    _assert_factors(result, [expected])
    _assert_channel(result, [expected])

@pytest.mark.parametrize('source_kind', ['matrix', 'choi'])
@pytest.mark.parametrize('operation', ['compose', 'compose_front', 'tensor', 'expand'])
def test_binary_channel_operations_convert_non_kraus_operands_s0_28(source_kind, operation):
    channel, left, right = _make_channel()
    unitary = _unitary(0.51, -0.37)
    other = unitary if source_kind == 'matrix' else Choi(Kraus(unitary))
    if operation == 'compose':
        result = channel.compose(other)
        expected = [unitary @ operator for operator in left]
    elif operation == 'compose_front':
        result = channel.compose(other, front=True)
        expected = [operator @ unitary for operator in left]
    elif operation == 'tensor':
        result = channel.tensor(other)
        expected = [np.kron(operator, unitary) for operator in left]
    else:
        result = channel.expand(other)
        expected = [np.kron(unitary, operator) for operator in left]
    assert right is None
    _assert_factors(result, expected)
    _assert_channel(result, expected)
    assert result.is_cptp()

@pytest.mark.parametrize('target', [0, 1])
@pytest.mark.parametrize('front', [False, True])
def test_compose_on_subsystems_supports_explicit_and_bound_qargs_s0_29(target, front):
    unitary = _two_qubit_unitary()
    base_left = [np.sqrt(0.64) * unitary, np.sqrt(0.36) * np.kron(Z, I2) @ unitary]
    base = Kraus(base_left)
    local, local_left, local_right = _make_channel(generalized=True, variant=1)
    lifted_left = [_embed_operator(operator, [target], 2) for operator in local_left]
    lifted_right = [_embed_operator(operator, [target], 2) for operator in local_right]
    if front:
        expected_left = [a @ b for a in base_left for b in lifted_left]
        expected_right = [a @ b for a in base_left for b in lifted_right]
    else:
        expected_left = [a @ b for a in lifted_left for b in base_left]
        expected_right = [a @ b for a in lifted_right for b in base_left]
    explicit = base.compose(local, qargs=[target], front=front)
    bound = base.compose(local([target]), front=front)
    for result in (explicit, bound):
        _assert_channel(result, expected_left, expected_right)
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)
    np.testing.assert_allclose(SuperOp(explicit).data, SuperOp(bound).data, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('qargs', [[0, 1], [0, 0]])
def test_compose_rejects_subsystem_count_mismatch_s0_30(front, qargs):
    with pytest.raises(QiskitError):
        Kraus(np.eye(4)).compose(Kraus(I2), qargs=qargs, front=front)

@pytest.mark.parametrize('front', [False, True])
def test_compose_rejects_incompatible_local_subsystem_dimensions_s0_31(front):
    with pytest.raises(QiskitError):
        Kraus(np.eye(4)).compose(Kraus(np.eye(3)), qargs=[0], front=front)

@pytest.mark.parametrize('a_generalized', [False, True])
@pytest.mark.parametrize('b_generalized', [False, True])
@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_tensor_and_expand_all_standard_generalized_branches_s0_32(a_generalized, b_generalized, operation):
    a, al, ar = _make_channel(a_generalized, variant=0)
    b, bl, br = _make_channel(b_generalized, variant=1)
    if operation == 'expand':
        al, bl = (bl, al)
        ar, br = (br, ar)
    expected_left = [np.kron(lhs, rhs) for lhs in al for rhs in bl]
    expected_right = None
    if a_generalized or b_generalized:
        effective_ar = al if ar is None else ar
        effective_br = bl if br is None else br
        expected_right = [np.kron(lhs, rhs) for lhs in effective_ar for rhs in effective_br]
    result = getattr(a, operation)(b)
    _assert_factors(result, expected_left, expected_right)
    _assert_channel(result, expected_left, expected_right)
    assert result.dim == (4, 4)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    rho_a = _density_matrix(2)
    psi_b = _pure_state(2)
    rho_b = np.outer(psi_b, psi_b.conj())
    product_input = np.kron(rho_a, rho_b)
    product_expected = np.kron(_apply(al, rho_a, ar), _apply(bl, rho_b, br))
    np.testing.assert_allclose(result._evolve(product_input).data, product_expected, atol=ATOL, rtol=RTOL)
    if not a_generalized and (not b_generalized):
        assert result.is_cptp()
        _assert_density_matrix(result._evolve(product_input).data, product_expected)

@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_tensor_and_expand_preserve_rectangular_subsystem_order_s0_33(operation):
    a = np.array([[1, 0], [0, 1j], [0.2, -0.3j]], dtype=complex)
    b = np.array([[0.3, 0.2j, 0.4], [0.7j, -0.1, 0.5]], dtype=complex)
    channel_a = Kraus(a, input_dims=(2,), output_dims=(3,))
    channel_b = Kraus(b, input_dims=(3,), output_dims=(2,))
    result = getattr(channel_a, operation)(channel_b)
    if operation == 'tensor':
        expected = np.kron(a, b)
        assert result.input_dims() == (3, 2)
        assert result.output_dims() == (2, 3)
    else:
        expected = np.kron(b, a)
        assert result.input_dims() == (2, 3)
        assert result.output_dims() == (3, 2)
    assert result.dim == (6, 6)
    _assert_factors(result, [expected])
    _assert_channel(result, [expected])

@pytest.mark.parametrize('source_kind', ['operator', 'choi_matrix'])
@pytest.mark.parametrize('subtract', [False, True])
def test_addition_and_subtraction_convert_non_channel_operands_s0_34(source_kind, subtract):
    channel, left, right = _make_channel()
    unitary = _unitary(0.51, -0.37)
    if source_kind == 'operator':
        other = Kraus(unitary).to_operator()
    else:
        other = _expected_choi([unitary])
    sign = -1 if subtract else 1
    result = channel - other if subtract else channel + other
    np.testing.assert_allclose(SuperOp(result).data, _expected_superop(left, right) + sign * _expected_superop([unitary]), atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('operation', ['compose', 'compose_front', 'add', 'subtract'])
def test_binary_operations_reject_incompatible_total_dimensions_s0_35(operation):
    a, b = (Kraus(I2), Kraus(np.eye(3)))
    with pytest.raises(QiskitError):
        if operation == 'compose':
            a.compose(b)
        elif operation == 'compose_front':
            a.compose(b, front=True)
        elif operation == 'add':
            a + b
        else:
            a - b

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0, 0.25, 1, 3, np.float64(0.36)])
def test_nonnegative_real_scaling_scales_both_factor_sets_by_square_root_s0_36(generalized, scalar):
    channel, left, right = _make_channel(generalized)
    original_superop = _expected_superop(left, right)
    scale = np.sqrt(scalar)
    expected_left = [scale * operator for operator in left]
    expected_right = None if right is None else [scale * operator for operator in right]
    for result in (channel * scalar, scalar * channel):
        _assert_factors(result, expected_left, expected_right)
        np.testing.assert_allclose(SuperOp(result).data, scalar * original_superop, atol=ATOL, rtol=RTOL)
        assert result.dim == channel.dim
        assert bool(result.is_cptp()) == (not generalized and scalar == 1)
    np.testing.assert_allclose(SuperOp(channel).data, original_superop, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [-1, -0.375, 0.2 + 0.7j, 2 + 0j])
def test_negative_and_complex_scaling_matches_scalar_linear_map_s0_37(generalized, scalar):
    channel, left, right = _make_channel(generalized)
    original = _expected_superop(left, right)
    for result in (channel * scalar, scalar * channel):
        np.testing.assert_allclose(SuperOp(result).data, scalar * original, atol=ATOL, rtol=RTOL)
        assert result.input_dims() == channel.input_dims()
        assert result.output_dims() == channel.output_dims()
        if not generalized:
            expected_cp = np.imag(scalar) == 0 and np.real(scalar) >= 0
            assert bool(result.is_cp()) == expected_cp
    np.testing.assert_allclose(SuperOp(channel).data, original, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('scalar', ['invalid', None, object(), [1, 2], np.eye(2)])
def test_scalar_multiplication_rejects_nonnumeric_operands_s0_38(scalar):
    with pytest.raises(QiskitError, match='other is not a number'):
        Kraus(I2) * scalar

def test_negation_division_and_cancellation_obey_linear_identities_s0_39():
    channel, left, right = _make_channel()
    expected = _expected_superop(left, right)
    np.testing.assert_allclose(SuperOp(-channel).data, -expected, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(channel / 2).data, expected / 2, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(channel - channel).data, np.zeros((4, 4)), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(channel + -channel).data, np.zeros((4, 4)), atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('state_kind', ['vector', 'density_matrix'])
def test_evolve_accepts_complex_pure_and_mixed_state_inputs_s0_40(state_kind):
    channel, left, _ = _make_channel()
    if state_kind == 'vector':
        state = _pure_state(2)
        rho = np.outer(state, state.conj())
    else:
        state = rho = _density_matrix(2)
    evolved = channel._evolve(state)
    assert evolved.dims() == (2,)
    _assert_density_matrix(evolved.data, _apply(left, rho))

@pytest.mark.parametrize('target', [0, 1, 2])
def test_evolve_single_qubit_channel_on_entangled_three_qubit_state_s0_41(target):
    channel, left, _ = _make_channel()
    psi = _pure_state(8)
    rho = np.outer(psi, psi.conj())
    lifted = [_embed_operator(operator, [target], 3) for operator in left]
    evolved = channel._evolve(psi, qargs=[target])
    assert evolved.dims() == (2, 2, 2)
    _assert_density_matrix(evolved.data, _apply(lifted, rho))

@pytest.mark.parametrize('qargs', [[0, 2], [2, 0]])
def test_evolve_two_qubit_channel_on_ordered_noncontiguous_subsystems_s0_42(qargs):
    unitary = _two_qubit_unitary()
    left = [np.sqrt(0.61) * unitary, np.sqrt(0.39) * np.kron(X, I2) @ unitary]
    channel = Kraus(left)
    rho = _density_matrix(8)
    lifted = [_embed_operator(operator, qargs, 3) for operator in left]
    evolved = channel._evolve(rho, qargs=qargs)
    assert evolved.dims() == (2, 2, 2)
    _assert_density_matrix(evolved.data, _apply(lifted, rho))

@pytest.mark.parametrize('state', [np.ones(3) / np.sqrt(3), np.ones((2, 3))])
def test_evolve_rejects_incompatible_or_nonsquare_state_data_s0_43(state):
    with pytest.raises(QiskitError):
        Kraus(I2)._evolve(state)

def test_evolve_rejects_wrong_number_of_target_subsystems_s0_44():
    with pytest.raises(QiskitError):
        Kraus(I2)._evolve(_density_matrix(4), qargs=[0, 1])

@pytest.mark.parametrize('generalized', [False, True])
def test_copy_deep_copies_all_kraus_arrays_s0_45(generalized):
    channel, left, right = _make_channel(generalized)
    original_left = [operator.copy() for operator in left]
    original_right = None if right is None else [operator.copy() for operator in right]
    expected_left = [operator.copy() for operator in left]
    expected_right = None if right is None else [operator.copy() for operator in right]
    copied = channel.copy()
    _assert_factors(copied, original_left, original_right)
    if generalized:
        copied.data[0][0][0, 0] += 0.17 - 0.23j
        copied.data[1][1][1, 0] -= 0.11 + 0.07j
        expected_left[0][0, 0] += 0.17 - 0.23j
        expected_right[1][1, 0] -= 0.11 + 0.07j
    else:
        copied.data[0][0, 0] += 0.17 - 0.23j
        expected_left[0][0, 0] += 0.17 - 0.23j
    _assert_factors(channel, original_left, original_right)
    _assert_factors(copied, expected_left, expected_right)
    _assert_channel(copied, expected_left, expected_right)
    assert np.linalg.norm(SuperOp(copied).data - SuperOp(channel).data) > 0.001

def test_to_operator_preserves_unitary_channel_up_to_irrelevant_global_phase_s0_46():
    unitary = _unitary(0.67, -0.81)
    operator = Kraus(unitary).to_operator()
    np.testing.assert_allclose(operator.data.conj().T @ operator.data, I2, atol=ATOL)
    np.testing.assert_allclose(np.kron(operator.data.conj(), operator.data), np.kron(unitary.conj(), unitary), atol=ATOL, rtol=RTOL)

def test_to_operator_rejects_genuinely_nonunitary_channel_s0_47():
    with pytest.raises(QiskitError):
        Kraus(_amplitude_damping(0.37)).to_operator()

@pytest.mark.parametrize('channel_kind', ['unitary', 'amplitude_damping'])
def test_to_instruction_roundtrip_preserves_physical_channel_s0_48(channel_kind):
    left = [_unitary(0.57, -0.41)] if channel_kind == 'unitary' else _amplitude_damping(0.37)
    channel = Kraus(left)
    instruction = channel.to_instruction()
    restored = Kraus(instruction)
    assert instruction.num_qubits == 1
    assert instruction.num_clbits == 0
    assert restored.is_cptp()
    _assert_channel(restored, left)

@pytest.mark.parametrize('channel', [Kraus(0.7 * I2), Kraus(([I2], [1j * I2])), Kraus(np.eye(3))])
def test_to_instruction_rejects_nonphysical_or_nonqubit_channels_s0_49(channel):
    with pytest.raises(QiskitError):
        channel.to_instruction()

@pytest.mark.parametrize('exponent', [-1, 0, 1, 2, 3])
def test_integer_powers_of_unitary_channel_match_matrix_powers_s0_50(exponent):
    unitary = _unitary(0.29, -0.71)
    channel = Kraus(unitary)
    expected = np.linalg.matrix_power(unitary, exponent)
    for result in (channel.power(exponent), channel ** exponent):
        _assert_channel(result, [expected])
        assert result.is_cptp()
        assert result.dim == (2, 2)

def test_power_of_noisy_channel_matches_repeated_amplitude_damping_s0_51():
    gamma = 0.23
    channel = Kraus(_amplitude_damping(gamma))
    expected_gamma = 1 - (1 - gamma) ** 3
    result = channel.power(3)
    _assert_channel(result, _amplitude_damping(expected_gamma))
    assert result.is_cptp()
    rho = _density_matrix(2)
    _assert_density_matrix(result._evolve(rho).data, _apply(_amplitude_damping(expected_gamma), rho))

def test_power_rejects_nonsquare_channel_s0_52():
    with pytest.raises(QiskitError):
        Kraus(np.ones((3, 2))).power(2)

def test_dot_matmul_compose_and_tensor_operator_aliases_have_correct_order_s0_53():
    a, al, ar = _make_channel(variant=0)
    b, bl, br = _make_channel(variant=1)
    sa = _expected_superop(al, ar)
    sb = _expected_superop(bl, br)
    np.testing.assert_allclose(SuperOp(a.dot(b)).data, sa @ sb, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(a @ b).data, sa @ sb, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(a & b).data, sb @ sa, atol=ATOL, rtol=RTOL)
    _assert_channel(a ^ b, [np.kron(lhs, rhs) for lhs in al for rhs in bl])

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info import Kraus, SuperOp
ARITHMETIC_ATOL = 1e-08
ARITHMETIC_RTOL = 1e-08

def _unitary_s1(theta=0.31, phase=0.43):
    c, s = (np.cos(theta), np.sin(theta))
    return np.array([[c, -np.exp(1j * phase) * s], [np.exp(-1j * phase) * s, c]], dtype=complex)

def _make_channel_s1(generalized=False, variant=0):
    gamma = 0.21 + 0.13 * variant
    damping = [np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    before = _unitary_s1(0.27 + 0.07 * variant, -0.63)
    after = _unitary_s1(0.31 + 0.17 * variant, 0.43 + 0.19 * variant)
    left = [after @ operator @ before for operator in damping]
    right = None
    if generalized:
        rotation = _unitary_s1(0.19 + 0.11 * variant, 0.52)
        right = [(0.8 + 0.3j) * rotation @ left[0], (-0.2 + 0.65j) * rotation @ left[1]]
    return (Kraus(left if right is None else (left, right)), left, right)

def _expected_superop_s1(left, right=None):
    right = left if right is None else right
    assert len(left) == len(right)
    output_dim, input_dim = left[0].shape
    result = np.zeros((output_dim ** 2, input_dim ** 2), dtype=complex)
    for lhs, rhs in zip(left, right):
        result += np.kron(rhs.conj(), lhs)
    return result

def _apply_s1(left, matrix, right=None):
    right = left if right is None else right
    assert len(left) == len(right)
    output_dim = left[0].shape[0]
    result = np.zeros((output_dim, output_dim), dtype=complex)
    for lhs, rhs in zip(left, right):
        result += lhs @ matrix @ rhs.conj().T
    return result

def _density_matrix_s1(dim):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = matrix @ matrix.conj().T
    return rho / np.trace(rho)

def _two_qubit_unitary_s1():
    identity = np.eye(2, dtype=complex)
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    s = np.diag([1, 1j])
    cx = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    ry = np.array([[np.cos(0.37 / 2), -np.sin(0.37 / 2)], [np.sin(0.37 / 2), np.cos(0.37 / 2)]], dtype=complex)
    rz = np.diag([np.exp(0.23j / 2), np.exp(-0.23j / 2)])
    return np.kron(identity, rz) @ np.kron(ry, identity) @ cx @ np.kron(s, identity) @ np.kron(identity, h)

def _embed_operator_s1(operator, qargs, num_qubits):
    """Embed using explicit little-endian basis indices."""
    dim = 2 ** num_qubits
    local_dim = 2 ** len(qargs)
    assert operator.shape == (local_dim, local_dim)
    result = np.zeros((dim, dim), dtype=complex)
    target_mask = sum((1 << qubit for qubit in qargs))
    for column in range(dim):
        local_column = sum(((column >> qubit & 1) << index for index, qubit in enumerate(qargs)))
        untouched_bits = column & ~target_mask
        for local_row in range(local_dim):
            row = untouched_bits | sum(((local_row >> index & 1) << qubit for index, qubit in enumerate(qargs)))
            result[row, column] = operator[local_row, local_column]
    return result

@pytest.mark.parametrize('a_generalized', [False, True])
@pytest.mark.parametrize('b_generalized', [False, True])
@pytest.mark.parametrize('subtract', [False, True])
def test_addition_and_subtraction_are_linear_map_arithmetic_s1_1(a_generalized, b_generalized, subtract):
    a, al, ar = _make_channel_s1(a_generalized, variant=0)
    b, bl, br = _make_channel_s1(b_generalized, variant=1)
    sign = -1 if subtract else 1
    expected_superop = _expected_superop_s1(al, ar) + sign * _expected_superop_s1(bl, br)
    result = a - b if subtract else a + b
    np.testing.assert_allclose(SuperOp(result).data, expected_superop, atol=ARITHMETIC_ATOL, rtol=ARITHMETIC_RTOL)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (2,)
    rho = _density_matrix_s1(2)
    actual = result._evolve(rho).data
    np.testing.assert_allclose(actual, _apply_s1(al, rho, ar) + sign * _apply_s1(bl, rho, br), atol=ARITHMETIC_ATOL, rtol=ARITHMETIC_RTOL)
    if not a_generalized and (not b_generalized):
        np.testing.assert_allclose(np.trace(actual), 1 + sign, atol=ARITHMETIC_ATOL, rtol=ARITHMETIC_RTOL)
        assert not result.is_cptp()
        assert bool(result.is_cp()) == (not subtract)

@pytest.mark.parametrize('target', [0, 1])
@pytest.mark.parametrize('subtract', [False, True])
def test_addition_and_subtraction_honor_bound_subsystem_qargs_s1_2(target, subtract):
    base_matrix = _two_qubit_unitary_s1()
    base = Kraus(base_matrix)
    local, local_left, _ = _make_channel_s1()
    lifted = [_embed_operator_s1(operator, [target], 2) for operator in local_left]
    sign = -1 if subtract else 1
    signed_local = -local if subtract else local
    result = base + signed_local([target])
    np.testing.assert_allclose(SuperOp(result).data, _expected_superop_s1([base_matrix]) + sign * _expected_superop_s1(lifted), atol=ARITHMETIC_ATOL, rtol=ARITHMETIC_RTOL)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    rho = _density_matrix_s1(4)
    actual = result._evolve(rho).data
    np.testing.assert_allclose(actual, _apply_s1([base_matrix], rho) + sign * _apply_s1(lifted, rho), atol=ARITHMETIC_ATOL, rtol=ARITHMETIC_RTOL)
    np.testing.assert_allclose(np.trace(actual), 1 + sign, atol=ARITHMETIC_ATOL, rtol=ARITHMETIC_RTOL)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, Operator
from qiskit.quantum_info.operators.channel.kraus import Choi, Instruction, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix

def _qsc_ops(seed, count=2, rows=2, cols=2):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))) / 3 for _ in range(count)]

def _qsc_unitary(seed, dim=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _qsc_rho(seed, dim):
    a = _qsc_ops(seed, count=1, rows=dim, cols=dim)[0]
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _qsc_choi(left, right=None):
    if right is None:
        right = left
    return sum((np.outer(a.ravel(order='F'), b.ravel(order='F').conj()) for a, b in zip(left, right)))

def _qsc_superop(left, right=None):
    if right is None:
        right = left
    return sum((np.kron(b.conj(), a) for a, b in zip(left, right)))

def _qsc_action(left, rho, right=None):
    if right is None:
        right = left
    return sum((a @ rho @ b.conj().T for a, b in zip(left, right)))

def _qsc_assert_map(channel, left, right=None):
    np.testing.assert_allclose(Choi(channel).data, _qsc_choi(left, right), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(channel).data, _qsc_superop(left, right), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('form', ['array', 'nested_list', 'list', 'tuple_none', 'equal_pair'])
def test_qsc_r2_constructor_equivalent_cp_forms_s2_1(form):
    ops = _qsc_ops(100, count=1 if form in ('array', 'nested_list') else 2)
    if form == 'array':
        data = ops[0]
    elif form == 'nested_list':
        data = ops[0].tolist()
    elif form == 'list':
        data = ops
    elif form == 'tuple_none':
        data = (ops, None)
    else:
        data = (ops, [a.copy() for a in ops])
    channel = Kraus(data)
    assert isinstance(channel.data, list)
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (2,)
    _qsc_assert_map(channel, ops)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r2_rectangular_dimensions_conversion_and_action_s2_2(generalized):
    left = _qsc_ops(101, rows=3, cols=2)
    right = _qsc_ops(102, rows=3, cols=2) if generalized else None
    channel = Kraus((left, right), input_dims=(2,), output_dims=(3,))
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    assert isinstance(channel.data, tuple if generalized else list)
    _qsc_assert_map(channel, left, right)
    for representation in (Choi(channel), SuperOp(channel), channel):
        recovered = Kraus(representation)
        assert recovered.input_dims() == (2,)
        assert recovered.output_dims() == (3,)
        _qsc_assert_map(recovered, left, right)
    rho = _qsc_rho(103, 2)
    expected = _qsc_action(left, rho, right)
    actual = SuperOp(channel).data @ rho.ravel(order='F')
    np.testing.assert_allclose(actual.reshape((3, 3), order='F'), expected, rtol=1e-06, atol=1e-07)
    if not generalized:
        np.testing.assert_allclose(channel._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_qsc_r2_rectangular_transformations_and_involutions_s2_3(generalized, operation):
    left = _qsc_ops(110, rows=3, cols=2)
    right = _qsc_ops(111, rows=3, cols=2) if generalized else None
    channel = Kraus((left, right), input_dims=(2,), output_dims=(3,))
    original = _qsc_choi(left, right).copy()
    if operation == 'conjugate':
        transform = lambda a: a.conj()
    elif operation == 'transpose':
        transform = lambda a: a.T
    else:
        transform = lambda a: a.conj().T
    result = getattr(channel, operation)()
    expected_left = [transform(a) for a in left]
    expected_right = None if right is None else [transform(a) for a in right]
    _qsc_assert_map(result, expected_left, expected_right)
    expected_in, expected_out = ((2,), (3,)) if operation == 'conjugate' else ((3,), (2,))
    assert result.input_dims() == expected_in
    assert result.output_dims() == expected_out
    np.testing.assert_allclose(Choi(getattr(result, operation)()).data, original, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel).data, original, rtol=1e-06, atol=1e-07)
    if operation == 'adjoint':
        np.testing.assert_allclose(SuperOp(result).data, _qsc_superop(left, right).conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_composition_all_generalized_branches_s2_4(generalized_a, generalized_b, front):
    al = _qsc_ops(120)
    bl = _qsc_ops(121)
    ar = _qsc_ops(122) if generalized_a else None
    br = _qsc_ops(123) if generalized_b else None
    a, b = (Kraus((al, ar)), Kraus((bl, br)))
    sa, sb = (_qsc_superop(al, ar), _qsc_superop(bl, br))
    assert np.linalg.norm(sa @ sb - sb @ sa) > 0.001
    result = a.compose(b, front=front)
    expected = sa @ sb if front else sb @ sa
    np.testing.assert_allclose(SuperOp(result).data, expected, rtol=1e-06, atol=1e-07)
    rho = _qsc_rho(124, 2)
    if front:
        reference = _qsc_action(al, _qsc_action(bl, rho, br), ar)
    else:
        reference = _qsc_action(bl, _qsc_action(al, rho, ar), br)
    np.testing.assert_allclose((SuperOp(result).data @ rho.ravel(order='F')).reshape((2, 2), order='F'), reference, rtol=1e-06, atol=1e-07)
    _qsc_assert_map(a, al, ar)
    _qsc_assert_map(b, bl, br)

def test_qsc_r2_rectangular_composition_and_operator_coercion_s2_5():
    left = _qsc_ops(130, rows=3, cols=2)
    right = _qsc_ops(131, rows=4, cols=3)
    a = Kraus(left, input_dims=(2,), output_dims=(3,))
    b = Kraus(right, input_dims=(3,), output_dims=(4,))
    result = a.compose(b)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (4,)
    _qsc_assert_map(result, [bop @ aop for bop in right for aop in left])
    u = _qsc_unitary(132)
    square = Kraus(_qsc_ops(133))
    np.testing.assert_allclose(SuperOp(square.compose(u)).data, np.kron(u.conj(), u) @ SuperOp(square).data, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('expand', [False, True])
def test_qsc_r2_tensor_expand_order_and_generalized_pairs_s2_6(generalized_a, generalized_b, expand):
    al, bl = (_qsc_ops(140), _qsc_ops(141))
    ar = _qsc_ops(142) if generalized_a else None
    br = _qsc_ops(143) if generalized_b else None
    a, b = (Kraus((al, ar)), Kraus((bl, br)))
    result = a.expand(b) if expand else a.tensor(b)
    first_l, second_l = (bl, al) if expand else (al, bl)
    first_r, second_r = (br if br is not None else bl, ar if ar is not None else al) if expand else (ar if ar is not None else al, br if br is not None else bl)
    expected_l = [np.kron(x, y) for x in first_l for y in second_l]
    expected_r = [np.kron(x, y) for x in first_r for y in second_r]
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    _qsc_assert_map(result, expected_l, expected_r)
    rho = _qsc_rho(144, 4)
    np.testing.assert_allclose(result._evolve(rho).data, _qsc_action(expected_l, rho, expected_r), rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_expand_raw_matrix_coercion_s2_7():
    ops = _qsc_ops(150)
    u = _qsc_unitary(151)
    channel = Kraus(ops)
    _qsc_assert_map(channel.tensor(u), [np.kron(a, u) for a in ops])
    _qsc_assert_map(channel.expand(u), [np.kron(u, a) for a in ops])
    assert np.linalg.norm(Choi(channel.tensor(u)).data - Choi(channel.expand(u)).data) > 0.001

@pytest.mark.parametrize('qarg', [0, 1])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_subsystem_composition_little_endian_and_front_s2_8(qarg, front):
    full_ops = [np.sqrt(0.31) * _qsc_unitary(160, 4), np.sqrt(0.69) * _qsc_unitary(161, 4)]
    local_ops = [np.sqrt(0.43) * _qsc_unitary(162), np.sqrt(0.57) * _qsc_unitary(163)]
    full, local = (Kraus(full_ops), Kraus(local_ops))
    embedded = [np.kron(np.eye(2), a) if qarg == 0 else np.kron(a, np.eye(2)) for a in local_ops]
    expected = [a @ b for a in full_ops for b in embedded] if front else [b @ a for b in embedded for a in full_ops]
    result = full.compose(local, qargs=[qarg], front=front)
    _qsc_assert_map(result, expected)
    assert result.is_cptp()
    implicit = full.compose(local([qarg]), front=front)
    _qsc_assert_map(implicit, expected)

@pytest.mark.parametrize('qarg', [0, 1])
def test_qsc_r2_subsystem_evolution_complex_mixed_and_entangled_states_s2_9(qarg):
    ops = [np.sqrt(0.27) * _qsc_unitary(170), np.sqrt(0.73) * _qsc_unitary(171)]
    channel = Kraus(ops)
    embedded = [np.kron(np.eye(2), a) if qarg == 0 else np.kron(a, np.eye(2)) for a in ops]
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    for rho in (_qsc_rho(172, 4), np.outer(psi, psi.conj())):
        result = channel._evolve(DensityMatrix(rho), qargs=[qarg])
        expected = _qsc_action(embedded, rho)
        np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(result.data), 1, atol=1e-07)
        np.testing.assert_allclose(result.data, result.data.conj().T, atol=1e-07)
        assert np.linalg.eigvalsh(result.data).min() >= -1e-07

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0, 0.37, 2.1, -0.8, 0.4 + 0.7j, 0.0 + 0j])
def test_qsc_r2_scalar_multiplication_all_paths_s2_10(generalized, scalar):
    left = _qsc_ops(180)
    right = _qsc_ops(181) if generalized else None
    channel = Kraus((left, right))
    original = _qsc_choi(left, right)
    result = channel._multiply(scalar)
    np.testing.assert_allclose(Choi(result).data, scalar * original, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(result).data, scalar * _qsc_superop(left, right), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel).data, original, rtol=1e-06, atol=1e-07)

def test_qsc_r2_addition_subtraction_and_cancellation_s2_11():
    left, right = (_qsc_ops(190), _qsc_ops(191))
    a = Kraus(left)
    b = Kraus((right, _qsc_ops(192)))
    ca, cb = (Choi(a).data.copy(), Choi(b).data.copy())
    for result, expected in ((a + b, ca + cb), (a - b, ca - cb), (a._add(b), ca + cb), (a - a, np.zeros_like(ca)), (a + Choi(b), ca + cb)):
        np.testing.assert_allclose(Choi(result).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(a).data, ca, atol=1e-07)
    np.testing.assert_allclose(Choi(b).data, cb, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_r2_phase_rich_circuit_and_instruction_conversion_s2_12(as_instruction):
    theta, phase = (0.37, 0.73)
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    qc.p(phase, 0)
    qc.global_phase = 0.19
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    u = np.diag([1, np.exp(1j * phase)]) @ ry
    source = qc.to_instruction() if as_instruction else qc
    if as_instruction:
        assert isinstance(source, Instruction)
    channel = Kraus(source)
    _qsc_assert_map(channel, [u])
    assert channel.is_cptp()
    for psi in (np.array([1, 1], dtype=complex) / np.sqrt(2), np.array([1, 1j], dtype=complex) / np.sqrt(2), np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])):
        rho = np.outer(psi, psi.conj())
        np.testing.assert_allclose(channel._evolve(rho).data, u @ rho @ u.conj().T, atol=1e-07)

def test_qsc_r2_operator_conversion_and_explicit_subsystem_metadata_s2_13():
    u = _qsc_unitary(210, 4)
    channel = Kraus(Operator(u, input_dims=(4,), output_dims=(2, 2)))
    assert channel.input_dims() == (4,)
    assert channel.output_dims() == (2, 2)
    _qsc_assert_map(channel, [u])
    rebuilt = Kraus([u], input_dims=(4,), output_dims=(2, 2))
    _qsc_assert_map(rebuilt, [u])
    assert rebuilt.input_dims() == (4,)
    assert rebuilt.output_dims() == (2, 2)

def test_qsc_r2_dimension_and_scalar_error_contracts_s2_14():
    qubit = Kraus(_qsc_unitary(220))
    qutrit = Kraus(np.eye(3))
    two_qubits = Kraus(np.eye(4))
    with pytest.raises(QiskitError):
        qubit._add(qutrit)
    with pytest.raises(QiskitError):
        two_qubits.compose(qubit)
    with pytest.raises(QiskitError):
        two_qubits.compose(qubit, qargs=[0, 1])
    with pytest.raises(QiskitError):
        qubit._evolve(np.eye(3) / 3)
    with pytest.raises(QiskitError, match='other is not a number'):
        qubit._multiply('0.5')
    with pytest.raises(QiskitError):
        Kraus(np.eye(2), input_dims=(3,))
    with pytest.raises(QiskitError):
        Kraus(np.eye(2), output_dims=(3,))

@pytest.mark.parametrize('data, expected', [(np.array([[1, 2j], [3 + 4j, 5]]), True), ([[1, 2j], [3 + 4j, 5]], True), (np.zeros((3, 2)), True), (np.zeros((2, 2, 2)), False), ([1, 2, 3], False), (np.array(2j), False), ([], False)])
def test_qsc_r2_is_matrix_rank_contract_s2_15(data, expected):
    assert bool(_is_matrix(data)) is expected

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus, QiskitError

def _qsc_ops_s3(seed, count=2, rows=2, cols=2):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))) / 3 for _ in range(count)]

def _qsc_unitary_s3(seed, dim=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _qsc_rho_s3(seed, dim):
    a = _qsc_ops_s3(seed, count=1, rows=dim, cols=dim)[0]
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _qsc_action_s3(left, rho, right=None):
    if right is None:
        right = left
    return sum((a @ rho @ b.conj().T for a, b in zip(left, right)))

def test_qsc_r2_cptp_quantitative_completeness_and_tolerances_s3_1():
    gamma = 0.29
    damping = [np.diag([1, np.sqrt(1 - gamma)]).astype(complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    u, v = (_qsc_unitary_s3(200), _qsc_unitary_s3(201))
    ops = [u @ a @ v for a in damping]
    np.testing.assert_allclose(sum((a.conj().T @ a for a in ops)), np.eye(2), atol=1e-12)
    channel = Kraus(ops)
    assert channel.is_cptp()
    rho = _qsc_rho_s3(202, 2)
    np.testing.assert_allclose(channel._evolve(rho).data, _qsc_action_s3(ops, rho), atol=1e-07)
    epsilon = 2e-05
    perturbed = Kraus(np.sqrt(1 + epsilon) * u)
    assert not perturbed.is_cptp(atol=epsilon / 4, rtol=0)
    assert perturbed.is_cptp(atol=2 * epsilon, rtol=0)
    roundoff_atol = 1e-12
    assert not perturbed.is_cptp(atol=roundoff_atol, rtol=epsilon / 4)
    assert perturbed.is_cptp(atol=roundoff_atol, rtol=2 * epsilon)
    assert not Kraus([0.7 * u]).is_cptp()
    assert not Kraus((ops, [a * (0.8 + 0.1j) for a in ops])).is_cptp()
    isometry = _qsc_unitary_s3(203, 3)[:, :2]
    rectangular = Kraus(isometry)
    assert rectangular.is_cptp()
    np.testing.assert_allclose(rectangular._evolve(rho).data, isometry @ rho @ isometry.conj().T, atol=1e-07)

@pytest.mark.parametrize('data, expected_errors', [([], QiskitError), ((), QiskitError), (([], None), QiskitError), ([np.eye(2), np.eye(3)], (QiskitError, ValueError)), (([np.eye(2), np.eye(3)], None), (QiskitError, ValueError)), (([np.eye(2)], [np.eye(3)]), (QiskitError, ValueError))])
def test_qsc_r2_invalid_constructor_contract_s3_2(data, expected_errors):
    with pytest.raises(expected_errors):
        Kraus(data)
