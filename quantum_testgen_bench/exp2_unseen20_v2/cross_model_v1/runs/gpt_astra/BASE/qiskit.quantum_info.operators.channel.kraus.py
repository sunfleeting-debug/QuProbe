# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Choi, Instruction, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix
ATOL = 2e-10
RTOL = 2e-10

def _unitary(dim, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return np.linalg.qr(matrix)[0]

def _density(dim, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = matrix @ matrix.conj().T
    return rho / np.trace(rho)

def _damping(gamma=0.27):
    return [np.diag([1.0, np.sqrt(1.0 - gamma)]).astype(complex), np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)]

def _random_operators(generalized=False, output_dim=2, input_dim=2, seed=42):
    rng = np.random.default_rng(seed)

    def matrices():
        return [(rng.normal(size=(output_dim, input_dim)) + 1j * rng.normal(size=(output_dim, input_dim))) / (2.0 * np.sqrt(input_dim)) for _ in range(2)]
    return (matrices(), matrices() if generalized else None)

def _make_channel(left, right=None, **kwargs):
    return Kraus(left if right is None else (left, right), **kwargs)

def _action(left, rho, right=None):
    right = left if right is None else right
    result = np.zeros((left[0].shape[0], left[0].shape[0]), dtype=complex)
    for a, b in zip(left, right):
        result += a @ rho @ b.conj().T
    return result

def _supermatrix(left, right=None):
    right = left if right is None else right
    output_dim, input_dim = left[0].shape
    result = np.zeros((output_dim ** 2, input_dim ** 2), dtype=complex)
    for a, b in zip(left, right):
        result += np.kron(b.conj(), a)
    return result

def _choimatrix(left, right=None):
    right = left if right is None else right
    size = left[0].size
    result = np.zeros((size, size), dtype=complex)
    for a, b in zip(left, right):
        result += np.outer(a.ravel(order='F'), b.ravel(order='F').conj())
    return result

def _assert_data(channel, left, right=None):
    data = channel.data
    if right is None:
        assert isinstance(data, list)
        actual_parts = [data]
        expected_parts = [left]
    else:
        assert isinstance(data, tuple)
        assert len(data) == 2
        actual_parts = data
        expected_parts = (left, right)
    for actual, expected in zip(actual_parts, expected_parts):
        assert len(actual) == len(expected)
        for actual_matrix, expected_matrix in zip(actual, expected):
            assert np.issubdtype(actual_matrix.dtype, np.complexfloating)
            np.testing.assert_allclose(actual_matrix, expected_matrix, atol=ATOL, rtol=RTOL)

def _assert_channel(channel, left, right=None):
    output_dim, input_dim = left[0].shape
    assert channel.dim == (input_dim, output_dim)
    np.testing.assert_allclose(SuperOp(channel).data, _supermatrix(left, right), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(Choi(channel).data, _choimatrix(left, right), atol=ATOL, rtol=RTOL)
    rho = _density(input_dim)
    np.testing.assert_allclose(channel._evolve(rho).data, _action(left, rho, right), atol=ATOL, rtol=RTOL)

def _embed_local(operator, qargs, num_qubits):
    """Independent little-endian embedding, including permuted qargs."""
    dim = 1 << num_qubits
    local_dim = 1 << len(qargs)
    assert operator.shape == (local_dim, local_dim)
    result = np.zeros((dim, dim), dtype=complex)
    target_mask = sum((1 << qubit for qubit in qargs))
    for column in range(dim):
        local_column = sum(((column >> qubit & 1) << position for position, qubit in enumerate(qargs)))
        untouched = column & ~target_mask
        for local_row in range(local_dim):
            row = untouched
            for position, qubit in enumerate(qargs):
                row |= (local_row >> position & 1) << qubit
            result[row, column] = operator[local_row, local_column]
    return result

@pytest.mark.parametrize('data, expected', [(np.eye(2), True), ([[1, 1j], [-1j, 2]], True), (((1, 0), (0, 1)), True), (np.zeros((3, 2)), True), ([[], []], True), ([], False), ((), False), (np.array(3), False), (np.zeros(3), False), (np.zeros((2, 2, 2)), False), ([np.eye(2)], False), (([np.eye(2)], None), False)])
def test_is_matrix_classifies_rank_two_inputs_s0_1(data, expected):
    assert _is_matrix(data) is expected

@pytest.mark.parametrize('container', ['array', 'list', 'tuple'])
def test_constructor_accepts_single_complex_matrix_s0_2(container):
    matrix = np.array([[1 + 2j, -0.3j], [0.7 - 0.2j, -1]], dtype=complex)
    if container == 'list':
        data = matrix.tolist()
    elif container == 'tuple':
        data = tuple((tuple(row) for row in matrix.tolist()))
    else:
        data = matrix
    channel = Kraus(data)
    _assert_data(channel, [matrix])
    _assert_channel(channel, [matrix])
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (2,)
    assert channel.num_qubits == 1

@pytest.mark.parametrize('tuple_form', [False, True])
def test_constructor_accepts_multiple_standard_kraus_operators_s0_3(tuple_form):
    left = _damping()
    channel = Kraus((left, None) if tuple_form else left)
    _assert_data(channel, left)
    _assert_channel(channel, left)
    assert channel.is_cptp()

@pytest.mark.parametrize('perturbation', [0.0, 1e-11])
def test_constructor_collapses_equal_or_allclose_generalized_sides_s0_4(perturbation):
    left = _damping()
    right = [matrix + perturbation * (1 + 1j) for matrix in left]
    channel = Kraus((left, right))
    _assert_data(channel, left)
    _assert_channel(channel, left)
    assert channel.is_cptp()

def test_constructor_preserves_genuinely_generalized_complex_map_s0_5():
    left, right = _random_operators(generalized=True)
    channel = Kraus((left, right))
    _assert_data(channel, left, right)
    _assert_channel(channel, left, right)
    assert not channel.is_cptp()
    assert not channel.is_cptp(atol=1000000.0, rtol=1000000.0)

@pytest.mark.parametrize('output_dim,input_dim,output_dims,input_dims,num_qubits', [(4, 4, (2, 2), (2, 2), 2), (3, 3, (3,), (3,), None), (4, 2, (2, 2), (2,), None), (2, 3, (2,), (3,), None)])
def test_constructor_infers_square_rectangular_and_qudit_dimensions_s0_6(output_dim, input_dim, output_dims, input_dims, num_qubits):
    left, _ = _random_operators(output_dim=output_dim, input_dim=input_dim)
    channel = Kraus(left)
    assert channel.input_dims() == input_dims
    assert channel.output_dims() == output_dims
    assert channel.num_qubits == num_qubits
    _assert_channel(channel, left)

def test_constructor_respects_explicit_subsystem_dimensions_s0_7():
    matrix = _unitary(4)
    channel = Kraus(matrix, input_dims=(4,), output_dims=(2, 2))
    assert channel.input_dims() == (4,)
    assert channel.output_dims() == (2, 2)
    assert channel.output_dims([1, 0]) == (2, 2)
    _assert_channel(channel, [matrix])

@pytest.mark.parametrize('kwargs', [{'input_dims': (3,)}, {'output_dims': (3,)}, {'input_dims': (2, 2)}, {'output_dims': (2, 2)}])
def test_constructor_rejects_dimensions_inconsistent_with_matrix_s0_8(kwargs):
    with pytest.raises(QiskitError):
        Kraus(np.eye(2), **kwargs)

@pytest.mark.parametrize('data', [[], (), (1, 2, 3), ([np.eye(2)],), ([], None), np.zeros(2), np.zeros((2, 2, 2)), object()])
def test_constructor_rejects_invalid_input_forms_s0_9(data):
    with pytest.raises(QiskitError):
        Kraus(data)

@pytest.mark.parametrize('data', [[np.eye(2), np.eye(3)], ([np.eye(2), np.eye(3)], None), ([np.eye(2)], [np.eye(2), np.eye(3)])])
def test_constructor_rejects_inconsistent_operator_dimensions_s0_10(data):
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(data)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('representation', ['kraus', 'superop', 'choi'])
def test_constructor_converts_channel_representations_without_changing_map_s0_11(generalized, representation):
    left, right = _random_operators(generalized=generalized, output_dim=4, input_dim=2)
    original = _make_channel(left, right, input_dims=(2,), output_dims=(4,))
    source = {'kraus': lambda: original, 'superop': lambda: SuperOp(original), 'choi': lambda: Choi(original)}[representation]()
    converted = Kraus(source)
    assert converted.input_dims() == (2,)
    assert converted.output_dims() == (4,)
    _assert_channel(converted, left, right)

def test_constructor_converts_operator_and_to_operator_recovers_unitary_s0_12():
    matrix = _unitary(4)
    operator = Kraus(matrix).to_operator()
    converted = Kraus(operator)
    np.testing.assert_allclose(operator.data, matrix, atol=ATOL, rtol=RTOL)
    _assert_channel(converted, [matrix])
    np.testing.assert_allclose(converted.to_operator().data, matrix, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_constructor_converts_entangling_circuit_and_instruction_s0_13(as_instruction):
    theta = 0.37
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.p(theta, 1)
    circuit.cx(0, 1)
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    phase = np.diag([1, np.exp(1j * theta)])
    cx = np.eye(4, dtype=complex)[:, [0, 3, 2, 1]]
    expected = cx @ np.kron(phase, hadamard)
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    _assert_channel(channel, [expected])
    assert channel.is_cptp()
    assert channel.input_dims() == (2, 2)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_constructor_handles_reset_as_nonunitary_circuit_s0_14(as_instruction):
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.reset(0)
    reset = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    _assert_channel(channel, reset)
    assert channel.is_cptp()
    np.testing.assert_allclose(channel._evolve(_density(2)).data, np.diag([1, 0]), atol=ATOL, rtol=RTOL)

def test_constructor_rejects_measurement_and_undefined_instruction_s0_15():
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(QiskitError):
        Kraus(circuit)
    with pytest.raises(QiskitError):
        Kraus(Instruction('undefined_channel_instruction', 1, 0, []))

@pytest.mark.parametrize('noisy', [False, True])
def test_to_instruction_round_trip_preserves_complete_channel_s0_16(noisy):
    left = _damping() if noisy else [_unitary(2)]
    channel = Kraus(left)
    instruction = channel.to_instruction()
    assert instruction.num_qubits == 1
    assert instruction.num_clbits == 0
    _assert_channel(Kraus(instruction), left)

def test_nonphysical_channels_cannot_be_exported_as_instructions_s0_17():
    channels = [Kraus(0.5 * np.eye(2)), Kraus(([np.eye(2)], [1j * np.eye(2)]))]
    for channel in channels:
        with pytest.raises(QiskitError):
            channel.to_instruction()

def test_noisy_channel_cannot_be_converted_to_single_operator_s0_18():
    with pytest.raises(QiskitError):
        Kraus(_damping()).to_operator()

def test_cptp_completeness_and_complex_state_conservation_s0_19():
    left = _damping(0.31)
    channel = Kraus(left)
    completeness = sum((matrix.conj().T @ matrix for matrix in left))
    np.testing.assert_allclose(completeness, np.eye(2), atol=ATOL, rtol=RTOL)
    assert channel.is_cp()
    assert channel.is_tp()
    assert channel.is_cptp()
    rho = _density(2)
    evolved = channel._evolve(rho).data
    np.testing.assert_allclose(evolved, _action(left, rho), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(evolved, evolved.conj().T, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.trace(evolved), 1.0, atol=ATOL, rtol=RTOL)
    assert np.linalg.eigvalsh(evolved).min() >= -ATOL

def test_completely_positive_trace_decreasing_channel_is_not_cptp_s0_20():
    left = [0.6 * _unitary(2)]
    channel = Kraus(left)
    assert channel.is_cp()
    assert not channel.is_tp()
    assert not channel.is_cptp()
    np.testing.assert_allclose(np.trace(channel._evolve(_density(2)).data), 0.36, atol=ATOL, rtol=RTOL)

def test_cptp_accepts_rectangular_isometry_s0_21():
    isometry = _unitary(3)[:, :2]
    channel = Kraus(isometry)
    assert channel.dim == (2, 3)
    assert channel.is_cptp()
    np.testing.assert_allclose(isometry.conj().T @ isometry, np.eye(2), atol=ATOL, rtol=RTOL)
    _assert_channel(channel, [isometry])

def test_rectangular_qutrit_to_qubit_channel_preserves_trace_s0_22():
    left = [np.array([[1, 0, 0], [0, 1, 0]], dtype=complex), np.array([[0, 0, 1], [0, 0, 0]], dtype=complex)]
    channel = Kraus(left)
    rho = _density(3)
    expected = np.array([[rho[0, 0] + rho[2, 2], rho[0, 1]], [rho[1, 0], rho[1, 1]]])
    evolved = channel._evolve(rho)
    assert channel.is_cptp()
    assert channel.input_dims() == (3,)
    assert channel.output_dims() == (2,)
    assert evolved.dims() == (2,)
    np.testing.assert_allclose(evolved.data, expected, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.trace(evolved.data), 1, atol=ATOL, rtol=RTOL)
    assert np.linalg.eigvalsh(evolved.data).min() >= -ATOL

def test_cptp_honors_absolute_and_relative_tolerances_s0_23():
    error = 5e-06
    channel = Kraus(np.sqrt(1 + error) * np.eye(2))
    assert channel.is_cptp(atol=2 * error, rtol=0)
    assert not channel.is_cptp(atol=error / 4, rtol=0)
    assert channel.is_cptp(atol=0, rtol=2 * error)
    assert not channel.is_cptp(atol=0, rtol=error / 4)
    assert channel.is_cptp() == channel.is_cptp(atol=channel.atol, rtol=channel.rtol)

def test_transpose_map_is_trace_preserving_but_not_completely_positive_s0_24():
    transpose_superop = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    channel = Kraus(SuperOp(transpose_superop))
    assert isinstance(channel.data, tuple)
    assert channel.is_tp()
    assert not channel.is_cp()
    assert not channel.is_cptp()
    np.testing.assert_allclose(SuperOp(channel).data, transpose_superop, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.linalg.eigvalsh(Choi(channel).data), [-1, 1, 1, 1], atol=ATOL, rtol=RTOL)
    rho = _density(2)
    np.testing.assert_allclose(channel._evolve(rho).data, rho.T, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_complex_rectangular_transformations_s0_25(generalized, operation):
    left, right = _random_operators(generalized=generalized, output_dim=3, input_dim=2)
    channel = _make_channel(left, right)
    transform = {'conjugate': lambda matrix: matrix.conj(), 'transpose': lambda matrix: matrix.T, 'adjoint': lambda matrix: matrix.conj().T}[operation]
    expected_left = [transform(matrix) for matrix in left]
    expected_right = None if right is None else [transform(matrix) for matrix in right]
    result = getattr(channel, operation)()
    assert result is not channel
    _assert_data(result, expected_left, expected_right)
    _assert_channel(result, expected_left, expected_right)
    if operation == 'conjugate':
        assert result.input_dims() == (2,)
        assert result.output_dims() == (3,)
    else:
        assert result.input_dims() == (3,)
        assert result.output_dims() == (2,)
    twice = getattr(result, operation)()
    _assert_data(twice, left, right)
    assert twice.input_dims() == channel.input_dims()
    assert twice.output_dims() == channel.output_dims()
    _assert_data(channel, left, right)

@pytest.mark.parametrize('generalized', [False, True])
def test_adjoint_satisfies_hilbert_schmidt_duality_s0_26(generalized):
    left, right = _random_operators(generalized=generalized, output_dim=3, input_dim=2)
    channel = _make_channel(left, right)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    y = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    right_effective = left if right is None else right
    adjoint_y = _action([matrix.conj().T for matrix in left], y, [matrix.conj().T for matrix in right_effective])
    np.testing.assert_allclose(np.vdot(y, _action(left, x, right)), np.vdot(adjoint_y, x), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(channel.adjoint()).data, _supermatrix(left, right).conj().T, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(channel.transpose().conjugate()).data, SuperOp(channel.adjoint()).data, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('front', [False, True])
def test_compose_all_standard_and_generalized_branches_s0_27(generalized_a, generalized_b, front):
    al, ar = _random_operators(generalized=generalized_a, seed=42)
    bl, br = _random_operators(generalized=generalized_b, seed=43)
    a = _make_channel(al, ar)
    b = _make_channel(bl, br)
    outer_l, inner_l = (al, bl) if front else (bl, al)
    outer_r, inner_r = (al if ar is None else ar, bl if br is None else br) if front else (bl if br is None else br, al if ar is None else ar)
    expected_left = [outer @ inner for outer in outer_l for inner in inner_l]
    expected_right = None if ar is None and br is None else [outer @ inner for outer in outer_r for inner in inner_r]
    result = a.compose(b, front=front)
    _assert_data(result, expected_left, expected_right)
    _assert_channel(result, expected_left, expected_right)
    expected_super = _supermatrix(al, ar) @ _supermatrix(bl, br) if front else _supermatrix(bl, br) @ _supermatrix(al, ar)
    np.testing.assert_allclose(SuperOp(result).data, expected_super, atol=ATOL, rtol=RTOL)
    _assert_data(a, al, ar)
    _assert_data(b, bl, br)

@pytest.mark.parametrize('front', [False, True])
def test_compose_rectangular_channels_tracks_input_and_output_dimensions_s0_28(front):
    a = _unitary(3)[:, :2]
    b = _unitary(3, seed=43)[:2, :]
    result = Kraus(a).compose(Kraus(b), front=front)
    expected = a @ b if front else b @ a
    expected_dims = (3,) if front else (2,)
    _assert_data(result, [expected])
    _assert_channel(result, [expected])
    assert result.input_dims() == expected_dims
    assert result.output_dims() == expected_dims

@pytest.mark.parametrize('front', [False, True])
def test_compose_converts_raw_matrix_operand_s0_29(front):
    left = _damping()
    matrix = _unitary(2)
    expected = [operator @ matrix for operator in left] if front else [matrix @ operator for operator in left]
    _assert_channel(Kraus(left).compose(matrix, front=front), expected)

@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('qargs', [[0], [1], [1, 0]])
@pytest.mark.parametrize('implicit_qargs', [False, True])
def test_compose_subsystems_obeys_order_and_explicit_or_attached_qargs_s0_30(front, qargs, implicit_qargs):
    global_matrix = _unitary(4)
    local_dim = 1 << len(qargs)
    local_unitary = _unitary(local_dim, seed=43)
    local_left = [matrix @ local_unitary for matrix in _damping()] if local_dim == 2 else [np.kron(matrix, np.eye(2)) @ local_unitary for matrix in _damping()]
    embedded = [_embed_local(matrix, qargs, 2) for matrix in local_left]
    expected = [global_matrix @ matrix for matrix in embedded] if front else [matrix @ global_matrix for matrix in embedded]
    base = Kraus(global_matrix)
    local = Kraus(local_left)
    result = base.compose(local(qargs), front=front) if implicit_qargs else base.compose(local, qargs=qargs, front=front)
    _assert_channel(result, expected)
    assert result.is_cptp()
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

@pytest.mark.parametrize('front', [False, True])
def test_compose_rejects_incompatible_dimensions_s0_31(front):
    with pytest.raises(QiskitError):
        Kraus(np.eye(2)).compose(Kraus(np.eye(3)), front=front)
    with pytest.raises(QiskitError):
        Kraus(np.eye(4)).compose(Kraus(np.eye(2)), qargs=[0, 1], front=front)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_tensor_and_expand_all_generalized_branches_and_dimension_order_s0_32(generalized_a, generalized_b, operation):
    al, ar = _random_operators(generalized=generalized_a, output_dim=3, input_dim=2, seed=42)
    bl, br = _random_operators(generalized=generalized_b, seed=43)
    a = _make_channel(al, ar)
    b = _make_channel(bl, br)
    if operation == 'tensor':
        first_l, second_l = (al, bl)
        first_r, second_r = (ar, br)
        first, second = (a, b)
    else:
        first_l, second_l = (bl, al)
        first_r, second_r = (br, ar)
        first, second = (b, a)
    expected_left = [np.kron(x, y) for x in first_l for y in second_l]
    expected_right = None
    if ar is not None or br is not None:
        first_r = first_l if first_r is None else first_r
        second_r = second_l if second_r is None else second_r
        expected_right = [np.kron(x, y) for x in first_r for y in second_r]
    result = getattr(a, operation)(b)
    _assert_data(result, expected_left, expected_right)
    _assert_channel(result, expected_left, expected_right)
    assert result.input_dims() == second.input_dims() + first.input_dims()
    assert result.output_dims() == second.output_dims() + first.output_dims()
    _assert_data(a, al, ar)
    _assert_data(b, bl, br)

@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_tensor_and_expand_convert_raw_matrix_operands_s0_33(operation):
    left = _damping()
    matrix = _unitary(2)
    expected = [np.kron(operator, matrix) for operator in left] if operation == 'tensor' else [np.kron(matrix, operator) for operator in left]
    result = getattr(Kraus(left), operation)(matrix)
    _assert_channel(result, expected)
    assert result.is_cptp()
    assert result.num_qubits == 2

@pytest.mark.parametrize('qarg', [0, 1])
@pytest.mark.parametrize('subtract', [False, True])
def test_add_and_subtract_honor_attached_subsystem_qargs_s0_34(qarg, subtract):
    matrix = _unitary(4)
    local_left = _damping()
    embedded = [_embed_local(operator, [qarg], 2) for operator in local_left]
    base = Kraus(matrix)
    local = Kraus(local_left)([qarg])
    result = base - local if subtract else base + local
    sign = -1 if subtract else 1
    np.testing.assert_allclose(SuperOp(result).data, _supermatrix([matrix]) + sign * _supermatrix(embedded), atol=ATOL, rtol=RTOL)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

def test_convex_mixture_is_cptp_and_exact_subtraction_is_zero_map_s0_35():
    a = Kraus(_damping())
    b = Kraus(_unitary(2))
    weight = 0.37
    mixture = weight * a + (1 - weight) * b
    assert mixture.is_cptp()
    assert np.linalg.eigvalsh(Choi(mixture).data).min() >= -ATOL
    np.testing.assert_allclose(SuperOp(mixture).data, weight * _supermatrix(_damping()) + (1 - weight) * _supermatrix([_unitary(2)]), atol=ATOL, rtol=RTOL)
    zero = a - a
    np.testing.assert_allclose(SuperOp(zero).data, np.zeros((4, 4)), atol=ATOL)
    np.testing.assert_allclose(zero._evolve(_density(2)).data, 0, atol=ATOL)
    assert zero.is_cp()
    assert not zero.is_tp()
    assert not zero.is_cptp()

@pytest.mark.parametrize('subtract', [False, True])
def test_add_and_subtract_reject_incompatible_dimensions_s0_36(subtract):
    a = Kraus(np.eye(2))
    b = Kraus(np.eye(3))
    with pytest.raises(QiskitError):
        if subtract:
            a - b
        else:
            a + b

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0, 0.25, 2, -0.4, 1j, 0.3 - 0.7j, 2 + 0j])
def test_scalar_multiplication_scales_the_map_not_its_amplitudes_s0_37(generalized, scalar):
    left, right = _random_operators(generalized=generalized, output_dim=3, input_dim=2)
    channel = _make_channel(left, right)
    expected = scalar * _supermatrix(left, right)
    for result in (channel * scalar, scalar * channel):
        assert result.input_dims() == channel.input_dims()
        assert result.output_dims() == channel.output_dims()
        np.testing.assert_allclose(SuperOp(result).data, expected, atol=ATOL, rtol=RTOL)
        np.testing.assert_allclose(result._evolve(_density(2)).data, scalar * _action(left, _density(2), right), atol=ATOL, rtol=RTOL)
        if not isinstance(scalar, complex) and scalar >= 0:
            scale = np.sqrt(scalar)
            _assert_data(result, [scale * matrix for matrix in left], None if right is None else [scale * matrix for matrix in right])
    _assert_data(channel, left, right)

@pytest.mark.parametrize('invalid_scalar', ['invalid', None, [], object()])
def test_multiply_rejects_nonnumeric_scalars_s0_38(invalid_scalar):
    with pytest.raises(QiskitError, match='not a number'):
        Kraus(np.eye(2))._multiply(invalid_scalar)

def test_division_and_negation_have_expected_linear_action_s0_39():
    channel = Kraus(_damping())
    expected = _supermatrix(_damping())
    np.testing.assert_allclose(SuperOp(channel / 2).data, expected / 2, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(SuperOp(-channel).data, -expected, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('as_vector', [False, True])
@pytest.mark.parametrize('qarg', [0, 1])
def test_evolve_entangled_state_has_correct_damping_probabilities_s0_40(as_vector, qarg):
    gamma = 0.29
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    state = bell if as_vector else np.outer(bell, bell.conj())
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 0.5
    expected[3, 3] = (1 - gamma) / 2
    expected[0, 3] = expected[3, 0] = np.sqrt(1 - gamma) / 2
    decayed_index = 2 if qarg == 0 else 1
    expected[decayed_index, decayed_index] = gamma / 2
    result = Kraus(_damping(gamma))._evolve(state, qargs=[qarg])
    assert result.dims() == (2, 2)
    np.testing.assert_allclose(result.data, expected, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.linalg.eigvalsh(result.data), [0, 0, gamma / 2, 1 - gamma / 2], atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.trace(result.data @ result.data), 1 - gamma + gamma ** 2 / 2, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('qargs', [[2, 0], [0, 2]])
def test_evolve_noncontiguous_three_qubit_subsystems_and_spectator_s0_41(qargs):
    rho = _density(8)
    unitary = _unitary(4, seed=43)
    left = [np.kron(matrix, np.eye(2)) @ unitary for matrix in _damping(0.41)]
    embedded = [_embed_local(matrix, qargs, 3) for matrix in left]
    result = Kraus(left)._evolve(rho, qargs=qargs)
    expected = _action(embedded, rho)
    assert result.dims() == (2, 2, 2)
    np.testing.assert_allclose(result.data, expected, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.trace(result.data), 1, atol=ATOL, rtol=RTOL)
    assert np.linalg.eigvalsh(result.data).min() >= -ATOL
    for row in range(2):
        for column in range(2):
            matrix_unit = np.zeros((2, 2), dtype=complex)
            matrix_unit[row, column] = 1
            observable = _embed_local(matrix_unit, [1], 3)
            np.testing.assert_allclose(np.trace(observable @ result.data), np.trace(observable @ rho), atol=ATOL, rtol=RTOL)

def test_evolve_rejects_incompatible_state_and_subsystem_dimensions_s0_42():
    with pytest.raises(QiskitError):
        Kraus(_damping())._evolve(np.eye(3) / 3)
    with pytest.raises(QiskitError):
        Kraus(np.eye(4))._evolve(np.eye(4) / 4, qargs=[0])
    with pytest.raises(QiskitError):
        Kraus(np.eye(2))._evolve(np.ones((2, 3)))

@pytest.mark.parametrize('generalized', [False, True])
def test_copy_has_independent_operator_storage_s0_43(generalized):
    left, right = _random_operators(generalized=generalized)
    original = _make_channel(left, right)
    copied = original.copy()
    _assert_data(copied, left, right)
    original_parts = [original.data] if right is None else original.data
    copied_parts = [copied.data] if right is None else copied.data
    for original_part, copied_part in zip(original_parts, copied_parts):
        for original_matrix, copied_matrix in zip(original_part, copied_part):
            assert not np.shares_memory(original_matrix, copied_matrix)
        copied_part[0][0, 0] += 3 - 2j
    _assert_data(original, left, right)
    assert not np.allclose(SuperOp(copied).data, _supermatrix(left, right), atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('exponent', [-1, 0, 1, 3])
def test_integer_powers_agree_with_independent_superoperator_matrix_power_s0_44(exponent):
    matrix = _unitary(2)
    channel = Kraus(matrix)
    expected = np.linalg.matrix_power(_supermatrix([matrix]), exponent)
    result = channel.power(exponent)
    np.testing.assert_allclose(SuperOp(result).data, expected, atol=ATOL, rtol=RTOL)
    assert result.is_cptp()

def test_composition_and_tensor_operator_overloads_have_correct_order_s0_45():
    a = _unitary(2)
    b = _unitary(2, seed=43)
    channel_a = Kraus(a)
    channel_b = Kraus(b)
    _assert_channel(channel_a & channel_b, [b @ a])
    _assert_channel(channel_a @ channel_b, [a @ b])
    _assert_channel(channel_a.dot(channel_b), [a @ b])
    _assert_channel(channel_a ^ channel_b, [np.kron(a, b)])

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info import Kraus, SuperOp

@pytest.mark.parametrize('representation', ['kraus', 'superop', 'raw_choi', 'operator'])
@pytest.mark.parametrize('subtract', [False, True])
def test_add_and_subtract_channels_and_nonchannel_operands_s1_1(representation, subtract):
    atol = 2e-10
    rtol = 2e-10
    gamma = 0.27
    left = [np.diag([1.0, np.sqrt(1.0 - gamma)]).astype(complex), np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)]
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    unitary = np.linalg.qr(matrix)[0]
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    other_channel = Kraus(unitary)
    unitary_vector = unitary.ravel(order='F')
    operand = {'kraus': lambda: other_channel, 'superop': lambda: SuperOp(other_channel), 'raw_choi': lambda: np.outer(unitary_vector, unitary_vector.conj()), 'operator': lambda: other_channel.to_operator()}[representation]()
    sign = -1 if subtract else 1
    result = Kraus(left) - operand if subtract else Kraus(left) + operand
    expected_supermatrix = sum((np.kron(operator.conj(), operator) for operator in left)) + sign * np.kron(unitary.conj(), unitary)
    np.testing.assert_allclose(SuperOp(result).data, expected_supermatrix, atol=atol, rtol=rtol)
    expected_evolved = sum((operator @ rho @ operator.conj().T for operator in left)) + sign * unitary @ rho @ unitary.conj().T
    actual_evolved = result._evolve(rho).data
    np.testing.assert_allclose(actual_evolved, expected_evolved, atol=atol, rtol=rtol)
    diagonal_scale = np.abs(np.diag(expected_evolved)).sum()
    trace_atol = rho.shape[0] * atol + rtol * diagonal_scale + 8 * np.finfo(float).eps * max(1.0, diagonal_scale)
    np.testing.assert_allclose(np.trace(actual_evolved), 1 + sign, atol=trace_atol, rtol=0.0)
