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

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel.kraus import Choi, Instruction, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix

def _qsc_ops(seed, count, output_dim=2, input_dim=2):
    rng = np.random.default_rng(seed)
    scale = np.sqrt(count * output_dim * input_dim)
    return [(rng.normal(size=(output_dim, input_dim)) + 1j * rng.normal(size=(output_dim, input_dim))) / scale for _ in range(count)]

def _qsc_unitary(seed, dim=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_density(seed, dim=2):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _qsc_superop(left, right=None):
    right = left if right is None else right
    return sum((np.kron(b.conj(), a) for a, b in zip(left, right)))

def _qsc_choi(left, right=None):
    right = left if right is None else right
    return sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))

def _qsc_apply(left, rho, right=None):
    right = left if right is None else right
    return sum((a @ rho @ b.conj().T for a, b in zip(left, right)))

def _qsc_assert_channel(channel, left, right=None):
    assert channel.dim == (left[0].shape[1], left[0].shape[0])
    np.testing.assert_allclose(SuperOp(channel).data, _qsc_superop(left, right), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel).data, _qsc_choi(left, right), rtol=1e-06, atol=1e-07)

def _qsc_damping_ops():
    gamma = 0.37
    u = _qsc_unitary(101)
    v = _qsc_unitary(102)
    canonical = [np.diag([1.0, np.sqrt(1.0 - gamma)]), np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]])]
    return [u @ k @ v for k in canonical]

def _qsc_embed_qubit(op, qubit):
    return np.kron(np.eye(2), op) if qubit == 0 else np.kron(op, np.eye(2))

@pytest.mark.parametrize('data, expected', [(np.eye(2, dtype=complex), True), (np.ones((3, 2), dtype=complex), True), ([[1 + 2j, 3], [4j, 5 - 1j]], True), (((1, 2, 3), (4, 5, 6)), True), (np.array([1 + 1j, 2 - 3j]), False), (np.ones((2, 2, 2)), False), ([np.eye(2), np.eye(2)], False), ([], False), (np.array(0.37 + 0.73j), False)])
def test_qsc_r1_is_matrix_distinguishes_matrices_from_kraus_collections_s2_1(data, expected):
    assert _is_matrix(data) is expected

@pytest.mark.parametrize('encoding', ['array', 'list', 'tuple', 'operator'])
def test_qsc_r1_single_rectangular_operator_constructor_s2_2(encoding):
    a = _qsc_ops(103, 1, 3, 2)[0]
    if encoding == 'array':
        data = a.copy()
    elif encoding == 'list':
        data = a.tolist()
    elif encoding == 'tuple':
        data = tuple((tuple(row) for row in a.tolist()))
    else:
        data = Operator(a, input_dims=(2,), output_dims=(3,))
    channel = Kraus(data)
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    _qsc_assert_channel(channel, [a])
    _qsc_assert_channel(Kraus(channel.data), [a])

@pytest.mark.parametrize('encoding', ['list', 'tuple_none', 'equal_generalized_pair', 'generalized'])
def test_qsc_r1_multikraus_constructor_and_public_data_semantics_s2_3(encoding):
    left = _qsc_ops(104, 2, 3, 2)
    right = None
    if encoding == 'list':
        data = left
    elif encoding == 'tuple_none':
        data = (left, None)
    elif encoding == 'equal_generalized_pair':
        data = (left, [a.copy() for a in left])
    else:
        right = _qsc_ops(105, 2, 3, 2)
        data = (left, right)
    channel = Kraus(data, input_dims=(2,), output_dims=(3,))
    _qsc_assert_channel(channel, left, right)
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    if right is None:
        assert isinstance(channel.data, list)
        assert len(channel.data) == 2
    else:
        assert isinstance(channel.data, tuple)
        assert tuple((len(part) for part in channel.data)) == (2, 2)
    _qsc_assert_channel(Kraus(channel.data), left, right)

def test_qsc_r1_explicit_subsystem_dimensions_preserve_the_linear_map_s2_4():
    left = _qsc_ops(106, 2, 4, 4)
    automatic = Kraus(left)
    explicit = Kraus(left, input_dims=(4,), output_dims=(2, 2))
    assert automatic.input_dims() == (2, 2)
    assert automatic.output_dims() == (2, 2)
    assert explicit.input_dims() == (4,)
    assert explicit.output_dims() == (2, 2)
    _qsc_assert_channel(automatic, left)
    _qsc_assert_channel(explicit, left)

@pytest.mark.parametrize('input_dims, output_dims', [((3,), (3,)), ((2,), (2,)), ((2, 2), (3,))])
def test_qsc_r1_constructor_rejects_inconsistent_dimension_metadata_s2_5(input_dims, output_dims):
    a = _qsc_ops(109, 1, 3, 2)[0]
    with pytest.raises(QiskitError):
        Kraus(a, input_dims=input_dims, output_dims=output_dims)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('representation', ['choi', 'superop', 'kraus'])
def test_qsc_r1_representation_conversion_round_trip_s2_6(generalized, representation):
    left = _qsc_ops(110, 2, 3, 4)
    right = _qsc_ops(111, 2, 3, 4) if generalized else None
    dims = {'input_dims': (2, 2), 'output_dims': (3,)}
    if representation == 'choi':
        source = Choi(_qsc_choi(left, right), **dims)
    elif representation == 'superop':
        source = SuperOp(_qsc_superop(left, right), **dims)
    else:
        source = Kraus((left, right), **dims)
    channel = Kraus(source)
    assert channel.input_dims() == (2, 2)
    assert channel.output_dims() == (3,)
    _qsc_assert_channel(channel, left, right)
    round_trip = Kraus(SuperOp(Kraus(Choi(channel))))
    assert round_trip.input_dims() == (2, 2)
    assert round_trip.output_dims() == (3,)
    _qsc_assert_channel(round_trip, left, right)

def test_qsc_r1_cptp_completeness_trace_positivity_and_kraus_gauge_s2_7():
    left = _qsc_damping_ops()
    channel = Kraus(left)
    completeness = sum((k.conj().T @ k for k in left))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)
    assert channel.is_cptp()
    _qsc_assert_channel(channel, left)
    mixing = _qsc_unitary(112)
    mixed = [sum((mixing[i, j] * left[j] for j in range(len(left)))) for i in range(len(left))]
    equivalent = Kraus(mixed)
    assert equivalent.is_cptp()
    _qsc_assert_channel(equivalent, left)
    choi = Choi(channel).data
    np.testing.assert_allclose(choi, choi.conj().T, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh(choi).min() >= -1e-07
    for seed in (113, 114):
        rho = _qsc_density(seed)
        actual = channel._evolve(rho).data
        np.testing.assert_allclose(actual, _qsc_apply(left, rho), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(actual), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-06, atol=1e-07)
        assert np.linalg.eigvalsh(actual).min() >= -1e-07
    non_tp = Kraus([1.11 * k for k in left])
    assert not non_tp.is_cptp()
    _qsc_assert_channel(non_tp, [1.11 * k for k in left])

def test_qsc_r1_cptp_absolute_and_relative_tolerance_boundaries_s2_8():
    delta = 5e-05
    a = np.diag([np.sqrt(1.0 + delta) * np.exp(0.37j), np.exp(0.73j)])
    channel = Kraus(a)
    np.testing.assert_allclose(a.conj().T @ a, np.diag([1.0 + delta, 1.0]), rtol=1e-12, atol=1e-12)
    assert not channel.is_cptp()
    assert not channel.is_cptp(atol=1e-08, rtol=0.0)
    assert not channel.is_cptp(atol=0.0, rtol=1e-08)
    assert channel.is_cptp(atol=0.0001, rtol=0.0)
    assert channel.is_cptp(atol=0.0, rtol=0.0001)
    _qsc_assert_channel(channel, [a])

def test_qsc_r1_generalized_complex_phase_map_is_not_cptp_s2_9():
    u = _qsc_unitary(115)
    phase = np.exp(0.43j)
    channel = Kraus(([u], [phase * u]))
    assert not channel.is_cptp()
    _qsc_assert_channel(channel, [u], [phase * u])
    np.testing.assert_allclose(Choi(channel).data, phase.conjugate() * _qsc_choi([u]), rtol=1e-06, atol=1e-07)
    assert np.linalg.norm(Choi(channel).data - Choi(channel).data.conj().T) > 0.1

@pytest.mark.parametrize('state_kind', ['vector_array', 'statevector', 'density_array', 'density_matrix'])
def test_qsc_r1_evolve_complex_pure_and_mixed_states_s2_10(state_kind):
    left = _qsc_damping_ops()
    channel = Kraus(left)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    if state_kind in ('vector_array', 'statevector'):
        rho = np.outer(psi, psi.conj())
        state = psi.copy() if state_kind == 'vector_array' else Statevector(psi)
    else:
        rho = _qsc_density(116)
        state = rho.copy() if state_kind == 'density_array' else DensityMatrix(rho)
    result = channel._evolve(state)
    assert isinstance(result, DensityMatrix)
    assert result.dims() == (2,)
    np.testing.assert_allclose(result.data, _qsc_apply(left, rho), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)
    _qsc_assert_channel(channel, left)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r1_evolve_rectangular_general_linear_maps_s2_11(generalized):
    left = _qsc_ops(117, 2, 3, 2)
    right = _qsc_ops(118, 2, 3, 2) if generalized else None
    rho = _qsc_density(119)
    original = rho.copy()
    channel = Kraus((left, right), input_dims=(2,), output_dims=(3,))
    result = channel._evolve(DensityMatrix(rho))
    assert result.dims() == (3,)
    np.testing.assert_allclose(result.data, _qsc_apply(left, rho, right), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho, original, rtol=0, atol=0)

@pytest.mark.parametrize('qubit', [0, 1])
def test_qsc_r1_evolve_subsystem_respects_little_endian_qubit_order_s2_12(qubit):
    left = _qsc_damping_ops()
    rho = _qsc_density(120, 4)
    embedded = [_qsc_embed_qubit(k, qubit) for k in left]
    expected = _qsc_apply(embedded, rho)
    wrong_qubit = _qsc_apply([_qsc_embed_qubit(k, 1 - qubit) for k in left], rho)
    assert np.linalg.norm(expected - wrong_qubit) > 0.001
    result = Kraus(left)._evolve(DensityMatrix(rho), qargs=[qubit])
    assert result.dims() == (2, 2)
    np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('qargs', [(0, 1), (1, 0)])
def test_qsc_r1_evolve_permuted_two_qubit_qargs_s2_13(qargs):
    left = _qsc_ops(121, 2, 4, 4)
    rho = _qsc_density(122, 4)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    embedded = left if qargs == (0, 1) else [swap @ k @ swap for k in left]
    result = Kraus(left)._evolve(rho, qargs=list(qargs))
    np.testing.assert_allclose(result.data, _qsc_apply(embedded, rho), rtol=1e-06, atol=1e-07)
    assert np.linalg.norm(_qsc_apply(left, rho) - _qsc_apply([swap @ k @ swap for k in left], rho)) > 0.001

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('output_dim', [2, 3])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_qsc_r1_nontrivial_conjugate_transpose_and_adjoint_s2_14(generalized, output_dim, operation):
    left = _qsc_ops(123, 2, output_dim, 2)
    right = _qsc_ops(124, 2, output_dim, 2) if generalized else None
    channel = Kraus((left, right))
    original_superop = _qsc_superop(left, right)

    def transform(a):
        if operation == 'conjugate':
            return a.conj()
        if operation == 'transpose':
            return a.T
        return a.conj().T
    expected_left = [transform(a) for a in left]
    expected_right = None if right is None else [transform(b) for b in right]
    result = getattr(channel, operation)()
    _qsc_assert_channel(result, expected_left, expected_right)
    expected_superop = {'conjugate': original_superop.conj(), 'transpose': original_superop.T, 'adjoint': original_superop.conj().T}[operation]
    np.testing.assert_allclose(SuperOp(result).data, expected_superop, rtol=1e-06, atol=1e-07)
    if output_dim == 2:
        assert np.linalg.norm(expected_superop - original_superop) > 0.001
    if operation == 'conjugate':
        assert result.input_dims() == channel.input_dims()
        assert result.output_dims() == channel.output_dims()
    else:
        assert result.input_dims() == channel.output_dims()
        assert result.output_dims() == channel.input_dims()
    _qsc_assert_channel(getattr(result, operation)(), left, right)
    _qsc_assert_channel(channel, left, right)
    np.testing.assert_allclose(Choi(channel.conjugate().transpose()).data, Choi(channel.adjoint()).data, rtol=1e-06, atol=1e-07)
    if operation == 'adjoint':
        x = _qsc_density(125, 2)
        y = _qsc_density(126, output_dim)
        np.testing.assert_allclose(np.vdot(_qsc_apply(left, x, right), y), np.vdot(x, result._evolve(y).data), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r1_compose_all_standard_and_generalized_combinations_s2_15(generalized_a, generalized_b, front):
    al = _qsc_ops(127, 2)
    ar = _qsc_ops(128, 2) if generalized_a else None
    bl = _qsc_ops(129, 3)
    br = _qsc_ops(130, 3) if generalized_b else None
    a, b = (Kraus((al, ar)), Kraus((bl, br)))
    ar_effective = al if ar is None else ar
    br_effective = bl if br is None else br
    if front:
        expected_left = [x @ y for x in al for y in bl]
        expected_right = [x @ y for x in ar_effective for y in br_effective]
    else:
        expected_left = [x @ y for x in bl for y in al]
        expected_right = [x @ y for x in br_effective for y in ar_effective]
    result = a.compose(b, front=front)
    _qsc_assert_channel(result, expected_left, expected_right)
    sa, sb = (_qsc_superop(al, ar), _qsc_superop(bl, br))
    assert np.linalg.norm(sa @ sb - sb @ sa) > 0.001
    np.testing.assert_allclose(SuperOp(result).data, sa @ sb if front else sb @ sa, rtol=1e-06, atol=1e-07)
    _qsc_assert_channel(a, al, ar)
    _qsc_assert_channel(b, bl, br)

@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('other_kind', ['operator', 'superop'])
def test_qsc_r1_compose_converts_non_kraus_inputs_s2_16(front, other_kind):
    al = _qsc_ops(131, 2)
    b = _qsc_unitary(132)
    other = Operator(b) if other_kind == 'operator' else SuperOp(Operator(b))
    expected = [a @ b if front else b @ a for a in al]
    _qsc_assert_channel(Kraus(al).compose(other, front=front), expected)

def test_qsc_r1_rectangular_composition_propagates_input_and_output_subsystems_s2_17():
    al, ar = (_qsc_ops(133, 2, 3, 2), _qsc_ops(134, 2, 3, 2))
    bl, br = (_qsc_ops(135, 2, 4, 3), _qsc_ops(136, 2, 4, 3))
    a = Kraus((al, ar), input_dims=(2,), output_dims=(3,))
    b = Kraus((bl, br), input_dims=(3,), output_dims=(2, 2))
    expected_left = [y @ x for y in bl for x in al]
    expected_right = [y @ x for y in br for x in ar]
    for result in (a.compose(b), b.compose(a, front=True)):
        assert result.input_dims() == (2,)
        assert result.output_dims() == (2, 2)
        _qsc_assert_channel(result, expected_left, expected_right)
    with pytest.raises(QiskitError):
        b.compose(a)
    with pytest.raises(QiskitError):
        a.compose(b, front=True)

@pytest.mark.parametrize('qubit', [0, 1])
@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r1_compose_explicit_and_inferred_subsystem_qargs_s2_18(qubit, front, generalized):
    al = _qsc_ops(137, 2, 4, 4)
    ar = _qsc_ops(138, 2, 4, 4) if generalized else None
    bl = _qsc_ops(139, 2)
    br = _qsc_ops(140, 2) if generalized else None
    a, b = (Kraus((al, ar)), Kraus((bl, br)))
    embedded_left = [_qsc_embed_qubit(k, qubit) for k in bl]
    embedded_right = [_qsc_embed_qubit(k, qubit) for k in (bl if br is None else br)]
    ar_effective = al if ar is None else ar
    if front:
        left = [x @ y for x in al for y in embedded_left]
        right = [x @ y for x in ar_effective for y in embedded_right]
    else:
        left = [y @ x for y in embedded_left for x in al]
        right = [y @ x for y in embedded_right for x in ar_effective]
    explicit = a.compose(b, qargs=[qubit], front=front)
    inferred = a.compose(b([qubit]), front=front)
    for result in (explicit, inferred):
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)
        _qsc_assert_channel(result, left, right)

def test_qsc_r1_compose_reversed_two_qubit_qargs_s2_19():
    al = _qsc_ops(141, 2, 4, 4)
    bl = _qsc_ops(142, 2, 4, 4)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    reordered = [swap @ b @ swap for b in bl]
    for front in (False, True):
        expected = [a @ b for a in al for b in reordered] if front else [b @ a for b in reordered for a in al]
        result = Kraus(al).compose(Kraus(bl), qargs=[1, 0], front=front)
        _qsc_assert_channel(result, expected)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_qsc_r1_tensor_expand_generalized_rectangular_maps_s2_20(generalized_a, generalized_b, operation):
    al = _qsc_ops(143, 2, 3, 2)
    ar = _qsc_ops(144, 2, 3, 2) if generalized_a else None
    bl = _qsc_ops(145, 2)
    br = _qsc_ops(146, 2) if generalized_b else None
    a, b = (Kraus((al, ar)), Kraus((bl, br)))
    ar_effective, br_effective = (al if ar is None else ar, bl if br is None else br)
    if operation == 'tensor':
        left = [np.kron(x, y) for x in al for y in bl]
        right = [np.kron(x, y) for x in ar_effective for y in br_effective]
        output_dims = (2, 3)
    else:
        left = [np.kron(y, x) for y in bl for x in al]
        right = [np.kron(y, x) for y in br_effective for x in ar_effective]
        output_dims = (3, 2)
    result = getattr(a, operation)(b)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == output_dims
    _qsc_assert_channel(result, left, right)
    rho = _qsc_density(147, 4)
    np.testing.assert_allclose(result._evolve(rho).data, _qsc_apply(left, rho, right), rtol=1e-06, atol=1e-07)
    _qsc_assert_channel(a, al, ar)
    _qsc_assert_channel(b, bl, br)

@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_qsc_r1_tensor_expand_convert_operator_inputs_s2_21(operation):
    left = _qsc_ops(148, 2)
    u = _qsc_unitary(149)
    expected = [np.kron(k, u) if operation == 'tensor' else np.kron(u, k) for k in left]
    result = getattr(Kraus(left), operation)(Operator(u))
    _qsc_assert_channel(result, expected)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('sign', [1, -1])
def test_qsc_r1_add_subtract_channels_as_linear_maps_s2_22(generalized_a, generalized_b, sign):
    al, bl = (_qsc_ops(150, 2), _qsc_ops(151, 2))
    ar = _qsc_ops(152, 2) if generalized_a else None
    br = _qsc_ops(153, 2) if generalized_b else None
    a, b = (Kraus((al, ar)), Kraus((bl, br)))
    result = a + b if sign == 1 else a - b
    left = al + [sign * k for k in bl]
    right = (al if ar is None else ar) + (bl if br is None else br)
    _qsc_assert_channel(result, left, right)
    np.testing.assert_allclose(Choi(result).data, _qsc_choi(al, ar) + sign * _qsc_choi(bl, br), rtol=1e-06, atol=1e-07)
    _qsc_assert_channel(a, al, ar)
    _qsc_assert_channel(b, bl, br)

@pytest.mark.parametrize('sign', [1, -1])
def test_qsc_r1_add_subtract_non_channel_operator_s2_23(sign):
    left = _qsc_ops(154, 2)
    u = _qsc_unitary(155)
    channel = Kraus(left)
    result = channel + Operator(u) if sign == 1 else channel - Operator(u)
    _qsc_assert_channel(result, left + [sign * u], left + [u])

@pytest.mark.parametrize('qubit', [0, 1])
@pytest.mark.parametrize('sign', [1, -1])
def test_qsc_r1_add_subtract_channels_with_inferred_qargs_s2_24(qubit, sign):
    left = _qsc_ops(156, 2, 4, 4)
    local = _qsc_damping_ops()
    embedded = [_qsc_embed_qubit(k, qubit) for k in local]
    channel = Kraus(left)
    other = Kraus(local)([qubit])
    result = channel + other if sign == 1 else channel - other
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    _qsc_assert_channel(result, left + [sign * k for k in embedded], left + embedded)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0.0, 0.37, 2.25, -0.41, 0.23 + 0.61j, 0.5j, complex(0.37, 0)])
def test_qsc_r1_scalar_multiplication_preserves_complex_linear_semantics_s2_25(generalized, scalar):
    left = _qsc_ops(157, 2, 3, 2)
    right = _qsc_ops(158, 2, 3, 2) if generalized else None
    channel = Kraus((left, right))
    effective_right = left if right is None else right
    for result in (channel * scalar, scalar * channel):
        assert result.input_dims() == (2,)
        assert result.output_dims() == (3,)
        _qsc_assert_channel(result, [scalar * k for k in left], effective_right)
        np.testing.assert_allclose(SuperOp(result).data, scalar * _qsc_superop(left, right), rtol=1e-06, atol=1e-07)
    _qsc_assert_channel(channel, left, right)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r1_rectangular_channel_covariance_under_complex_basis_changes_s2_26(generalized):
    left = _qsc_ops(159, 2, 3, 2)
    right = _qsc_ops(160, 2, 3, 2) if generalized else None
    vin, vout = (_qsc_unitary(161, 2), _qsc_unitary(162, 3))
    rho = _qsc_density(163)
    transformed_left = [vout @ k @ vin.conj().T for k in left]
    transformed_right = None if right is None else [vout @ k @ vin.conj().T for k in right]
    transformed = Kraus((transformed_left, transformed_right))
    actual = transformed._evolve(vin @ rho @ vin.conj().T).data
    expected = vout @ _qsc_apply(left, rho, right) @ vout.conj().T
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    _qsc_assert_channel(transformed, transformed_left, transformed_right)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_r1_phase_rich_asymmetric_circuit_conversion_s2_27(as_instruction):
    circuit = QuantumCircuit(2)
    circuit.global_phase = 0.19
    circuit.rx(0.37, 0)
    circuit.ry(0.73, 1)
    circuit.p(0.29, 0)
    circuit.cx(0, 1)
    circuit.rz(-0.41, 1)
    circuit.t(0)
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    rx = np.cos(0.37 / 2) * identity - 1j * np.sin(0.37 / 2) * x
    ry = np.array([[np.cos(0.73 / 2), -np.sin(0.73 / 2)], [np.sin(0.73 / 2), np.cos(0.73 / 2)]])
    phase = np.diag([1.0, np.exp(0.29j)])
    rz = np.diag([np.exp(0.41j / 2), np.exp(-0.41j / 2)])
    t = np.diag([1.0, np.exp(1j * np.pi / 4)])
    cx = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    u = np.exp(0.19j) * np.kron(identity, t) @ np.kron(rz, identity) @ cx @ np.kron(identity, phase) @ np.kron(ry, identity) @ np.kron(identity, rx)
    source = circuit.to_instruction() if as_instruction else circuit
    channel = Kraus(source)
    assert channel.is_cptp()
    _qsc_assert_channel(channel, [u])
    rho = _qsc_density(164, 4)
    expected = u @ rho @ u.conj().T
    actual = channel._evolve(rho).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    for observable in (np.kron(identity, y), np.kron(y, identity), np.kron(x, y), np.kron(y, y)):
        np.testing.assert_allclose(np.trace(observable @ actual), np.trace(u.conj().T @ observable @ u @ rho), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_r1_nonunitary_reset_circuit_conversion_s2_28(as_instruction):
    circuit = QuantumCircuit(1)
    circuit.ry(0.73, 0)
    circuit.p(0.37, 0)
    circuit.reset(0)
    circuit.rx(0.41, 0)
    circuit.p(-0.29, 0)
    ry = np.array([[np.cos(0.73 / 2), -np.sin(0.73 / 2)], [np.sin(0.73 / 2), np.cos(0.73 / 2)]])
    rx = np.array([[np.cos(0.41 / 2), -1j * np.sin(0.41 / 2)], [-1j * np.sin(0.41 / 2), np.cos(0.41 / 2)]])
    before = np.diag([1, np.exp(0.37j)]) @ ry
    after = np.diag([1, np.exp(-0.29j)]) @ rx
    reset_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    expected_ops = [after @ k @ before for k in reset_ops]
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    assert channel.is_cptp()
    _qsc_assert_channel(channel, expected_ops)
    prepared = after[:, 0]
    projector = np.outer(prepared, prepared.conj())
    for seed in (165, 166):
        np.testing.assert_allclose(channel._evolve(_qsc_density(seed)).data, projector, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bare_reset_instruction_has_exact_channel_action_s2_29():
    channel = Kraus(Instruction('reset', 1, 0, []))
    expected_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    assert channel.is_cptp()
    _qsc_assert_channel(channel, expected_ops)
    np.testing.assert_allclose(channel._evolve(_qsc_density(167)).data, np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('operation', ['compose', 'add', 'subtract', 'evolve'])
def test_qsc_r1_dimension_mismatch_contracts_s2_30(operation):
    channel = Kraus(_qsc_ops(168, 2))
    other = Kraus(_qsc_unitary(169, 3))
    with pytest.raises(QiskitError):
        if operation == 'compose':
            channel.compose(other)
        elif operation == 'add':
            channel + other
        elif operation == 'subtract':
            channel - other
        else:
            channel._evolve(_qsc_density(170, 3))

@pytest.mark.parametrize('scalar', ['invalid', None, [0.37]])
def test_qsc_r1_multiply_rejects_non_numbers_without_mutating_channel_s2_31(scalar):
    left = _qsc_ops(171, 2)
    channel = Kraus(left)
    with pytest.raises(QiskitError, match='other is not a number'):
        channel._multiply(scalar)
    _qsc_assert_channel(channel, left)

@pytest.mark.parametrize('source_kind', ['measurement', 'undefined_instruction'])
def test_qsc_r1_constructor_rejects_non_channel_instructions_s2_32(source_kind):
    if source_kind == 'measurement':
        source = QuantumCircuit(1, 1)
        source.ry(0.37, 0)
        source.measure(0, 0)
    else:
        source = Instruction('qsc_undefined_instruction', 1, 0, [])
    with pytest.raises(QiskitError):
        Kraus(source)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus, QiskitError

def _qsc_ops_s3(seed, count, output_dim=2, input_dim=2):
    rng = np.random.default_rng(seed)
    scale = np.sqrt(count * output_dim * input_dim)
    return [(rng.normal(size=(output_dim, input_dim)) + 1j * rng.normal(size=(output_dim, input_dim))) / scale for _ in range(count)]

@pytest.mark.parametrize('case, message', [('empty_list', 'Invalid input for Kraus channel'), ('empty_tuple', 'Invalid input for Kraus channel'), ('empty_left', 'Invalid input for Kraus channel'), ('three_dimensional_array', 'Invalid input for Kraus channel'), ('unequal_list_shapes', 'Kraus operators are different dimensions'), ('unequal_left_shapes', 'Kraus operators are different dimensions'), ('unequal_right_shapes', 'Kraus operators are different dimensions')])
def test_qsc_r1_constructor_rejects_invalid_collections_s3_1(case, message):
    a = _qsc_ops_s3(107, 1)[0]
    b = _qsc_ops_s3(108, 1, 3, 2)[0]
    cases = {'empty_list': [], 'empty_tuple': (), 'empty_left': ([], None), 'three_dimensional_array': np.ones((2, 2, 2)), 'unequal_list_shapes': [a, b], 'unequal_left_shapes': ([a, b], None), 'unequal_right_shapes': ([a, a], [a, b])}
    expected_errors = (QiskitError, ValueError) if case == 'unequal_right_shapes' else QiskitError
    with pytest.raises(expected_errors) as exc_info:
        Kraus(cases[case])
    error_message = str(exc_info.value)
    if isinstance(exc_info.value, QiskitError):
        assert message in error_message
    else:
        assert 'setting an array element with a sequence' in error_message
        assert 'inhomogeneous shape' in error_message

# === Segment 4 ===
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel.kraus import Choi, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix

@pytest.mark.parametrize('form', ['array', 'nested_list', 'nested_tuple', 'list', 'tuple_none', 'tuple_equal', 'operator'])
def test_qsc_r2_single_rectangular_operator_constructor_forms_s4_1(form):
    matrix = np.array([[0.21 + 0.37j, -0.43 + 0.19j], [0.51 - 0.23j, 0.17 + 0.61j], [-0.29 + 0.41j, 0.73 - 0.11j]])
    if form == 'array':
        data = matrix
    elif form == 'nested_list':
        data = matrix.tolist()
    elif form == 'nested_tuple':
        data = tuple((tuple(row) for row in matrix))
    elif form == 'list':
        data = [matrix]
    elif form == 'tuple_none':
        data = ([matrix], None)
    elif form == 'tuple_equal':
        data = ([matrix], [matrix.copy()])
    else:
        data = Operator(matrix)
    channel = Kraus(data)
    vector = matrix.reshape(-1, order='F')
    expected_choi = np.outer(vector, vector.conj())
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    assert_allclose(SuperOp(channel).data, np.kron(matrix.conj(), matrix), rtol=1e-06, atol=1e-07)
    result = channel._evolve(rho)
    assert result.dims() == (3,)
    assert_allclose(result.data, matrix @ rho @ matrix.conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('representation', ['kraus', 'choi', 'superop'])
def test_qsc_r2_representation_roundtrips_preserve_map_and_subsystem_dimensions_s4_2(generalized, representation):
    rng = np.random.default_rng(4201)
    z = rng.normal(size=(8, 4)) + 1j * rng.normal(size=(8, 4))
    isometry, _ = np.linalg.qr(z)
    left = [isometry[:4], isometry[4:]]
    right = [0.2 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in left] if generalized else left
    source = Kraus((left, right) if generalized else left, input_dims=(4,), output_dims=(2, 2))
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    expected_superop = sum((np.kron(b.conj(), a) for a, b in zip(left, right)))
    if representation == 'kraus':
        converted = Kraus(source)
    elif representation == 'choi':
        converted = Kraus(Choi(source))
    else:
        converted = Kraus(SuperOp(source))
    assert converted.input_dims() == (4,)
    assert converted.output_dims() == (2, 2)
    assert_allclose(Choi(converted).data, expected_choi, rtol=1e-06, atol=1e-07)
    assert_allclose(SuperOp(converted).data, expected_superop, rtol=1e-06, atol=1e-07)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    expected_output = sum((a @ rho @ b.conj().T for a, b in zip(left, right)))
    result = converted._evolve(DensityMatrix(rho, dims=(4,)))
    assert result.dims() == (2, 2)
    assert_allclose(result.data, expected_output, rtol=1e-06, atol=1e-07)
    if generalized:
        assert not converted.is_cptp()
    else:
        assert converted.is_cptp()
        assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r2_unitary_kraus_index_mixing_preserves_channel_s4_3(generalized):
    rng = np.random.default_rng(4202)
    left = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)] if generalized else left
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    mixing, _ = np.linalg.qr(z)
    mixed_left = [sum((mixing[i, j] * left[j] for j in range(2))) for i in range(2)]
    mixed_right = [sum((mixing[i, j] * right[j] for j in range(2))) for i in range(2)]
    original = Kraus((left, right) if generalized else left)
    mixed = Kraus((mixed_left, mixed_right) if generalized else mixed_left)
    expected = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    assert_allclose(Choi(original).data, expected, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(mixed).data, expected, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(Kraus(SuperOp(mixed))).data, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_qsc_r2_rectangular_transformations_and_involutions_s4_4(generalized, operation):
    rng = np.random.default_rng(4203)
    left = [0.25 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    right = [0.25 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)] if generalized else left
    channel = Kraus((left, right) if generalized else left)
    original_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    if operation == 'conjugate':
        transformed_left = [a.conj() for a in left]
        transformed_right = [b.conj() for b in right]
        input_dims, output_dims = ((2,), (3,))
    elif operation == 'transpose':
        transformed_left = [a.T for a in left]
        transformed_right = [b.T for b in right]
        input_dims, output_dims = ((3,), (2,))
    else:
        transformed_left = [a.conj().T for a in left]
        transformed_right = [b.conj().T for b in right]
        input_dims, output_dims = ((3,), (2,))
    result = getattr(channel, operation)()
    expected = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(transformed_left, transformed_right)))
    assert result.input_dims() == input_dims
    assert result.output_dims() == output_dims
    assert_allclose(Choi(result).data, expected, rtol=1e-06, atol=1e-07)
    assert_allclose(SuperOp(result).data, sum((np.kron(b.conj(), a) for a, b in zip(transformed_left, transformed_right))), rtol=1e-06, atol=1e-07)
    recovered = getattr(result, operation)()
    assert recovered.input_dims() == (2,)
    assert recovered.output_dims() == (3,)
    assert_allclose(Choi(recovered).data, original_choi, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel).data, original_choi, rtol=1e-06, atol=1e-07)
    if operation == 'adjoint':
        x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        y = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        image_x = sum((a @ x @ b.conj().T for a, b in zip(left, right)))
        adjoint_y = (SuperOp(result).data @ y.reshape(-1, order='F')).reshape((2, 2), order='F')
        assert_allclose(np.trace(y.conj().T @ image_x), np.trace(adjoint_y.conj().T @ x), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('state_kind', ['plus', 'plus_i', 'phase_statevector', 'mixed'])
def test_qsc_r2_evolution_matches_density_matrix_formula_and_y_expectation_s4_5(state_kind):
    rng = np.random.default_rng(4204)
    z = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    isometry, _ = np.linalg.qr(z)
    operators = [isometry[:2], isometry[2:]]
    channel = Kraus(operators)
    if state_kind == 'mixed':
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state = DensityMatrix(rho)
    else:
        if state_kind == 'plus':
            psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
        elif state_kind == 'plus_i':
            psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
        else:
            psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
        rho = np.outer(psi, psi.conj())
        state = Statevector(psi) if state_kind == 'phase_statevector' else psi
    expected = sum((k @ rho @ k.conj().T for k in operators))
    result = channel._evolve(state)
    pauli_y = np.array([[0, -1j], [1j, 0]])
    assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)
    assert_allclose(result.data, result.data.conj().T, rtol=1e-06, atol=1e-07)
    assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh(result.data).min() >= -1e-07
    assert_allclose(np.trace(result.data @ pauli_y), np.trace(expected @ pauli_y), rtol=1e-06, atol=1e-07)
    assert_allclose(SuperOp(channel)._evolve(state).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_cptp_rectangular_completeness_and_tolerance_boundaries_s4_6():
    rng = np.random.default_rng(4205)
    z = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    isometry, _ = np.linalg.qr(z)
    operators = [isometry[:3], isometry[3:]]
    channel = Kraus(operators)
    assert_allclose(sum((k.conj().T @ k for k in operators)), np.eye(2), rtol=1e-06, atol=1e-07)
    assert channel.is_cptp()
    assert channel.is_cptp(atol=1e-12, rtol=1e-12)
    assert not Kraus([0.8 * k for k in operators]).is_cptp()
    epsilon = 2e-06
    diagonal = np.sqrt(1 + epsilon) * np.diag(np.exp(1j * np.array([0.37, 0.91])))
    near_tp = Kraus(diagonal)
    assert_allclose(diagonal.conj().T @ diagonal, (1 + epsilon) * np.eye(2), rtol=1e-12, atol=1e-12)
    assert not near_tp.is_cptp(atol=epsilon / 2, rtol=0)
    assert near_tp.is_cptp(atol=2 * epsilon, rtol=0)
    assert not near_tp.is_cptp(atol=0, rtol=epsilon / 2)
    assert near_tp.is_cptp(atol=0, rtol=2 * epsilon)

def test_qsc_r2_generalized_trace_preserving_transposition_is_not_completely_positive_s4_7():
    rng = np.random.default_rng(4206)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    unitary, _ = np.linalg.qr(z)
    left, right = ([], [])
    for i in range(2):
        for j in range(2):
            matrix_unit = np.zeros((2, 2), dtype=complex)
            matrix_unit[i, j] = 1
            left.append(unitary @ matrix_unit)
            right.append(unitary @ matrix_unit.T)
    channel = Kraus((left, right))
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    expected_output = unitary @ rho.T @ unitary.conj().T
    assert not channel.is_cptp()
    assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    assert_allclose(np.linalg.eigvalsh(Choi(channel).data), [-1, 1, 1, 1], rtol=1e-06, atol=1e-07)
    assert_allclose(channel._evolve(rho).data, expected_output, rtol=1e-06, atol=1e-07)
    assert_allclose(np.trace(expected_output), 1.0, rtol=1e-06, atol=1e-07)
    recovered = Kraus(Choi(channel))
    assert not recovered.is_cptp()
    assert_allclose(Choi(recovered).data, expected_choi, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a,generalized_b', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_rectangular_composition_order_and_generalized_pairing_s4_8(generalized_a, generalized_b, front):
    rng = np.random.default_rng(4207)
    a_left = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    b_left = [0.3 * (rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))) for _ in range(3)]
    a_right = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in a_left] if generalized_a else a_left
    b_right = [0.3 * (rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))) for _ in b_left] if generalized_b else b_left
    a = Kraus((a_left, a_right) if generalized_a else a_left)
    b = Kraus((b_left, b_right) if generalized_b else b_left)
    sa = sum((np.kron(r.conj(), l) for l, r in zip(a_left, a_right)))
    sb = sum((np.kron(r.conj(), l) for l, r in zip(b_left, b_right)))
    result = a.compose(b, front=front)
    expected_superop = sa @ sb if front else sb @ sa
    dimension = 3 if front else 2
    assert result.input_dims() == (dimension,)
    assert result.output_dims() == (dimension,)
    assert_allclose(SuperOp(result).data, expected_superop, rtol=1e-06, atol=1e-07)
    x = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    rho = x @ x.conj().T
    rho /= np.trace(rho)
    if front:
        intermediate = sum((l @ rho @ r.conj().T for l, r in zip(b_left, b_right)))
        expected_output = sum((l @ intermediate @ r.conj().T for l, r in zip(a_left, a_right)))
    else:
        intermediate = sum((l @ rho @ r.conj().T for l, r in zip(a_left, a_right)))
        expected_output = sum((l @ intermediate @ r.conj().T for l, r in zip(b_left, b_right)))
    assert_allclose(result._evolve(rho).data, expected_output, rtol=1e-06, atol=1e-07)
    assert_allclose(SuperOp(a).data, sa, rtol=1e-06, atol=1e-07)
    assert_allclose(SuperOp(b).data, sb, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('target', [0, 1])
@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('implicit_qargs', [False, True])
def test_qsc_r2_subsystem_composition_little_endian_order_and_tagged_qargs_s4_9(target, front, implicit_qargs):
    rng = np.random.default_rng(4208)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, _ = np.linalg.qr(z)
    left = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    base = Kraus(unitary)
    local = Kraus((left, right))
    embedded_left = [np.kron(np.eye(2), k) if target == 0 else np.kron(k, np.eye(2)) for k in left]
    embedded_right = [np.kron(np.eye(2), k) if target == 0 else np.kron(k, np.eye(2)) for k in right]
    products_left = [unitary @ k if front else k @ unitary for k in embedded_left]
    products_right = [unitary @ k if front else k @ unitary for k in embedded_right]
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(products_left, products_right)))
    if implicit_qargs:
        result = base.compose(local([target]), front=front)
    else:
        result = base.compose(local, qargs=[target], front=front)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    assert_allclose(Choi(result).data, expected_choi, rtol=1e-06, atol=1e-07)
    psi = np.array([0.2 + 0.1j, 0.3 - 0.4j, -0.1 + 0.5j, 0.6 + 0.2j])
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    expected_output = sum((a @ rho @ b.conj().T for a, b in zip(products_left, products_right)))
    assert_allclose(result._evolve(rho).data, expected_output, rtol=1e-06, atol=1e-07)
    local_expected = sum((a @ rho @ b.conj().T for a, b in zip(embedded_left, embedded_right)))
    local_result = local._evolve(DensityMatrix(rho), qargs=[target])
    assert local_result.dims() == (2, 2)
    assert_allclose(local_result.data, local_expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a,generalized_b', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_qsc_r2_tensor_and_expand_generalized_maps_have_correct_factor_order_s4_10(generalized_a, generalized_b, operation):
    rng = np.random.default_rng(4209)
    a_left = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    b_left = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)]
    a_right = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in a_left] if generalized_a else a_left
    b_right = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in b_left] if generalized_b else b_left
    a = Kraus((a_left, a_right) if generalized_a else a_left)
    b = Kraus((b_left, b_right) if generalized_b else b_left)
    if operation == 'tensor':
        left = [np.kron(x, y) for x in a_left for y in b_left]
        right = [np.kron(x, y) for x in a_right for y in b_right]
    else:
        left = [np.kron(y, x) for y in b_left for x in a_left]
        right = [np.kron(y, x) for y in b_right for x in a_right]
    expected_choi = sum((np.outer(x.reshape(-1, order='F'), y.reshape(-1, order='F').conj()) for x, y in zip(left, right)))
    result = getattr(a, operation)(b)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    assert_allclose(Choi(result).data, expected_choi, rtol=1e-06, atol=1e-07)
    x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = x @ x.conj().T
    rho /= np.trace(rho)
    expected_output = sum((x @ rho @ y.conj().T for x, y in zip(left, right)))
    assert_allclose(result._evolve(rho).data, expected_output, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('operation', ['compose', 'compose_front', 'tensor', 'expand'])
def test_qsc_r2_operator_conversion_in_binary_operations_s4_11(operation):
    a = np.array([[0.2 + 0.3j, -0.4 + 0.1j], [0.7 - 0.2j, 0.1 + 0.5j]])
    b = np.array([[0.6 - 0.1j, 0.3 + 0.4j], [-0.2 + 0.7j, 0.5 - 0.3j]])
    assert np.linalg.norm(a @ b - b @ a) > 0.1
    channel = Kraus(a)
    other = Operator(b)
    if operation == 'compose':
        result = channel.compose(other)
        expected_matrix = b @ a
    elif operation == 'compose_front':
        result = channel.compose(other, front=True)
        expected_matrix = a @ b
    elif operation == 'tensor':
        result = channel.tensor(other)
        expected_matrix = np.kron(a, b)
    else:
        result = channel.expand(other)
        expected_matrix = np.kron(b, a)
    vector = expected_matrix.reshape(-1, order='F')
    assert_allclose(Choi(result).data, np.outer(vector, vector.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('other_kind', ['kraus', 'superop', 'operator'])
def test_qsc_r2_addition_and_subtraction_are_linear_in_the_channel_s4_12(generalized, other_kind):
    rng = np.random.default_rng(4210)
    left = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)] if generalized else left
    b_ops = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(1 if other_kind == 'operator' else 2)]
    channel = Kraus((left, right) if generalized else left)
    if other_kind == 'operator':
        other = Operator(b_ops[0])
    elif other_kind == 'superop':
        other = SuperOp(Kraus(b_ops))
    else:
        other = Kraus(b_ops)
    expected_a = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    expected_b = sum((np.outer(b.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for b in b_ops))
    assert_allclose(Choi(channel + other).data, expected_a + expected_b, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel - other).data, expected_a - expected_b, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel._add(Kraus(b_ops))).data, expected_a + expected_b, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel).data, expected_a, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('target', [0, 1])
def test_qsc_r2_subsystem_addition_and_subtraction_embed_identity_on_other_qubit_s4_13(target):
    rng = np.random.default_rng(4211)
    a = 0.2 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    left = 0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    right = 0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    channel = Kraus(a)
    local = Kraus(([left], [right]))
    embedded_left = np.kron(np.eye(2), left) if target == 0 else np.kron(left, np.eye(2))
    embedded_right = np.kron(np.eye(2), right) if target == 0 else np.kron(right, np.eye(2))
    expected_a = np.outer(a.reshape(-1, order='F'), a.reshape(-1, order='F').conj())
    expected_b = np.outer(embedded_left.reshape(-1, order='F'), embedded_right.reshape(-1, order='F').conj())
    tagged = local([target])
    assert_allclose(Choi(channel + tagged).data, expected_a + expected_b, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel - tagged).data, expected_a - expected_b, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel._add(local, qargs=[target])).data, expected_a + expected_b, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0, 0.37, 2, -1, 0.4 + 0.7j, 1j, 1 + 0j])
def test_qsc_r2_scalar_multiplication_scales_map_not_kraus_amplitude_s4_14(generalized, scalar):
    rng = np.random.default_rng(4212)
    left = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)] if generalized else left
    channel = Kraus((left, right) if generalized else left)
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    psi = np.array([0.6, 0.8 * np.exp(0.73j)])
    rho = np.outer(psi, psi.conj())
    expected_output = scalar * sum((a @ rho @ b.conj().T for a, b in zip(left, right)))
    result = channel._multiply(scalar)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (3,)
    assert_allclose(Choi(result).data, scalar * expected_choi, rtol=1e-06, atol=1e-07)
    assert_allclose(result._evolve(rho).data, expected_output, rtol=1e-06, atol=1e-07)
    assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_r2_phase_rich_circuit_conversion_matches_analytic_channel_s4_15(as_instruction):
    circuit = QuantumCircuit(2)
    circuit.global_phase = 0.19
    circuit.rz(0.37, 0)
    circuit.ry(0.73, 1)
    circuit.cx(0, 1)
    circuit.p(-0.29, 1)
    rz = np.diag([np.exp(-0.37j / 2), np.exp(0.37j / 2)])
    ry = np.array([[np.cos(0.73 / 2), -np.sin(0.73 / 2)], [np.sin(0.73 / 2), np.cos(0.73 / 2)]])
    phase = np.diag([1, np.exp(-0.29j)])
    cx = np.eye(4)[:, [0, 3, 2, 1]]
    unitary = np.kron(phase, np.eye(2)) @ cx @ np.kron(ry, rz)
    vector = unitary.reshape(-1, order='F')
    expected_choi = np.outer(vector, vector.conj())
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    assert channel.is_cptp()
    assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    expected_output = unitary @ rho @ unitary.conj().T
    assert_allclose(channel._evolve(rho).data, expected_output, rtol=1e-06, atol=1e-07)
    pauli_y = np.array([[0, -1j], [1j, 0]])
    observable = np.kron(np.eye(2), pauli_y)
    assert_allclose(np.trace(channel._evolve(rho).data @ observable), np.trace(expected_output @ observable), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_r2_nonunitary_reset_circuit_conversion_matches_explicit_kraus_sum_s4_16(as_instruction):
    circuit = QuantumCircuit(2)
    circuit.p(0.37, 0)
    circuit.ry(0.73, 1)
    circuit.cx(0, 1)
    circuit.reset(0)
    circuit.rz(-0.29, 1)
    phase = np.diag([1, np.exp(0.37j)])
    ry = np.array([[np.cos(0.73 / 2), -np.sin(0.73 / 2)], [np.sin(0.73 / 2), np.cos(0.73 / 2)]])
    rz = np.diag([np.exp(0.29j / 2), np.exp(-0.29j / 2)])
    cx = np.eye(4)[:, [0, 3, 2, 1]]
    before_reset = cx @ np.kron(ry, phase)
    after_reset = np.kron(rz, np.eye(2))
    reset_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    operators = [after_reset @ np.kron(np.eye(2), k) @ before_reset for k in reset_ops]
    expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in operators))
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    assert channel.is_cptp()
    assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    psi = np.array([0.2 + 0.1j, 0.3 - 0.4j, -0.1 + 0.5j, 0.6 + 0.2j])
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    expected_output = sum((k @ rho @ k.conj().T for k in operators))
    result = channel._evolve(rho)
    assert_allclose(result.data, expected_output, rtol=1e-06, atol=1e-07)
    assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)
    assert_allclose(result.data[1::2, :], 0, rtol=1e-06, atol=1e-07)
    assert_allclose(result.data[:, 1::2], 0, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('data,expected', [(np.eye(2), True), ([[1 + 2j, 3], [4j, 5 - 1j]], True), (((1, 2), (3, 4), (5, 6)), True), (np.ones((3, 2)), True), ([np.eye(2)], False), ([np.eye(2), np.eye(2)], False), ([1, 2], False), (np.zeros((2, 2, 2, 2)), False), (3, False)])
def test_qsc_r2_matrix_dispatch_checks_rank_not_container_type_s4_17(data, expected):
    assert _is_matrix(data) == expected

@pytest.mark.parametrize('data,message', [([], 'Invalid input'), ((), 'Invalid input'), (np.array([1, 2], dtype=complex), 'Invalid input'), (np.zeros((2, 2, 2), dtype=complex), 'Invalid input'), ([np.eye(2), np.ones((3, 2))], 'different dimensions'), (([np.eye(2), np.ones((3, 2))], None), 'different dimensions'), (([np.eye(2), np.eye(2)], [np.ones((3, 2))]), 'different dimensions')])
def test_qsc_r2_invalid_kraus_data_has_specific_qiskit_error_s4_18(data, message):
    with pytest.raises(QiskitError, match=message):
        Kraus(data)

@pytest.mark.parametrize('dimension_argument', ['input_dims', 'output_dims'])
def test_qsc_r2_constructor_rejects_inconsistent_explicit_dimensions_s4_19(dimension_argument):
    matrix = np.array([[0.2 + 0.3j, -0.4j], [0.7 - 0.2j, 0.1 + 0.5j]])
    with pytest.raises(QiskitError):
        Kraus(matrix, **{dimension_argument: (3,)})

@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_incompatible_composition_addition_and_evolution_dimensions_s4_20(front):
    qubit = Kraus(np.diag([1, np.exp(0.37j)]))
    qutrit = Kraus(np.diag(np.exp(1j * np.array([0.13, 0.41, 0.79]))))
    original = Choi(qubit).data.copy()
    with pytest.raises(QiskitError, match="dimensions don't match"):
        qubit.compose(qutrit, front=front)
    with pytest.raises(QiskitError, match='different total left dimension'):
        qubit._add(qutrit)
    with pytest.raises(QiskitError):
        qubit._evolve(np.eye(3) / 3)
    with pytest.raises(QiskitError):
        qutrit._evolve(DensityMatrix(np.eye(4) / 4), qargs=[0])
    assert_allclose(Choi(qubit).data, original, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('invalid_scalar', ['invalid', None, [1], {'value': 1}])
def test_qsc_r2_multiplication_rejects_nonnumeric_scalars_without_mutation_s4_21(invalid_scalar):
    matrix = np.array([[0.2 + 0.3j, -0.4 + 0.1j], [0.7 - 0.2j, 0.1 + 0.5j]])
    channel = Kraus(matrix)
    vector = matrix.reshape(-1, order='F')
    expected = np.outer(vector, vector.conj())
    with pytest.raises(QiskitError, match='other is not a number'):
        channel._multiply(invalid_scalar)
    assert_allclose(Choi(channel).data, expected, rtol=1e-06, atol=1e-07)
