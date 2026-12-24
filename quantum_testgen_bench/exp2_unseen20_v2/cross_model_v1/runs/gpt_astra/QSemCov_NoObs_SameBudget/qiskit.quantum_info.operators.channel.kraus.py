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
from qiskit.quantum_info.operators.channel.kraus import Choi, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix

@pytest.mark.parametrize('data, expected', [(np.array([[0.2 + 0.7j, -0.4j], [0.3, -0.6 + 0.1j]]), True), ([[0.2j, 0.3], [0.7, -0.1j], [0.4 + 0.2j, 0.8]], True), (((0.2j, 0.3), (0.7, -0.1j)), True), (np.empty((0, 2), dtype=complex), True), (np.array(0.2 + 0.7j), False), (np.array([0.2 + 0.7j, -0.4j]), False), (np.zeros((2, 2, 2), dtype=complex), False), ([], False)])
def test_qsc_noobs_r1_is_matrix_rank_contract_s2_1(data, expected):
    assert _is_matrix(data) is expected

@pytest.mark.parametrize('input_form', ['array', 'rows', 'tuple_rows', 'operator'])
def test_qsc_noobs_r1_single_operator_constructor_forms_s2_2(input_form):
    rng = np.random.default_rng(101)
    matrix = 0.4 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)))
    if input_form == 'array':
        data = matrix
    elif input_form == 'rows':
        data = matrix.tolist()
    elif input_form == 'tuple_rows':
        data = tuple((tuple(row) for row in matrix.tolist()))
    else:
        data = Operator(matrix, input_dims=(2,), output_dims=(3,))
    channel = Kraus(data)
    vector = matrix.reshape(-1, order='F')
    expected_choi = np.outer(vector, vector.conj())
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    np.testing.assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    result = channel._evolve(rho)
    assert result.dims() == (3,)
    np.testing.assert_allclose(result.data, matrix @ rho @ matrix.conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('input_form', ['list', 'none', 'equal', 'generalized'])
def test_qsc_noobs_r1_multiple_operator_constructor_and_data_action_s2_3(input_form):
    rng = np.random.default_rng(102)
    left = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    if input_form == 'list':
        data = left
        expected_right = left
    elif input_form == 'none':
        data = (left, None)
        expected_right = left
    elif input_form == 'equal':
        data = (left, [matrix.copy() for matrix in left])
        expected_right = left
    else:
        data = (left, right)
        expected_right = right
    channel = Kraus(data, input_dims=(2,), output_dims=(3,))
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, expected_right)))
    np.testing.assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    exported = channel.data
    if isinstance(exported, tuple):
        exported_left, exported_right = exported
    else:
        exported_left = exported_right = exported
    sample = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    expected_action = sum((a @ rho @ b.conj().T for a, b in zip(left, expected_right)))
    exported_action = sum((a @ rho @ b.conj().T for a, b in zip(exported_left, exported_right)))
    np.testing.assert_allclose(exported_action, expected_action, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(channel._evolve(rho).data, expected_action, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('output_dims', [None, (4,), (2, 2)])
def test_qsc_noobs_r1_dimension_inference_and_grouping_s2_4(output_dims):
    rng = np.random.default_rng(103)
    matrices = [0.3 * (rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))) for _ in range(2)]
    channel = Kraus(matrices, input_dims=(2,), output_dims=output_dims)
    expected_output_dims = (2, 2) if output_dims is None else output_dims
    expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in matrices))
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == expected_output_dims
    np.testing.assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)
    transposed = channel.transpose()
    expected_transposed_choi = sum((np.outer(k.T.reshape(-1, order='F'), k.T.reshape(-1, order='F').conj()) for k in matrices))
    assert transposed.input_dims() == expected_output_dims
    assert transposed.output_dims() == (2,)
    np.testing.assert_allclose(Choi(transposed).data, expected_transposed_choi, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_noobs_r1_representation_round_trips_rectangular_maps_s2_5(generalized):
    rng = np.random.default_rng(104)
    left = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)] if generalized else left
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    expected_superop = sum((np.kron(b.conj(), a) for a, b in zip(left, right)))
    original = Kraus((left, right) if generalized else left)
    sources = [original, Choi(expected_choi, input_dims=(2,), output_dims=(3,)), SuperOp(expected_superop, input_dims=(2,), output_dims=(3,))]
    sample = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    expected_action = sum((a @ rho @ b.conj().T for a, b in zip(left, right)))
    for source in sources:
        result = Kraus(source)
        assert result.input_dims() == (2,)
        assert result.output_dims() == (3,)
        np.testing.assert_allclose(Choi(result).data, expected_choi, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(SuperOp(result).data, expected_superop, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(result._evolve(rho).data, expected_action, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_noobs_r1_phase_rich_circuit_and_instruction_channels_s2_6(as_instruction):
    circuit = QuantumCircuit(2, global_phase=0.23)
    circuit.ry(0.37, 0)
    circuit.rz(0.73, 1)
    circuit.cx(0, 1)
    circuit.p(-0.41, 0)
    circuit.rx(0.29, 1)
    identity = np.eye(2, dtype=complex)
    ry = np.array([[np.cos(0.37 / 2), -np.sin(0.37 / 2)], [np.sin(0.37 / 2), np.cos(0.37 / 2)]], dtype=complex)
    rz = np.diag([np.exp(-0.73j / 2), np.exp(0.73j / 2)])
    phase = np.diag([1, np.exp(-0.41j)])
    rx = np.array([[np.cos(0.29 / 2), -1j * np.sin(0.29 / 2)], [-1j * np.sin(0.29 / 2), np.cos(0.29 / 2)]])
    cx = np.eye(4, dtype=complex)[:, [0, 3, 2, 1]]
    unitary = np.kron(rx, identity) @ np.kron(identity, phase) @ cx @ np.kron(rz, identity) @ np.kron(identity, ry)
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    vector = unitary.reshape(-1, order='F')
    np.testing.assert_allclose(Choi(channel).data, np.outer(vector, vector.conj()), rtol=1e-06, atol=1e-07)
    assert channel.is_cptp()
    rng = np.random.default_rng(105)
    sample = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    expected = unitary @ rho @ unitary.conj().T
    actual = channel._evolve(rho).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    for observable in (np.kron(identity, y), np.kron(y, z), np.kron(y, y)):
        np.testing.assert_allclose(np.trace(observable @ actual), np.trace(observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_noobs_r1_reset_circuit_erases_input_and_prepares_complex_state_s2_7(as_instruction):
    circuit = QuantumCircuit(1)
    circuit.ry(0.37, 0)
    circuit.p(0.73, 0)
    circuit.reset(0)
    circuit.ry(0.41, 0)
    circuit.p(-0.29, 0)
    psi = np.array([np.cos(0.41 / 2), np.exp(-0.29j) * np.sin(0.41 / 2)])
    prepared = np.outer(psi, psi.conj())
    channel = Kraus(circuit.to_instruction() if as_instruction else circuit)
    assert channel.is_cptp()
    np.testing.assert_allclose(Choi(channel).data, np.kron(np.eye(2), prepared), rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(106)
    for _ in range(2):
        sample = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = sample @ sample.conj().T
        rho /= np.trace(rho)
        np.testing.assert_allclose(channel._evolve(rho).data, prepared, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_non_cp_channel_is_not_cptp_s2_8():
    rng = np.random.default_rng(108)
    sample = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    isometry, _ = np.linalg.qr(sample)
    left = [isometry[:2], isometry[2:]]
    right = [1j * k for k in left]
    channel = Kraus((left, right))
    cp_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in left))
    np.testing.assert_allclose(Choi(channel).data, -1j * cp_choi, rtol=1e-06, atol=1e-07)
    assert not channel.is_cptp()
    assert not channel.is_cptp(atol=1e-10, rtol=0)
    assert np.linalg.norm(Choi(channel).data - Choi(channel).data.conj().T) > 1

@pytest.mark.parametrize('state_form', ['vector_array', 'statevector', 'matrix_array', 'density_matrix'])
def test_qsc_noobs_r1_evolve_supported_complex_state_forms_s2_9(state_form):
    rng = np.random.default_rng(109)
    sample = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    isometry, _ = np.linalg.qr(sample)
    matrices = [isometry[:2], isometry[2:]]
    channel = Kraus(matrices)
    if state_form in ('vector_array', 'statevector'):
        psi = np.array([np.sqrt(0.37), np.sqrt(0.63) * np.exp(0.71j)])
        rho = np.outer(psi, psi.conj())
        state = psi if state_form == 'vector_array' else Statevector(psi)
    else:
        sample = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = sample @ sample.conj().T
        rho /= np.trace(rho)
        state = rho if state_form == 'matrix_array' else DensityMatrix(rho)
    actual = channel._evolve(state)
    expected = sum((k @ rho @ k.conj().T for k in matrices))
    assert isinstance(actual, DensityMatrix)
    assert actual.dims() == (2,)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual.data), 1, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('qarg', [0, 1])
def test_qsc_noobs_r1_evolve_subsystem_little_endian_action_s2_10(qarg):
    rng = np.random.default_rng(110)
    sample = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    isometry, _ = np.linalg.qr(sample)
    local_matrices = [isometry[:2], isometry[2:]]
    channel = Kraus(local_matrices)
    sample = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    embedded = [np.kron(np.eye(2), k) if qarg == 0 else np.kron(k, np.eye(2)) for k in local_matrices]
    expected = sum((k @ rho @ k.conj().T for k in embedded))
    actual = channel._evolve(DensityMatrix(rho, dims=(2, 2)), qargs=[qarg])
    assert actual.dims() == (2, 2)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual.data), 1, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('shape', [(2, 2), (3, 2)])
@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_qsc_noobs_r1_complex_transformations_and_involutions_s2_11(shape, generalized, operation):
    rng = np.random.default_rng(111)
    left = [0.3 * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) for _ in range(2)]
    right = [0.3 * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) for _ in range(2)] if generalized else left
    channel = Kraus((left, right) if generalized else left)
    original_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))
    original_superop = sum((np.kron(b.conj(), a) for a, b in zip(left, right)))
    if operation == 'conjugate':
        transformed_left = [a.conj() for a in left]
        transformed_right = [b.conj() for b in right]
        expected_superop = original_superop.conj()
        expected_input, expected_output = ((shape[1],), (shape[0],))
    elif operation == 'transpose':
        transformed_left = [a.T for a in left]
        transformed_right = [b.T for b in right]
        expected_superop = original_superop.T
        expected_input, expected_output = ((shape[0],), (shape[1],))
    else:
        transformed_left = [a.conj().T for a in left]
        transformed_right = [b.conj().T for b in right]
        expected_superop = original_superop.conj().T
        expected_input, expected_output = ((shape[0],), (shape[1],))
    expected_choi = sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(transformed_left, transformed_right)))
    assert np.linalg.norm(expected_choi - original_choi) > 0.0001
    actual = getattr(channel, operation)()
    assert actual.input_dims() == expected_input
    assert actual.output_dims() == expected_output
    np.testing.assert_allclose(Choi(actual).data, expected_choi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(actual).data, expected_superop, rtol=1e-06, atol=1e-07)
    recovered = getattr(actual, operation)()
    assert recovered.input_dims() == (shape[1],)
    assert recovered.output_dims() == (shape[0],)
    np.testing.assert_allclose(Choi(recovered).data, original_choi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel).data, original_choi, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a, generalized_b', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_noobs_r1_compose_order_and_generalized_pairings_s2_12(generalized_a, generalized_b, front):
    rng = np.random.default_rng(112)
    al = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    ar = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)] if generalized_a else al
    bl = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)]
    br = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)] if generalized_b else bl
    a = Kraus((al, ar) if generalized_a else al)
    b = Kraus((bl, br) if generalized_b else bl)
    sa = sum((np.kron(r.conj(), l) for l, r in zip(al, ar)))
    sb = sum((np.kron(r.conj(), l) for l, r in zip(bl, br)))
    assert np.linalg.norm(sa @ sb - sb @ sa) > 0.0001
    if front:
        products_left = [x @ y for x in al for y in bl]
        products_right = [x @ y for x in ar for y in br]
        expected_superop = sa @ sb
    else:
        products_left = [x @ y for x in bl for y in al]
        products_right = [x @ y for x in br for y in ar]
        expected_superop = sb @ sa
    expected_choi = sum((np.outer(l.reshape(-1, order='F'), r.reshape(-1, order='F').conj()) for l, r in zip(products_left, products_right)))
    other = b if generalized_b else SuperOp(b)
    actual = a.compose(other, front=front)
    assert actual.input_dims() == (2,)
    assert actual.output_dims() == (2,)
    np.testing.assert_allclose(Choi(actual).data, expected_choi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(actual).data, expected_superop, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(a).data, sa, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(b).data, sb, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rectangular_composition_direction_and_dimensions_s2_13():
    rng = np.random.default_rng(113)
    a_matrices = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    b_matrices = [0.3 * (rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))) for _ in range(2)]
    a, b = (Kraus(a_matrices), Kraus(b_matrices))
    cases = [(a.compose(b), [y @ x for y in b_matrices for x in a_matrices], 2), (b.compose(a, front=True), [y @ x for y in b_matrices for x in a_matrices], 2), (b.compose(a), [x @ y for x in a_matrices for y in b_matrices], 3), (a.compose(b, front=True), [x @ y for x in a_matrices for y in b_matrices], 3)]
    for actual, products, dimension in cases:
        expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in products))
        assert actual.input_dims() == (dimension,)
        assert actual.output_dims() == (dimension,)
        np.testing.assert_allclose(Choi(actual).data, expected_choi, rtol=1e-06, atol=1e-07)
    for front in (False, True):
        with pytest.raises(QiskitError):
            a.compose(a, front=front)

@pytest.mark.parametrize('qarg', [0, 1])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_noobs_r1_compose_explicit_and_bound_subsystem_qargs_s2_14(qarg, front):
    rng = np.random.default_rng(114)
    full_matrices = [0.25 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    local_matrices = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    full, local = (Kraus(full_matrices), Kraus(local_matrices))
    embedded = [np.kron(np.eye(2), k) if qarg == 0 else np.kron(k, np.eye(2)) for k in local_matrices]
    products = [a @ b for a in full_matrices for b in embedded] if front else [b @ a for b in embedded for a in full_matrices]
    expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in products))
    results = [full.compose(local, qargs=[qarg], front=front), full.compose(local([qarg]), front=front)]
    for actual in results:
        assert actual.input_dims() == (2, 2)
        assert actual.output_dims() == (2, 2)
        np.testing.assert_allclose(Choi(actual).data, expected_choi, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('front', [False, True])
def test_qsc_noobs_r1_reordered_multi_qubit_qargs_s2_15(front):
    rng = np.random.default_rng(115)
    full_matrix = 0.25 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    other_matrices = [0.25 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    full, other = (Kraus(full_matrix), Kraus(other_matrices))
    swap = np.eye(4, dtype=complex)[:, [0, 2, 1, 3]]
    reordered = [swap @ k @ swap for k in other_matrices]
    products = [full_matrix @ k if front else k @ full_matrix for k in reordered]
    expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in products))
    actual = full.compose(other, qargs=[1, 0], front=front)
    np.testing.assert_allclose(Choi(actual).data, expected_choi, rtol=1e-06, atol=1e-07)
    sample = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    expected_action = sum((k @ rho @ k.conj().T for k in reordered))
    np.testing.assert_allclose(other._evolve(rho, qargs=[1, 0]).data, expected_action, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a, generalized_b', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_qsc_noobs_r1_tensor_expand_order_and_generalized_pairings_s2_16(generalized_a, generalized_b, operation):
    rng = np.random.default_rng(116)
    al = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    ar = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)] if generalized_a else al
    bl = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)]
    br = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)] if generalized_b else bl
    a = Kraus((al, ar) if generalized_a else al)
    b = Kraus((bl, br) if generalized_b else bl)
    if operation == 'tensor':
        products_left = [np.kron(x, y) for x in al for y in bl]
        products_right = [np.kron(x, y) for x in ar for y in br]
    else:
        products_left = [np.kron(y, x) for y in bl for x in al]
        products_right = [np.kron(y, x) for y in br for x in ar]
    expected_choi = sum((np.outer(l.reshape(-1, order='F'), r.reshape(-1, order='F').conj()) for l, r in zip(products_left, products_right)))
    other = b if generalized_b else SuperOp(b)
    actual = getattr(a, operation)(other)
    assert actual.input_dims() == (2, 2)
    assert actual.output_dims() == (2, 2)
    np.testing.assert_allclose(Choi(actual).data, expected_choi, rtol=1e-06, atol=1e-07)
    sample = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    expected_action = sum((l @ rho @ r.conj().T for l, r in zip(products_left, products_right)))
    np.testing.assert_allclose(actual._evolve(rho).data, expected_action, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('other_form', ['kraus', 'choi', 'operator', 'choi_array'])
def test_qsc_noobs_r1_add_subtract_representation_dispatch_s2_17(generalized, other_form):
    rng = np.random.default_rng(117)
    left = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)] if generalized else left
    matrix = 0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    expected_a = sum((np.outer(l.reshape(-1, order='F'), r.reshape(-1, order='F').conj()) for l, r in zip(left, right)))
    vector = matrix.reshape(-1, order='F')
    expected_b = np.outer(vector, vector.conj())
    a = Kraus((left, right) if generalized else left)
    if other_form == 'kraus':
        other = Kraus(matrix)
    elif other_form == 'choi':
        other = Choi(expected_b)
    elif other_form == 'operator':
        other = Operator(matrix)
    else:
        other = expected_b.copy()
    added = a + other
    subtracted = a - other
    for actual, expected in ((added, expected_a + expected_b), (subtracted, expected_a - expected_b), (added - other, expected_a)):
        assert actual.input_dims() == (2,)
        assert actual.output_dims() == (2,)
        np.testing.assert_allclose(Choi(actual).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(a).data, expected_a, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('qarg', [0, 1])
def test_qsc_noobs_r1_add_subtract_subsystem_embedding_s2_18(qarg):
    rng = np.random.default_rng(118)
    full_matrices = [0.25 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    local_matrices = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    full, local = (Kraus(full_matrices), Kraus(local_matrices))
    embedded = [np.kron(np.eye(2), k) if qarg == 0 else np.kron(k, np.eye(2)) for k in local_matrices]
    full_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in full_matrices))
    embedded_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in embedded))
    cases = [(full._add(local, qargs=[qarg]), full_choi + embedded_choi), (full + local([qarg]), full_choi + embedded_choi), (full - local([qarg]), full_choi - embedded_choi)]
    for actual, expected in cases:
        assert actual.input_dims() == (2, 2)
        assert actual.output_dims() == (2, 2)
        np.testing.assert_allclose(Choi(actual).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(full).data, full_choi, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0.0, 0.37, 2.4, -0.7, 0.25 + 0.41j, 1j, 0.8 + 0j])
def test_qsc_noobs_r1_scalar_multiplication_is_linear_not_quadratic_s2_19(generalized, scalar):
    rng = np.random.default_rng(119)
    left = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)]
    right = [0.3 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) for _ in range(2)] if generalized else left
    channel = Kraus((left, right) if generalized else left)
    expected_choi = sum((np.outer(l.reshape(-1, order='F'), r.reshape(-1, order='F').conj()) for l, r in zip(left, right)))
    for actual in (channel._multiply(scalar), channel * scalar, scalar * channel):
        assert actual.input_dims() == (2,)
        assert actual.output_dims() == (3,)
        np.testing.assert_allclose(Choi(actual).data, scalar * expected_choi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rectangular_channel_basis_change_covariance_s2_20():
    rng = np.random.default_rng(120)
    sample = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    isometry, _ = np.linalg.qr(sample)
    matrices = [isometry[:3], isometry[3:]]
    unitaries = []
    for dimension in (2, 3):
        sample = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        q, r = np.linalg.qr(sample)
        phases = np.diag(r) / np.abs(np.diag(r))
        unitaries.append(q * phases)
    input_basis, output_basis = unitaries
    transformed_matrices = [output_basis @ k @ input_basis.conj().T for k in matrices]
    channel = Kraus(matrices)
    transformed = Kraus(transformed_matrices)
    expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in matrices))
    choi_basis = np.kron(input_basis.conj(), output_basis)
    np.testing.assert_allclose(Choi(transformed).data, choi_basis @ expected_choi @ choi_basis.conj().T, rtol=1e-06, atol=1e-07)
    sample = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = sample @ sample.conj().T
    rho /= np.trace(rho)
    original_action = sum((k @ rho @ k.conj().T for k in matrices))
    rotated_rho = input_basis @ rho @ input_basis.conj().T
    np.testing.assert_allclose(channel._evolve(rho).data, original_action, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(transformed._evolve(rotated_rho).data, output_basis @ original_action @ output_basis.conj().T, rtol=1e-06, atol=1e-07)
    assert channel.is_cptp()
    assert transformed.is_cptp()

@pytest.mark.parametrize('data', [[], (), np.array([0.2 + 0.7j, -0.4j]), np.zeros((2, 2, 2), dtype=complex), ([np.eye(2)], [np.eye(2)], [np.eye(2)])])
def test_qsc_noobs_r1_constructor_rejects_invalid_container_forms_s2_21(data):
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus(data)

@pytest.mark.parametrize('location', ['ordinary', 'generalized_left', 'generalized_right'])
def test_qsc_noobs_r1_constructor_rejects_mismatched_operator_shapes_s2_22(location):
    a = np.array([[0.2 + 0.7j, -0.4j], [0.3, -0.6 + 0.1j]])
    b = np.array([[0.2j, 0.4, -0.1 + 0.3j], [0.6, -0.7j, 0.2], [0.3 - 0.5j, 0.8j, -0.4]])
    if location == 'ordinary':
        data = [a, b]
    elif location == 'generalized_left':
        data = ([a, b], None)
    else:
        data = ([a, 1.3 * a], [b])
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(data)

def test_qsc_noobs_r1_incompatible_dimensions_raise_qiskit_error_s2_23():
    rng = np.random.default_rng(121)
    a_matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    b_matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    a, b = (Kraus(a_matrix), Kraus(b_matrix))
    for front in (False, True):
        with pytest.raises(QiskitError):
            a.compose(b, front=front)
    with pytest.raises(QiskitError):
        a + b
    with pytest.raises(QiskitError):
        a - b
    with pytest.raises(QiskitError):
        a._add(b)
    rho = b_matrix @ b_matrix.conj().T
    rho /= np.trace(rho)
    with pytest.raises(QiskitError):
        a._evolve(rho)
    with pytest.raises(QiskitError):
        Kraus(a_matrix, input_dims=(3,))
    with pytest.raises(QiskitError):
        Kraus(a_matrix, output_dims=(3,))
    vector = a_matrix.reshape(-1, order='F')
    np.testing.assert_allclose(Choi(a).data, np.outer(vector, vector.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('scalar', ['invalid', None, [0.5], object()])
def test_qsc_noobs_r1_multiply_rejects_non_numbers_without_mutation_s2_24(scalar):
    matrix = np.array([[0.2 + 0.7j, -0.4 + 0.1j], [0.3 - 0.2j, -0.6 + 0.5j]])
    channel = Kraus(matrix)
    vector = matrix.reshape(-1, order='F')
    expected_choi = np.outer(vector, vector.conj())
    with pytest.raises(QiskitError, match='other is not a number'):
        channel._multiply(scalar)
    np.testing.assert_allclose(Choi(channel).data, expected_choi, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit.quantum_info.operators.channel.kraus import Choi, Instruction, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix

def _ginibre(seed, rows=2, cols=None):
    if cols is None:
        cols = rows
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))

def _unitary_s3(seed, dim=2):
    z = _ginibre(seed, dim, dim)
    q, r = np.linalg.qr(z)
    diagonal = np.diag(r)
    phases = diagonal / np.abs(diagonal)
    return q * phases

def _density_matrix(seed, dim=2):
    a = _ginibre(seed, dim, dim)
    gram = a @ a.conj().T
    return gram / np.trace(gram)

def _channel_pair(channel):
    data = channel.data
    if isinstance(data, tuple):
        return data
    return (data, data)

def _pair_action(left, right, state):
    if right is None:
        right = left
    output_dim = np.asarray(left[0]).shape[0]
    result = np.zeros((output_dim, output_dim), dtype=complex)
    for left_op, right_op in zip(left, right):
        result += left_op @ state @ right_op.conj().T
    return result

def _channel_action(channel, state):
    left, right = _channel_pair(channel)
    return _pair_action(left, right, state)

def _assert_map_matches_pair(channel, left, right=None):
    left = [np.asarray(op, dtype=complex) for op in left]
    if right is not None:
        right = [np.asarray(op, dtype=complex) for op in right]
    input_dim = left[0].shape[1]
    for row in range(input_dim):
        for column in range(input_dim):
            basis = np.zeros((input_dim, input_dim), dtype=complex)
            basis[row, column] = 1.0
            expected = _pair_action(left, right, basis)
            actual = _channel_action(channel, basis)
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def _assert_maps_equal(first, second):
    first_left, _ = _channel_pair(first)
    input_dim = np.asarray(first_left[0]).shape[1]
    for row in range(input_dim):
        for column in range(input_dim):
            basis = np.zeros((input_dim, input_dim), dtype=complex)
            basis[row, column] = 1.0
            np.testing.assert_allclose(_channel_action(first, basis), _channel_action(second, basis), rtol=1e-06, atol=1e-07)

def _assert_linear_combination(result, channels, coefficients, input_dim=2):
    for row in range(input_dim):
        for column in range(input_dim):
            basis = np.zeros((input_dim, input_dim), dtype=complex)
            basis[row, column] = 1.0
            expected = np.zeros((input_dim, input_dim), dtype=complex)
            for coefficient, channel in zip(coefficients, channels):
                expected += coefficient * _channel_action(channel, basis)
            np.testing.assert_allclose(_channel_action(result, basis), expected, rtol=1e-06, atol=1e-07)

def _map_distance(first, second):
    first_left, _ = _channel_pair(first)
    input_dim = np.asarray(first_left[0]).shape[1]
    distance = 0.0
    for row in range(input_dim):
        for column in range(input_dim):
            basis = np.zeros((input_dim, input_dim), dtype=complex)
            basis[row, column] = 1.0
            distance = max(distance, np.linalg.norm(_channel_action(first, basis) - _channel_action(second, basis)))
    return distance

def test_qsc_noobs_r2_matrix_detection_and_constructor_contracts_s3_1():
    identity = np.eye(2, dtype=complex)
    assert _is_matrix(identity) is True
    assert _is_matrix([[1, 0], [0, 1]]) is True
    assert _is_matrix(np.array([1, 2], dtype=complex)) is False
    assert _is_matrix(np.zeros((2, 2, 1), dtype=complex)) is False
    assert _is_matrix(7) is False
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho_pure = np.outer(psi, psi.conj())
    assert abs(rho_pure[0, 1].imag) > 0.1
    np.testing.assert_allclose(np.trace(rho_pure), 1.0, rtol=1e-12, atol=1e-12)
    u = _unitary_s3(42)
    v = _unitary_s3(43)
    single = Kraus(u, input_dims=(2,), output_dims=(2,))
    _assert_map_matches_pair(single, [u])
    assert single.input_dims() == (2,)
    assert single.output_dims() == (2,)
    assert single.is_cptp() is True
    assert single.is_cptp(atol=1e-10, rtol=1e-10) is True
    probability = 0.37
    mixed_cptp = Kraus([np.sqrt(probability) * u, np.sqrt(1.0 - probability) * v], input_dims=(2,), output_dims=(2,))
    _assert_map_matches_pair(mixed_cptp, [np.sqrt(probability) * u, np.sqrt(1.0 - probability) * v])
    assert mixed_cptp.is_cptp() is True
    left = [_ginibre(44), 0.3 * _ginibre(45)]
    right = [0.7 * _ginibre(46), -0.2j * _ginibre(47)]
    non_cp = Kraus((left, right))
    _assert_map_matches_pair(non_cp, left, right)
    assert isinstance(non_cp.data, tuple)
    assert non_cp.is_cptp() is False
    explicit_none = Kraus((left, None))
    _assert_map_matches_pair(explicit_none, left)
    assert isinstance(explicit_none.data, list)
    equal_pair = Kraus(([u], [u]))
    _assert_map_matches_pair(equal_pair, [u])
    assert isinstance(equal_pair.data, list)
    rectangular_matrix = _ginibre(48, 2, 3)
    rectangular = Kraus(rectangular_matrix, input_dims=(3,), output_dims=(2,))
    _assert_map_matches_pair(rectangular, [rectangular_matrix])
    assert rectangular.input_dims() == (3,)
    assert rectangular.output_dims() == (2,)
    near_tp = Kraus([np.sqrt(1.0 + 1e-05) * identity])
    assert near_tp.is_cptp(atol=0.0001, rtol=0.0) is True
    assert near_tp.is_cptp(atol=1e-08, rtol=0.0) is False
    with pytest.raises(QiskitError, match='Invalid input for Kraus channel'):
        Kraus([])
    with pytest.raises(QiskitError, match='Invalid input for Kraus channel'):
        Kraus(np.zeros((2, 2, 1), dtype=complex))

def test_qsc_noobs_r2_constructor_transformers_and_instruction_paths_s3_2():
    u = _unitary_s3(51)
    source = Kraus([u])
    from_operator = Kraus(Operator(u))
    _assert_map_matches_pair(from_operator, [u])
    from_choi = Kraus(Choi(source))
    _assert_maps_equal(from_choi, source)
    from_superop = Kraus(SuperOp(source))
    _assert_maps_equal(from_superop, source)
    circuit = QuantumCircuit(1)
    circuit.u(0.37, 0.73, 0.19, 0)
    circuit.rz(0.41, 0)
    circuit_operator = Operator(circuit).data
    from_circuit = Kraus(circuit)
    _assert_map_matches_pair(from_circuit, [circuit_operator])
    instruction = circuit.to_instruction()
    assert isinstance(instruction, Instruction)
    from_instruction = Kraus(instruction)
    _assert_map_matches_pair(from_instruction, [circuit_operator])

def test_qsc_noobs_r2_evolve_conjugate_transpose_and_adjoint_oracles_s3_3():
    rectangular_left = [_ginibre(61, 2, 3)]
    rectangular_right = [_ginibre(62, 2, 3)]
    rectangular = Kraus((rectangular_left, rectangular_right), input_dims=(3,), output_dims=(2,))
    _assert_map_matches_pair(rectangular, rectangular_left, rectangular_right)
    conjugated = rectangular.conjugate()
    _assert_map_matches_pair(conjugated, [np.conj(op) for op in rectangular_left], [np.conj(op) for op in rectangular_right])
    assert conjugated.input_dims() == rectangular.input_dims()
    assert conjugated.output_dims() == rectangular.output_dims()
    transposed = rectangular.transpose()
    _assert_map_matches_pair(transposed, [op.T for op in rectangular_left], [op.T for op in rectangular_right])
    assert transposed.input_dims() == rectangular.output_dims()
    assert transposed.output_dims() == rectangular.input_dims()
    adjointed = rectangular.adjoint()
    _assert_map_matches_pair(adjointed, [op.conj().T for op in rectangular_left], [op.conj().T for op in rectangular_right])
    assert adjointed.input_dims() == rectangular.output_dims()
    assert adjointed.output_dims() == rectangular.input_dims()
    _assert_maps_equal(rectangular.conjugate().conjugate(), rectangular)
    _assert_maps_equal(rectangular.transpose().transpose(), rectangular)
    _assert_maps_equal(rectangular.adjoint().adjoint(), rectangular)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    pure_state = np.outer(psi, psi.conj())
    unitary = Kraus(_unitary_s3(63))
    evolved = unitary._evolve(pure_state)
    evolved_data = np.asarray(evolved.data, dtype=complex)
    expected = unitary.data[0] @ pure_state @ unitary.data[0].conj().T
    np.testing.assert_allclose(evolved_data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(evolved_data), 1.0, rtol=1e-06, atol=1e-07)
    mixed_state = _density_matrix(64)
    mixed_evolved = unitary._evolve(mixed_state)
    mixed_data = np.asarray(mixed_evolved.data, dtype=complex)
    expected_mixed = unitary.data[0] @ mixed_state @ unitary.data[0].conj().T
    np.testing.assert_allclose(mixed_data, expected_mixed, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_compose_front_noncommuting_and_qargs_paths_s3_4():
    u = _unitary_s3(71)
    v = _unitary_s3(72)
    first = Kraus(u)
    second = Kraus(v)
    composed = first.compose(second)
    expected_composed = Kraus(SuperOp(first).compose(second))
    _assert_maps_equal(composed, expected_composed)
    composed_front = first.compose(second, front=True)
    expected_front = Kraus(SuperOp(first).compose(second, front=True))
    _assert_maps_equal(composed_front, expected_front)
    assert _map_distance(composed, composed_front) > 1e-05
    composed_from_array = first.compose(v)
    expected_from_array = Kraus(SuperOp(first).compose(Kraus(v)))
    _assert_maps_equal(composed_from_array, expected_from_array)
    non_cp_left = [_ginibre(73), 0.25 * _ginibre(74)]
    non_cp_right = [_ginibre(75), -0.4j * _ginibre(76)]
    non_cp = Kraus((non_cp_left, non_cp_right))
    for left_channel, right_channel in ((first, second), (first, non_cp), (non_cp, first), (non_cp, non_cp)):
        for front in (False, True):
            actual = left_channel.compose(right_channel, front=front)
            reference = Kraus(SuperOp(left_channel).compose(right_channel, front=front))
            _assert_maps_equal(actual, reference)
    two_qubit_identity = Kraus(np.eye(4, dtype=complex))
    one_qubit = Kraus(u)
    embedded_q0 = two_qubit_identity.compose(one_qubit, qargs=[0])
    expected_embedded_q0 = Kraus(np.kron(np.eye(2, dtype=complex), u))
    _assert_maps_equal(embedded_q0, expected_embedded_q0)
    with pytest.raises(QiskitError, match="dimensions don't match"):
        Kraus(np.eye(2, dtype=complex)).compose(Kraus(np.eye(3, dtype=complex)))

def test_qsc_noobs_r2_tensor_expand_and_qubit_ordering_oracles_s3_5():
    u = _unitary_s3(81)
    v = _unitary_s3(82)
    cp_u = Kraus(u)
    cp_v = Kraus(v)
    tensor_cp = cp_u.tensor(cp_v)
    _assert_map_matches_pair(tensor_cp, [np.kron(u, v)])
    expand_cp = cp_u.expand(cp_v)
    _assert_map_matches_pair(expand_cp, [np.kron(v, u)])
    assert _map_distance(tensor_cp, expand_cp) > 1e-05
    non_cp_left = [_ginibre(83), 0.2 * _ginibre(84)]
    non_cp_right = [0.5 * _ginibre(85), -0.3j * _ginibre(86)]
    non_cp = Kraus((non_cp_left, non_cp_right))
    cp_tensor_non_cp = cp_u.tensor(non_cp)
    _assert_map_matches_pair(cp_tensor_non_cp, [np.kron(u, op) for op in non_cp_left], [np.kron(u, op) for op in non_cp_right])
    non_cp_tensor_cp = non_cp.tensor(cp_u)
    _assert_map_matches_pair(non_cp_tensor_cp, [np.kron(op, u) for op in non_cp_left], [np.kron(op, u) for op in non_cp_right])
    cp_expand_non_cp = cp_u.expand(non_cp)
    _assert_map_matches_pair(cp_expand_non_cp, [np.kron(op, u) for op in non_cp_left], [np.kron(op, u) for op in non_cp_right])
    non_cp_expand_cp = non_cp.expand(cp_u)
    _assert_map_matches_pair(non_cp_expand_cp, [np.kron(u, op) for op in non_cp_left], [np.kron(u, op) for op in non_cp_right])
    tensor_from_array = cp_u.tensor(v)
    _assert_map_matches_pair(tensor_from_array, [np.kron(u, v)])
    expand_from_array = cp_u.expand(v)
    _assert_map_matches_pair(expand_from_array, [np.kron(v, u)])

def test_qsc_noobs_r2_add_subtract_scalar_multiplication_and_boundaries_s3_6():
    u = _unitary_s3(91)
    v = _unitary_s3(92)
    first = Kraus(u)
    second = Kraus(v)
    added = first + second
    _assert_linear_combination(added, [first, second], [1.0, 1.0])
    subtracted = first - second
    _assert_linear_combination(subtracted, [first, second], [1.0, -1.0])
    direct_added = first._add(second)
    _assert_linear_combination(direct_added, [first, second], [1.0, 1.0])
    raw_choi_added = first + Choi(second).data
    _assert_linear_combination(raw_choi_added, [first, second], [1.0, 1.0])
    non_cp_left = [_ginibre(93), 0.35 * _ginibre(94)]
    non_cp_right = [0.6 * _ginibre(95), -0.25j * _ginibre(96)]
    non_cp = Kraus((non_cp_left, non_cp_right))
    mixed_added = non_cp + first
    _assert_linear_combination(mixed_added, [non_cp, first], [1.0, 1.0])
    positive_scale = first._multiply(0.36)
    _assert_linear_combination(positive_scale, [first], [0.36])
    positive_non_cp_scale = non_cp._multiply(0.25)
    _assert_linear_combination(positive_non_cp_scale, [non_cp], [0.25])
    negative_scale = first._multiply(-0.4)
    _assert_linear_combination(negative_scale, [first], [-0.4])
    complex_scale = first._multiply(0.2 + 0.3j)
    _assert_linear_combination(complex_scale, [first], [0.2 + 0.3j])
    zero_scale = first._multiply(0.0)
    _assert_linear_combination(zero_scale, [first], [0.0])
    with pytest.raises(QiskitError, match='other is not a number'):
        first._multiply('invalid')
    with pytest.raises(QiskitError, match='different total left dimension'):
        Kraus(np.eye(2, dtype=complex))._add(Kraus(np.eye(3, dtype=complex)))
