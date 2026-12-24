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

def _qsc_ops(seed, output_dim=2, input_dim=2, count=2):
    rng = np.random.default_rng(seed)
    return [0.3 * (rng.normal(size=(output_dim, input_dim)) + 1j * rng.normal(size=(output_dim, input_dim))) for _ in range(count)]

def _qsc_unitary(seed, dim=2):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_density(seed, dim=2):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    density = matrix @ matrix.conj().T
    return density / np.trace(density)

def _qsc_choi(left, right=None):
    right = left if right is None else right
    size = left[0].size
    result = np.zeros((size, size), dtype=complex)
    for a, b in zip(left, right):
        result += np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj())
    return result

def _qsc_superop(left, right=None):
    right = left if right is None else right
    output_dim, input_dim = left[0].shape
    result = np.zeros((output_dim ** 2, input_dim ** 2), dtype=complex)
    for a, b in zip(left, right):
        result += np.kron(b.conj(), a)
    return result

def _qsc_action(left, density, right=None):
    right = left if right is None else right
    output_dim = left[0].shape[0]
    result = np.zeros((output_dim, output_dim), dtype=complex)
    for a, b in zip(left, right):
        result += a @ density @ b.conj().T
    return result

def _qsc_assert_representations(channel, choi, superop):
    np.testing.assert_allclose(Choi(channel).data, choi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(SuperOp(channel).data, superop, rtol=1e-06, atol=1e-07)

def _qsc_assert_map(channel, left, right=None):
    _qsc_assert_representations(channel, _qsc_choi(left, right), _qsc_superop(left, right))
    output_dim, input_dim = left[0].shape
    assert channel.dim == (input_dim, output_dim)

def _qsc_assert_data_map(channel, expected_choi):
    data = channel.data
    if isinstance(data, tuple):
        assert len(data) == 2
        actual_choi = _qsc_choi(data[0], data[1])
    else:
        assert isinstance(data, list)
        actual_choi = _qsc_choi(data)
    np.testing.assert_allclose(actual_choi, expected_choi, rtol=1e-06, atol=1e-07)

def _qsc_damping(seed=42, gamma=0.29):
    before = _qsc_unitary(seed)
    after = _qsc_unitary(seed + 1)
    canonical = [np.diag([1.0, np.sqrt(1.0 - gamma)]).astype(complex), np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)]
    return [after @ operator @ before for operator in canonical]

def _qsc_embed_qubit(operator, qubit):
    identity = np.eye(2, dtype=complex)
    return np.kron(identity, operator) if qubit == 0 else np.kron(operator, identity)

@pytest.mark.parametrize('data, expected', [(np.array([[0.2 + 0.3j, -0.7j], [0.4 - 0.1j, 0.8 + 0.2j]]), True), ([[0.2 + 0.3j, -0.7j], [0.4 - 0.1j, 0.8 + 0.2j]], True), (((1j, 2.0), (3.0, 4j)), True), (np.zeros((3, 2), dtype=complex), True), (np.array([1.0, 1j]), False), ([np.eye(2), 1j * np.eye(2)], False), (np.zeros((2, 2, 2)), False), ([], False), (0.37 + 0.29j, False)])
def test_qsc_r1_is_matrix_recognizes_matrix_rank_s2_1(data, expected):
    assert _is_matrix(data) is expected

@pytest.mark.parametrize('form', ['array', 'nested_list', 'nested_tuple', 'operator'])
def test_qsc_r1_single_rectangular_operator_constructor_s2_2(form):
    matrix = _qsc_ops(101, output_dim=3, input_dim=2, count=1)[0]
    if form == 'array':
        data = matrix
    elif form == 'nested_list':
        data = matrix.tolist()
    elif form == 'nested_tuple':
        data = tuple((tuple(row) for row in matrix.tolist()))
    else:
        data = Operator(matrix, input_dims=(2,), output_dims=(3,))
    channel = Kraus(data, input_dims=(2,), output_dims=(3,))
    _qsc_assert_map(channel, [matrix])
    _qsc_assert_data_map(channel, _qsc_choi([matrix]))
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    assert channel.num_qubits is None

@pytest.mark.parametrize('form', ['list', 'tuple_none', 'tuple_equal', 'kraus', 'choi', 'superop'])
def test_qsc_r1_standard_constructor_preserves_map_and_explicit_dimensions_s2_3(form):
    left = _qsc_ops(102, output_dim=4, input_dim=2)
    original = Kraus(left, input_dims=(2,), output_dims=(4,))
    if form == 'list':
        data = left
    elif form == 'tuple_none':
        data = (left, None)
    elif form == 'tuple_equal':
        data = (left, [operator.copy() for operator in left])
    elif form == 'kraus':
        data = original
    elif form == 'choi':
        data = Choi(original)
    else:
        data = SuperOp(original)
    channel = Kraus(data, input_dims=(2,), output_dims=(4,))
    _qsc_assert_map(channel, left)
    _qsc_assert_data_map(channel, _qsc_choi(left))
    assert isinstance(channel.data, list)
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (4,)

@pytest.mark.parametrize('form', ['tuple', 'kraus', 'choi', 'superop'])
def test_qsc_r1_generalized_constructor_preserves_both_sides_s2_4(form):
    left = _qsc_ops(103, output_dim=3, input_dim=2)
    right = _qsc_ops(104, output_dim=3, input_dim=2)
    original = Kraus((left, right))
    if form == 'tuple':
        data = (left, right)
    elif form == 'kraus':
        data = original
    elif form == 'choi':
        data = Choi(original)
    else:
        data = SuperOp(original)
    channel = Kraus(data)
    expected = _qsc_choi(left, right)
    assert np.linalg.norm(expected - expected.conj().T) > 0.001
    _qsc_assert_map(channel, left, right)
    _qsc_assert_data_map(channel, expected)
    assert isinstance(channel.data, tuple)
    assert not channel.is_cptp()
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r1_unitary_kraus_mixing_preserves_complete_channel_s2_5(generalized):
    left = _qsc_ops(105)
    right = _qsc_ops(106) if generalized else None
    mixing = _qsc_unitary(107)
    mixed_left = [sum((mixing[i, j] * left[j] for j in range(len(left)))) for i in range(len(left))]
    mixed_right = [sum((mixing[i, j] * right[j] for j in range(len(right)))) for i in range(len(right))] if generalized else None
    _qsc_assert_map(Kraus((mixed_left, mixed_right)), left, right)

def test_qsc_r1_cptp_matches_completeness_and_preserves_complex_density_s2_6():
    operators = _qsc_damping()
    channel = Kraus(operators)
    completeness = sum((operator.conj().T @ operator for operator in operators))
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)
    assert channel.is_cptp()
    assert channel.is_cptp(atol=1e-10, rtol=1e-10)
    density = _qsc_density(108)
    expected = _qsc_action(operators, density)
    actual = channel._evolve(density).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh(actual).min() >= -1e-10
    scaled = Kraus([0.83 * operator for operator in operators])
    assert not scaled.is_cptp()
    np.testing.assert_allclose(np.trace(scaled._evolve(density).data), 0.83 ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_cptp_honors_absolute_and_relative_tolerances_s2_7():
    phases = np.diag(np.exp(1j * np.array([0.37, -0.73])))
    matrix = np.sqrt(1.0 + 0.0004) * phases
    channel = Kraus(matrix)
    np.testing.assert_allclose(matrix.conj().T @ matrix, (1.0 + 0.0004) * np.eye(2), rtol=1e-12, atol=1e-12)
    assert not channel.is_cptp()
    assert channel.is_cptp(atol=0.001, rtol=0.0)
    assert not channel.is_cptp(atol=1e-06, rtol=0.0)
    assert channel.is_cptp(atol=1e-12, rtol=0.001)
    assert not channel.is_cptp(atol=1e-12, rtol=1e-06)

def test_qsc_r1_rectangular_isometry_is_tp_but_its_adjoint_is_not_s2_8():
    isometry = _qsc_unitary(109, dim=3)[:, :2]
    channel = Kraus(isometry)
    assert channel.is_cptp()
    assert not channel.adjoint().is_cptp()
    np.testing.assert_allclose(isometry.conj().T @ isometry, np.eye(2), rtol=1e-06, atol=1e-07)
    density = _qsc_density(110)
    result = channel._evolve(density)
    assert result.dims() == (3,)
    np.testing.assert_allclose(result.data, isometry @ density @ isometry.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('output_dim', [2, 3])
@pytest.mark.parametrize('method', ['conjugate', 'transpose', 'adjoint'])
def test_qsc_r1_complex_transformations_and_involutions_s2_9(generalized, output_dim, method):
    left = _qsc_ops(111, output_dim=output_dim)
    right = _qsc_ops(112, output_dim=output_dim) if generalized else None
    channel = Kraus((left, right))
    original_choi = _qsc_choi(left, right)
    original_superop = _qsc_superop(left, right)
    if method == 'conjugate':
        transform = lambda matrix: matrix.conj()
    elif method == 'transpose':
        transform = lambda matrix: matrix.T
    else:
        transform = lambda matrix: matrix.conj().T
    expected_left = [transform(matrix) for matrix in left]
    expected_right = [transform(matrix) for matrix in right] if generalized else None
    result = getattr(channel, method)()
    expected_choi = _qsc_choi(expected_left, expected_right)
    assert np.linalg.norm(expected_choi - original_choi) > 0.001
    _qsc_assert_map(result, expected_left, expected_right)
    np.testing.assert_allclose(SuperOp(result).data, transform(original_superop), rtol=1e-06, atol=1e-07)
    if method == 'conjugate':
        assert result.input_dims() == channel.input_dims()
        assert result.output_dims() == channel.output_dims()
    else:
        assert result.input_dims() == channel.output_dims()
        assert result.output_dims() == channel.input_dims()
    _qsc_assert_map(getattr(result, method)(), left, right)
    _qsc_assert_map(channel, left, right)
    _qsc_assert_representations(channel.conjugate().transpose(), _qsc_choi([matrix.conj().T for matrix in left], [matrix.conj().T for matrix in right] if generalized else None), original_superop.conj().T)

def test_qsc_r1_unitary_adjoint_is_a_nontrivial_channel_inverse_s2_10():
    unitary = _qsc_unitary(113)
    channel = Kraus(unitary)
    inverse = channel.adjoint()
    assert np.linalg.norm(SuperOp(channel).data - SuperOp(inverse).data) > 0.001
    _qsc_assert_map(channel.compose(inverse), [np.eye(2)])
    _qsc_assert_map(inverse.compose(channel), [np.eye(2)])
    density = _qsc_density(114)
    recovered = inverse._evolve(channel._evolve(density))
    np.testing.assert_allclose(recovered.data, density, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r1_compose_all_standard_and_generalized_pairings_s2_11(generalized_a, generalized_b, front):
    left_a = _qsc_ops(115, count=2)
    left_b = _qsc_ops(116, count=3)
    right_a = _qsc_ops(117, count=2) if generalized_a else left_a
    right_b = _qsc_ops(118, count=3) if generalized_b else left_b
    a = Kraus((left_a, right_a if generalized_a else None))
    b = Kraus((left_b, right_b if generalized_b else None))
    super_a = _qsc_superop(left_a, right_a)
    super_b = _qsc_superop(left_b, right_b)
    assert np.linalg.norm(super_a @ super_b - super_b @ super_a) > 0.001
    if front:
        expected_left = [x @ y for x in left_a for y in left_b]
        expected_right = [x @ y for x in right_a for y in right_b]
        expected_superop = super_a @ super_b
    else:
        expected_left = [y @ x for y in left_b for x in left_a]
        expected_right = [y @ x for y in right_b for x in right_a]
        expected_superop = super_b @ super_a
    result = a.compose(b, front=front)
    _qsc_assert_map(result, expected_left, expected_right)
    np.testing.assert_allclose(SuperOp(result).data, expected_superop, rtol=1e-06, atol=1e-07)
    _qsc_assert_map(a, left_a, right_a)
    _qsc_assert_map(b, left_b, right_b)

@pytest.mark.parametrize('representation', ['operator', 'choi', 'superop'])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r1_compose_converts_other_representations_s2_12(representation, front):
    left = _qsc_ops(119)
    right = _qsc_ops(120)
    unitary = _qsc_unitary(121)
    channel = Kraus((left, right))
    if representation == 'operator':
        other = Operator(unitary)
    elif representation == 'choi':
        other = Choi(Kraus(unitary))
    else:
        other = SuperOp(Kraus(unitary))
    expected_left = [matrix @ unitary if front else unitary @ matrix for matrix in left]
    expected_right = [matrix @ unitary if front else unitary @ matrix for matrix in right]
    _qsc_assert_map(channel.compose(other, front=front), expected_left, expected_right)

def test_qsc_r1_rectangular_composition_tracks_input_and_output_dimensions_s2_13():
    left_a = _qsc_ops(122, output_dim=3, input_dim=2)
    right_a = _qsc_ops(123, output_dim=3, input_dim=2)
    left_b = _qsc_ops(124, output_dim=4, input_dim=3)
    a = Kraus((left_a, right_a), input_dims=(2,), output_dims=(3,))
    b = Kraus(left_b, input_dims=(3,), output_dims=(2, 2))
    expected_left = [y @ x for y in left_b for x in left_a]
    expected_right = [y @ x for y in left_b for x in right_a]
    for result in (a.compose(b), b.compose(a, front=True)):
        _qsc_assert_map(result, expected_left, expected_right)
        assert result.input_dims() == (2,)
        assert result.output_dims() == (2, 2)

@pytest.mark.parametrize('qubit', [0, 1])
@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('generalized_local', [False, True])
def test_qsc_r1_subsystem_composition_explicit_and_bound_qargs_s2_14(qubit, front, generalized_local):
    full_left = _qsc_ops(125, output_dim=4, input_dim=4)
    full_right = _qsc_ops(126, output_dim=4, input_dim=4)
    local_left = _qsc_ops(127)
    local_right = _qsc_ops(128) if generalized_local else local_left
    full = Kraus((full_left, full_right))
    local = Kraus((local_left, local_right if generalized_local else None))
    embedded_left = [_qsc_embed_qubit(matrix, qubit) for matrix in local_left]
    embedded_right = [_qsc_embed_qubit(matrix, qubit) for matrix in local_right]
    if front:
        expected_left = [a @ b for a in full_left for b in embedded_left]
        expected_right = [a @ b for a in full_right for b in embedded_right]
    else:
        expected_left = [b @ a for b in embedded_left for a in full_left]
        expected_right = [b @ a for b in embedded_right for a in full_right]
    explicit = full.compose(local, qargs=[qubit], front=front)
    bound = full.compose(local(qubit), front=front)
    for result in (explicit, bound):
        _qsc_assert_map(result, expected_left, expected_right)
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)

@pytest.mark.parametrize('front', [False, True])
def test_qsc_r1_composition_respects_permuted_two_qubit_qargs_s2_15(front):
    a = _qsc_unitary(129, dim=4)
    b = _qsc_unitary(130, dim=4)
    swap = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
    permuted_b = swap @ b @ swap
    expected = a @ permuted_b if front else permuted_b @ a
    result = Kraus(a).compose(Kraus(b), qargs=[1, 0], front=front)
    _qsc_assert_map(result, [expected])
    assert np.linalg.norm(_qsc_choi([b]) - _qsc_choi([permuted_b])) > 0.001

@pytest.mark.parametrize('generalized_a', [False, True])
@pytest.mark.parametrize('generalized_b', [False, True])
@pytest.mark.parametrize('method', ['tensor', 'expand'])
def test_qsc_r1_tensor_and_expand_preserve_order_and_generalized_sides_s2_16(generalized_a, generalized_b, method):
    left_a = _qsc_ops(131)
    left_b = _qsc_ops(132)
    right_a = _qsc_ops(133) if generalized_a else left_a
    right_b = _qsc_ops(134) if generalized_b else left_b
    a = Kraus((left_a, right_a if generalized_a else None))
    b = Kraus((left_b, right_b if generalized_b else None))
    if method == 'tensor':
        expected_left = [np.kron(x, y) for x in left_a for y in left_b]
        expected_right = [np.kron(x, y) for x in right_a for y in right_b]
    else:
        expected_left = [np.kron(y, x) for y in left_b for x in left_a]
        expected_right = [np.kron(y, x) for y in right_b for x in right_a]
    result = getattr(a, method)(b)
    _qsc_assert_map(result, expected_left, expected_right)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    _qsc_assert_map(a, left_a, right_a)
    _qsc_assert_map(b, left_b, right_b)

def test_qsc_r1_rectangular_tensor_and_expand_dimension_order_s2_17():
    left = _qsc_ops(135, output_dim=3, input_dim=2)
    right = _qsc_ops(136, output_dim=3, input_dim=2)
    unitary = _qsc_unitary(137)
    channel = Kraus((left, right), input_dims=(2,), output_dims=(3,))
    tensor = channel.tensor(Operator(unitary))
    expand = channel.expand(Operator(unitary))
    _qsc_assert_map(tensor, [np.kron(matrix, unitary) for matrix in left], [np.kron(matrix, unitary) for matrix in right])
    _qsc_assert_map(expand, [np.kron(unitary, matrix) for matrix in left], [np.kron(unitary, matrix) for matrix in right])
    assert tensor.input_dims() == expand.input_dims() == (2, 2)
    assert tensor.output_dims() == (2, 3)
    assert expand.output_dims() == (3, 2)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('representation', ['kraus', 'choi', 'superop', 'operator', 'array'])
def test_qsc_r1_addition_and_subtraction_are_linear_maps_s2_18(generalized, representation):
    left = _qsc_ops(138)
    right = _qsc_ops(139) if generalized else None
    channel = Kraus((left, right))
    other_left = [_qsc_unitary(140)]
    other_channel = Kraus(other_left)
    other_choi = _qsc_choi(other_left)
    other_superop = _qsc_superop(other_left)
    if representation == 'kraus':
        other = other_channel
    elif representation == 'choi':
        other = Choi(other_channel)
    elif representation == 'superop':
        other = SuperOp(other_channel)
    elif representation == 'operator':
        other = Operator(other_left[0])
    else:
        other = other_choi.copy()
    original_choi = _qsc_choi(left, right)
    original_superop = _qsc_superop(left, right)
    _qsc_assert_representations(channel + other, original_choi + other_choi, original_superop + other_superop)
    _qsc_assert_representations(channel - other, original_choi - other_choi, original_superop - other_superop)
    _qsc_assert_map(channel, left, right)
    _qsc_assert_map(other_channel, other_left)

@pytest.mark.parametrize('qubit', [0, 1])
def test_qsc_r1_addition_and_subtraction_embed_bound_subsystem_channels_s2_19(qubit):
    full_left = _qsc_ops(141, output_dim=4, input_dim=4)
    full_right = _qsc_ops(142, output_dim=4, input_dim=4)
    local_left = _qsc_ops(143)
    local_right = _qsc_ops(144)
    full = Kraus((full_left, full_right))
    local = Kraus((local_left, local_right))
    embedded_left = [_qsc_embed_qubit(matrix, qubit) for matrix in local_left]
    embedded_right = [_qsc_embed_qubit(matrix, qubit) for matrix in local_right]
    full_choi = _qsc_choi(full_left, full_right)
    full_superop = _qsc_superop(full_left, full_right)
    local_choi = _qsc_choi(embedded_left, embedded_right)
    local_superop = _qsc_superop(embedded_left, embedded_right)
    _qsc_assert_representations(full + local(qubit), full_choi + local_choi, full_superop + local_superop)
    _qsc_assert_representations(full - local(qubit), full_choi - local_choi, full_superop - local_superop)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0.0, 0.37, 2.4, -0.61, 0.23 + 0.47j, 0.4j, complex(0.37, 0.0)])
def test_qsc_r1_scalar_multiplication_scales_channel_not_operator_amplitudes_s2_20(generalized, scalar):
    left = _qsc_ops(145)
    right = _qsc_ops(146) if generalized else None
    channel = Kraus((left, right))
    original_choi = _qsc_choi(left, right)
    original_superop = _qsc_superop(left, right)
    for result in (channel * scalar, scalar * channel):
        _qsc_assert_representations(result, scalar * original_choi, scalar * original_superop)
    _qsc_assert_map(channel, left, right)

def test_qsc_r1_complex_division_and_generalized_cancellation_s2_21():
    left = _qsc_ops(147)
    right = _qsc_ops(148)
    channel = Kraus((left, right))
    divisor = 0.31 - 0.43j
    _qsc_assert_representations(channel / divisor, _qsc_choi(left, right) / divisor, _qsc_superop(left, right) / divisor)
    _qsc_assert_representations(channel - channel, np.zeros((4, 4), dtype=complex), np.zeros((4, 4), dtype=complex))

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('input_form', ['vector', 'statevector', 'matrix', 'densitymatrix'])
def test_qsc_r1_evolve_rectangular_channel_matches_bilinear_action_s2_22(generalized, input_form):
    left = _qsc_ops(149, output_dim=3, input_dim=2)
    right = _qsc_ops(150, output_dim=3, input_dim=2) if generalized else None
    channel = Kraus((left, right))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    if input_form in ('vector', 'statevector'):
        density = np.outer(psi, psi.conj())
        state = psi if input_form == 'vector' else Statevector(psi)
    else:
        density = _qsc_density(151)
        state = density if input_form == 'matrix' else DensityMatrix(density)
    expected = _qsc_action(left, density, right)
    result = channel._evolve(state)
    assert isinstance(result, DensityMatrix)
    assert result.dims() == (3,)
    np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(DensityMatrix(density).evolve(channel).data, expected, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(expected) - 1.0) > 0.001

@pytest.mark.parametrize('qubit', [0, 1])
@pytest.mark.parametrize('pure', [False, True])
def test_qsc_r1_subsystem_evolution_obeys_little_endian_qubit_order_s2_23(qubit, pure):
    operators = _qsc_damping(152, gamma=0.37)
    channel = Kraus(operators)
    if pure:
        psi = np.array([0.11 + 0.23j, 0.37 - 0.19j, -0.41 + 0.13j, 0.29 + 0.53j])
        psi /= np.linalg.norm(psi)
        density = np.outer(psi, psi.conj())
        state = Statevector(psi)
    else:
        density = _qsc_density(154, dim=4)
        state = DensityMatrix(density)
    embedded = [_qsc_embed_qubit(operator, qubit) for operator in operators]
    expected = _qsc_action(embedded, density)
    actual = channel._evolve(state, qargs=[qubit])
    assert actual.dims() == (2, 2)
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(DensityMatrix(density).evolve(channel, qargs=[qubit]).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual.data), 1.0, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh(actual.data).min() >= -1e-10
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    for observable in (np.kron(np.eye(2), y), np.kron(y, np.eye(2))):
        np.testing.assert_allclose(np.trace(observable @ actual.data), np.trace(observable @ expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_instruction', [False, True])
def test_qsc_r1_phase_rich_circuit_and_instruction_construction_s2_24(as_instruction):
    circuit = QuantumCircuit(2)
    circuit.rz(0.37, 0)
    circuit.ry(0.73, 1)
    circuit.cx(1, 0)
    circuit.p(-0.29, 1)
    circuit.rx(0.41, 0)
    circuit.global_phase = 0.19
    rz = np.diag([np.exp(-0.185j), np.exp(0.185j)])
    ry = np.array([[np.cos(0.365), -np.sin(0.365)], [np.sin(0.365), np.cos(0.365)]])
    rx = np.array([[np.cos(0.205), -1j * np.sin(0.205)], [-1j * np.sin(0.205), np.cos(0.205)]])
    phase = np.diag([1.0, np.exp(-0.29j)])
    cx = np.eye(4, dtype=complex)[[0, 1, 3, 2]]
    expected = np.exp(0.19j) * np.kron(np.eye(2), rx) @ np.kron(phase, np.eye(2)) @ cx @ np.kron(ry, np.eye(2)) @ np.kron(np.eye(2), rz)
    data = circuit.to_instruction() if as_instruction else circuit
    channel = Kraus(data)
    _qsc_assert_map(channel, [expected])
    assert channel.is_cptp()
    assert channel.input_dims() == channel.output_dims() == (2, 2)
    density = _qsc_density(155, dim=4)
    np.testing.assert_allclose(channel._evolve(density).data, expected @ density @ expected.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_noisy_instruction_roundtrip_and_reset_semantics_s2_25():
    operators = _qsc_damping(156, gamma=0.43)
    instruction = Kraus(operators).to_instruction()
    assert isinstance(instruction, Instruction)
    _qsc_assert_map(Kraus(instruction), operators)
    circuit = QuantumCircuit(1)
    circuit.reset(0)
    circuit.rx(0.73, 0)
    rotation = np.array([[np.cos(0.365), -1j * np.sin(0.365)], [-1j * np.sin(0.365), np.cos(0.365)]])
    reset_operators = [rotation @ np.array([[1, 0], [0, 0]], dtype=complex), rotation @ np.array([[0, 1], [0, 0]], dtype=complex)]
    channel = Kraus(circuit.to_instruction())
    _qsc_assert_map(channel, reset_operators)
    density = _qsc_density(158)
    expected = np.outer(rotation[:, 0], rotation[:, 0].conj())
    np.testing.assert_allclose(channel._evolve(density).data, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('data, message', [([], 'Invalid input'), (np.zeros((2, 2, 2)), 'Invalid input'), (([], None), 'Invalid input'), ([np.eye(2), np.eye(3)], 'different dimensions'), (([np.eye(2), np.eye(3)], None), 'different dimensions'), (([np.eye(2), np.eye(2)], [np.eye(3)]), 'different dimensions')])
def test_qsc_r1_invalid_constructor_data_raises_qiskit_error_s2_26(data, message):
    with pytest.raises(QiskitError, match=message):
        Kraus(data)

@pytest.mark.parametrize('dimension_keyword', ['input_dims', 'output_dims'])
def test_qsc_r1_constructor_rejects_inconsistent_explicit_dimensions_s2_27(dimension_keyword):
    with pytest.raises(QiskitError):
        Kraus(_qsc_unitary(159), **{dimension_keyword: (3,)})

def test_qsc_r1_invalid_operation_preconditions_s2_28():
    channel = Kraus(_qsc_damping(160))
    incompatible = Kraus(_qsc_unitary(162, dim=3))
    for front in (False, True):
        with pytest.raises(QiskitError, match='dimensions'):
            channel.compose(incompatible, front=front)
    with pytest.raises(QiskitError, match='dimension'):
        channel._add(incompatible)
    with pytest.raises(QiskitError, match='other is not a number'):
        channel._multiply('invalid')
    with pytest.raises(QiskitError):
        channel._evolve(_qsc_density(163, dim=3))
    _qsc_assert_map(channel, _qsc_damping(160))

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, Operator
from qiskit.quantum_info.operators.channel.kraus import Choi, Instruction, Kraus, QiskitError, QuantumCircuit, SuperOp, _is_matrix
_RTOL = 1e-06
_ATOL = 1e-07

def _qsc_ops_s3(seed, output_dim=2, input_dim=2, count=2):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(output_dim, input_dim)) + 1j * rng.normal(size=(output_dim, input_dim))) / 4 for _ in range(count)]

def _qsc_unitary_s3(seed, dim):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_density_s3(seed, dim):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _qsc_choi_s3(left, right=None):
    right = left if right is None else right
    size = left[0].size
    return sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)), np.zeros((size, size), dtype=complex))

def _qsc_superop_s3(left, right=None):
    right = left if right is None else right
    output_dim, input_dim = left[0].shape
    return sum((np.kron(b.conj(), a) for a, b in zip(left, right)), np.zeros((output_dim ** 2, input_dim ** 2), dtype=complex))

def _qsc_action_s3(left, state, right=None):
    right = left if right is None else right
    output_dim = left[0].shape[0]
    return sum((a @ state @ b.conj().T for a, b in zip(left, right)), np.zeros((output_dim, output_dim), dtype=complex))

def _qsc_assert_map_s3(channel, left, right=None):
    """Check the map, not a particular Kraus decomposition."""
    output_dim, input_dim = left[0].shape
    assert np.prod(channel.input_dims()) == input_dim
    assert np.prod(channel.output_dims()) == output_dim
    expected_choi = _qsc_choi_s3(left, right)
    expected_superop = _qsc_superop_s3(left, right)
    actual_choi = Choi(channel).data
    actual_superop = SuperOp(channel).data
    assert actual_choi.shape == expected_choi.shape
    assert actual_superop.shape == expected_superop.shape
    np.testing.assert_allclose(actual_choi, expected_choi, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(actual_superop, expected_superop, rtol=_RTOL, atol=_ATOL)
    rho = _qsc_density_s3(902, input_dim)
    expected_output = _qsc_action_s3(left, rho, right)
    evolved = channel._evolve(rho)
    assert evolved.data.shape == (output_dim, output_dim)
    np.testing.assert_allclose(evolved.data, expected_output, rtol=_RTOL, atol=_ATOL)
    data = channel.data
    actual_left, actual_right = data if isinstance(data, tuple) else (data, None)
    np.testing.assert_allclose(_qsc_action_s3(actual_left, rho, actual_right), expected_output, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('value, expected', [(np.array([[1 + 2j, 3], [4j, 5 - 1j]]), True), ([[1 + 2j, 3], [4j, 5 - 1j]], True), (((1 + 2j, 3), (4j, 5 - 1j)), True), (np.zeros((3, 2), dtype=complex), True), (np.zeros((0, 2)), True), (np.array(2 + 3j), False), (np.array([1, 2j]), False), (np.zeros((2, 2, 2)), False), ([np.eye(2), 1j * np.eye(2)], False), ([], False)])
def test_qsc_r2_is_matrix_checks_rank_not_entries_s3_1(value, expected):
    assert _is_matrix(value) is expected

@pytest.mark.parametrize('form', ['array', 'nested_list', 'nested_tuple', 'operators', 'paired_none', 'paired_equal', 'generalized'])
def test_qsc_r2_constructor_forms_preserve_complex_rectangular_map_s3_2(form):
    count = 1 if form in {'array', 'nested_list', 'nested_tuple'} else 2
    left = _qsc_ops_s3(101, output_dim=3, count=count)
    right = None
    if form == 'array':
        data = left[0]
    elif form == 'nested_list':
        data = left[0].tolist()
    elif form == 'nested_tuple':
        data = tuple((tuple(row) for row in left[0]))
    elif form == 'operators':
        data = left
    elif form == 'paired_none':
        data = (left, None)
    elif form == 'paired_equal':
        data = (left, [a.copy() for a in left])
    else:
        right = _qsc_ops_s3(102, output_dim=3)
        data = (left, right)
    channel = Kraus(data, input_dims=(2,), output_dims=(3,))
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    _qsc_assert_map_s3(channel, left, right)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('representation', ['choi', 'superop', 'kraus'])
def test_qsc_r2_representation_conversion_has_independent_matrix_oracle_s3_3(generalized, representation):
    left = _qsc_ops_s3(110, output_dim=3)
    right = _qsc_ops_s3(111, output_dim=3) if generalized else None
    dims = {'input_dims': (2,), 'output_dims': (3,)}
    if representation == 'choi':
        source = Choi(_qsc_choi_s3(left, right), **dims)
    elif representation == 'superop':
        source = SuperOp(_qsc_superop_s3(left, right), **dims)
    else:
        source = Kraus((left, right), **dims)
    result = Kraus(source)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (3,)
    _qsc_assert_map_s3(result, left, right)
    _qsc_assert_map_s3(Kraus(Choi(result)), left, right)
    _qsc_assert_map_s3(Kraus(SuperOp(result)), left, right)

def test_qsc_r2_operator_conversion_preserves_rectangular_linear_map_s3_4():
    matrix = _qsc_ops_s3(120, output_dim=3, count=1)[0]
    operator = Operator(matrix, input_dims=(2,), output_dims=(3,))
    _qsc_assert_map_s3(Kraus(operator), [matrix])

def test_qsc_r2_cptp_rotated_amplitude_damping_on_phase_rich_states_s3_5():
    probability = 0.37
    damping = [np.diag([1.0, np.sqrt(1 - probability)]).astype(complex), np.array([[0, np.sqrt(probability)], [0, 0]], dtype=complex)]
    before = _qsc_unitary_s3(130, 2)
    after = _qsc_unitary_s3(131, 2)
    operators = [after @ k @ before for k in damping]
    channel = Kraus(operators)
    completeness = sum((k.conj().T @ k for k in operators))
    row_completeness = sum((k @ k.conj().T for k in operators))
    np.testing.assert_allclose(completeness, np.eye(2), atol=1e-12)
    assert np.linalg.norm(row_completeness - np.eye(2)) > 0.1
    assert channel.is_cptp()
    _qsc_assert_map_s3(channel, operators)
    vectors = [np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]), np.array([1, 1], dtype=complex) / np.sqrt(2), np.array([1, 1j], dtype=complex) / np.sqrt(2)]
    for state in [_qsc_density_s3(132, 2)] + vectors:
        rho = np.outer(state, state.conj()) if state.ndim == 1 else state
        actual = channel._evolve(state).data
        np.testing.assert_allclose(actual, _qsc_action_s3(operators, rho), rtol=_RTOL, atol=_ATOL)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual), 1, atol=1e-12)
        assert np.linalg.eigvalsh(actual).min() >= -1e-12
    assert not Kraus([0.8 * k for k in operators]).is_cptp()
    right = [np.exp(0.31j) * operators[0], np.exp(0.73j) * operators[1]]
    generalized = Kraus((operators, right))
    assert np.linalg.norm(_qsc_choi_s3(operators, right) - _qsc_choi_s3(operators, right).conj().T) > 0.1
    assert not generalized.is_cptp()
    _qsc_assert_map_s3(generalized, operators, right)

def test_qsc_r2_cptp_rectangular_isometry_and_tolerance_boundaries_s3_6():
    isometry = _qsc_unitary_s3(140, 3)[:, :2]
    channel = Kraus([isometry])
    assert channel.is_cptp()
    assert not channel.adjoint().is_cptp()
    _qsc_assert_map_s3(channel, [isometry])
    delta = 4e-05
    matrix = np.sqrt(1 + delta) * _qsc_unitary_s3(141, 2)
    near_tp = Kraus([matrix])
    np.testing.assert_allclose(matrix.conj().T @ matrix, (1 + delta) * np.eye(2), atol=1e-12)
    assert not near_tp.is_cptp(atol=delta / 4, rtol=0)
    assert near_tp.is_cptp(atol=2 * delta, rtol=0)
    assert not near_tp.is_cptp(atol=1e-12, rtol=delta / 4)
    assert near_tp.is_cptp(atol=1e-12, rtol=2 * delta)
    assert near_tp.is_cptp(atol=2 * delta)
    assert near_tp.is_cptp(rtol=2 * delta)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('operation', ['conjugate', 'transpose', 'adjoint'])
def test_qsc_r2_rectangular_involutions_transform_both_kraus_sides_s3_7(generalized, operation):
    left = _qsc_ops_s3(150, output_dim=3)
    right = _qsc_ops_s3(151, output_dim=3) if generalized else None
    channel = Kraus((left, right))
    original_choi = _qsc_choi_s3(left, right)
    original_superop = _qsc_superop_s3(left, right)
    if operation == 'conjugate':
        expected_left = [a.conj() for a in left]
        expected_right = None if right is None else [b.conj() for b in right]
        expected_superop = original_superop.conj()
        expected_input, expected_output = ((2,), (3,))
    elif operation == 'transpose':
        expected_left = [a.T for a in left]
        expected_right = None if right is None else [b.T for b in right]
        expected_superop = original_superop.T
        expected_input, expected_output = ((3,), (2,))
    else:
        expected_left = [a.conj().T for a in left]
        expected_right = None if right is None else [b.conj().T for b in right]
        expected_superop = original_superop.conj().T
        expected_input, expected_output = ((3,), (2,))
    result = getattr(channel, operation)()
    assert result.input_dims() == expected_input
    assert result.output_dims() == expected_output
    _qsc_assert_map_s3(result, expected_left, expected_right)
    np.testing.assert_allclose(SuperOp(result).data, expected_superop, rtol=_RTOL, atol=_ATOL)
    _qsc_assert_map_s3(getattr(result, operation)(), left, right)
    np.testing.assert_allclose(Choi(channel).data, original_choi, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r2_adjoint_satisfies_complex_hilbert_schmidt_duality_s3_8(generalized):
    left = _qsc_ops_s3(160, output_dim=3)
    right = _qsc_ops_s3(161, output_dim=3) if generalized else None
    channel = Kraus((left, right))
    x = _qsc_ops_s3(162, count=1)[0]
    y = _qsc_ops_s3(163, output_dim=3, input_dim=3, count=1)[0]
    mapped_x = (SuperOp(channel).data @ x.reshape(-1, order='F')).reshape((3, 3), order='F')
    mapped_y = (SuperOp(channel.adjoint()).data @ y.reshape(-1, order='F')).reshape((2, 2), order='F')
    np.testing.assert_allclose(mapped_x, _qsc_action_s3(left, x, right), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.vdot(y, mapped_x), np.vdot(mapped_y, x), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(Choi(channel.conjugate().transpose()).data, Choi(channel.adjoint()).data, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('left_generalized', [False, True])
@pytest.mark.parametrize('right_generalized', [False, True])
@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_compose_noncommuting_maps_all_generalized_cases_s3_9(left_generalized, right_generalized, front):
    a = _qsc_ops_s3(170)
    ar = _qsc_ops_s3(171) if left_generalized else a
    b = _qsc_ops_s3(172)
    br = _qsc_ops_s3(173) if right_generalized else b
    first = Kraus((a, ar if left_generalized else None))
    second = Kraus((b, br if right_generalized else None))
    assert np.linalg.norm(a[0] @ b[0] - b[0] @ a[0]) > 0.001
    if front:
        expected_left = [x @ y for x in a for y in b]
        expected_right = [x @ y for x in ar for y in br]
        expected_superop = _qsc_superop_s3(a, ar) @ _qsc_superop_s3(b, br)
    else:
        expected_left = [y @ x for y in b for x in a]
        expected_right = [y @ x for y in br for x in ar]
        expected_superop = _qsc_superop_s3(b, br) @ _qsc_superop_s3(a, ar)
    result = first.compose(second, front=front)
    _qsc_assert_map_s3(result, expected_left, expected_right)
    np.testing.assert_allclose(SuperOp(result).data, expected_superop, rtol=_RTOL, atol=_ATOL)
    _qsc_assert_map_s3(first, a, ar)
    _qsc_assert_map_s3(second, b, br)

@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_rectangular_composition_tracks_input_and_output_spaces_s3_10(front):
    a = _qsc_ops_s3(180, output_dim=3, input_dim=2)
    b = _qsc_ops_s3(181, output_dim=2, input_dim=3)
    result = Kraus(a).compose(Kraus(b), front=front)
    if front:
        expected = [x @ y for x in a for y in b]
        dims = (3,)
    else:
        expected = [y @ x for y in b for x in a]
        dims = (2,)
    assert result.input_dims() == dims
    assert result.output_dims() == dims
    _qsc_assert_map_s3(result, expected)

@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_compose_accepts_operator_conversion_s3_11(front):
    a = _qsc_ops_s3(190)
    b = _qsc_ops_s3(191, count=1)[0]
    result = Kraus(a).compose(Operator(b), front=front)
    expected = [x @ b for x in a] if front else [b @ x for x in a]
    _qsc_assert_map_s3(result, expected)

@pytest.mark.parametrize('qarg', [0, 1])
@pytest.mark.parametrize('front', [False, True])
@pytest.mark.parametrize('generalized', [False, True])
def test_qsc_r2_subsystem_compose_explicit_and_attached_qargs_s3_12(qarg, front, generalized):
    full = _qsc_ops_s3(200, output_dim=4, input_dim=4)
    local = _qsc_ops_s3(201)
    local_right = _qsc_ops_s3(202) if generalized else local
    channel = Kraus(full)
    other = Kraus((local, local_right if generalized else None))
    if qarg == 0:
        embedded = [np.kron(np.eye(2), k) for k in local]
        embedded_right = [np.kron(np.eye(2), k) for k in local_right]
    else:
        embedded = [np.kron(k, np.eye(2)) for k in local]
        embedded_right = [np.kron(k, np.eye(2)) for k in local_right]
    if front:
        expected_left = [a @ b for a in full for b in embedded]
        expected_right = [a @ b for a in full for b in embedded_right]
    else:
        expected_left = [b @ a for b in embedded for a in full]
        expected_right = [b @ a for b in embedded_right for a in full]
    explicit = channel.compose(other, qargs=[qarg], front=front)
    attached = channel.compose(other([qarg]), front=front)
    _qsc_assert_map_s3(explicit, expected_left, expected_right)
    _qsc_assert_map_s3(attached, expected_left, expected_right)
    assert explicit.input_dims() == (2, 2)
    assert explicit.output_dims() == (2, 2)

@pytest.mark.parametrize('qarg', [0, 1])
@pytest.mark.parametrize('pure', [False, True])
def test_qsc_r2_evolve_subsystem_respects_little_endian_order_s3_13(qarg, pure):
    local = _qsc_ops_s3(210)
    channel = Kraus(local)
    psi = np.array([0.2, 0.3j, 0.4 * np.exp(0.37j), 0.7 * np.exp(-0.73j)])
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj()) if pure else _qsc_density_s3(211, 4)
    state = psi if pure else DensityMatrix(rho, dims=(2, 2))
    on_zero = [np.kron(np.eye(2), k) for k in local]
    on_one = [np.kron(k, np.eye(2)) for k in local]
    expected_zero = _qsc_action_s3(on_zero, rho)
    expected_one = _qsc_action_s3(on_one, rho)
    assert np.linalg.norm(expected_zero - expected_one) > 0.001
    result = channel._evolve(state, qargs=[qarg])
    assert result.dims() == (2, 2)
    np.testing.assert_allclose(result.data, expected_zero if qarg == 0 else expected_one, rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('qarg', [0, 1])
def test_qsc_r2_rectangular_subsystem_evolution_changes_only_target_dimension_s3_14(qarg):
    isometry = _qsc_unitary_s3(220, 3)[:, :2]
    rho = _qsc_density_s3(221, 4)
    channel = Kraus([isometry], input_dims=(2,), output_dims=(3,))
    embedded = np.kron(np.eye(2), isometry) if qarg == 0 else np.kron(isometry, np.eye(2))
    result = channel._evolve(DensityMatrix(rho, dims=(2, 2)), qargs=[qarg])
    assert result.dims() == ((3, 2) if qarg == 0 else (2, 3))
    np.testing.assert_allclose(result.data, embedded @ rho @ embedded.conj().T, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(np.trace(result.data), 1, atol=1e-12)

@pytest.mark.parametrize('a_generalized', [False, True])
@pytest.mark.parametrize('b_generalized', [False, True])
@pytest.mark.parametrize('expand', [False, True])
def test_qsc_r2_tensor_and_expand_preserve_order_and_generalized_pairing_s3_15(a_generalized, b_generalized, expand):
    a = _qsc_ops_s3(230, output_dim=3)
    ar = _qsc_ops_s3(231, output_dim=3) if a_generalized else a
    b = _qsc_ops_s3(232)
    br = _qsc_ops_s3(233) if b_generalized else b
    first = Kraus((a, ar if a_generalized else None))
    second = Kraus((b, br if b_generalized else None))
    if expand:
        result = first.expand(second)
        expected_left = [np.kron(y, x) for y in b for x in a]
        expected_right = [np.kron(y, x) for y in br for x in ar]
        output_dims = (3, 2)
    else:
        result = first.tensor(second)
        expected_left = [np.kron(x, y) for x in a for y in b]
        expected_right = [np.kron(x, y) for x in ar for y in br]
        output_dims = (2, 3)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == output_dims
    _qsc_assert_map_s3(result, expected_left, expected_right)
    _qsc_assert_map_s3(first, a, ar)
    _qsc_assert_map_s3(second, b, br)

@pytest.mark.parametrize('operation', ['tensor', 'expand'])
def test_qsc_r2_tensor_operations_convert_non_kraus_operand_s3_16(operation):
    a = _qsc_ops_s3(240)
    b = _qsc_unitary_s3(241, 2)
    result = getattr(Kraus(a), operation)(Operator(b))
    expected = [np.kron(k, b) for k in a] if operation == 'tensor' else [np.kron(b, k) for k in a]
    _qsc_assert_map_s3(result, expected)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('subtract', [False, True])
def test_qsc_r2_addition_and_subtraction_are_linear_maps_s3_17(generalized, subtract):
    a = _qsc_ops_s3(250)
    ar = _qsc_ops_s3(251) if generalized else a
    b = _qsc_ops_s3(252)
    br = _qsc_ops_s3(253) if generalized else b
    first = Kraus((a, ar if generalized else None))
    second = Kraus((b, br if generalized else None))
    sign = -1 if subtract else 1
    result = first - second if subtract else first + second
    _qsc_assert_map_s3(result, a + [sign * k for k in b], ar + br)
    if not subtract:
        _qsc_assert_map_s3(first._add(second), a + b, ar + br)
    _qsc_assert_map_s3(first, a, ar)
    _qsc_assert_map_s3(second, b, br)

@pytest.mark.parametrize('subtract', [False, True])
def test_qsc_r2_arithmetic_converts_raw_choi_operand_s3_18(subtract):
    a = _qsc_ops_s3(260)
    b = _qsc_ops_s3(261)
    raw_choi = _qsc_choi_s3(b)
    first = Kraus(a)
    result = first - raw_choi if subtract else first + raw_choi
    sign = -1 if subtract else 1
    _qsc_assert_map_s3(result, a + [sign * k for k in b], a + b)

@pytest.mark.parametrize('qarg', [0, 1])
@pytest.mark.parametrize('subtract', [False, True])
def test_qsc_r2_arithmetic_with_attached_qargs_embeds_identity_channel_s3_19(qarg, subtract):
    full = _qsc_ops_s3(270, output_dim=4, input_dim=4)
    local = _qsc_ops_s3(271)
    right = _qsc_ops_s3(272)
    first = Kraus(full)
    second = Kraus((local, right))
    if qarg == 0:
        embedded = [np.kron(np.eye(2), k) for k in local]
        embedded_right = [np.kron(np.eye(2), k) for k in right]
    else:
        embedded = [np.kron(k, np.eye(2)) for k in local]
        embedded_right = [np.kron(k, np.eye(2)) for k in right]
    sign = -1 if subtract else 1
    result = first - second([qarg]) if subtract else first + second([qarg])
    _qsc_assert_map_s3(result, full + [sign * k for k in embedded], full + embedded_right)
    if not subtract:
        _qsc_assert_map_s3(first._add(second, qargs=[qarg]), full + embedded, full + embedded_right)

@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('scalar', [0, 0.37, 2, -1, -0.31, 0.2 + 0.7j, 1 + 0j])
def test_qsc_r2_scalar_multiplication_scales_map_not_amplitudes_s3_20(generalized, scalar):
    left = _qsc_ops_s3(280)
    right = _qsc_ops_s3(281) if generalized else left
    channel = Kraus((left, right if generalized else None))
    original = _qsc_choi_s3(left, right)
    result = channel._multiply(scalar)
    _qsc_assert_map_s3(result, [scalar * k for k in left], right)
    np.testing.assert_allclose(Choi(scalar * channel).data, scalar * original, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(Choi(channel).data, original, rtol=_RTOL, atol=_ATOL)
    assert result.input_dims() == channel.input_dims()
    assert result.output_dims() == channel.output_dims()

@pytest.mark.parametrize('as_instruction', [False, True])
@pytest.mark.parametrize('with_reset', [False, True])
def test_qsc_r2_phase_rich_circuit_and_instruction_conversion_s3_21(as_instruction, with_reset):
    circuit = QuantumCircuit(2)
    circuit.global_phase = 0.29
    circuit.ry(0.37, 0)
    circuit.rz(0.73, 1)
    circuit.cx(0, 1)
    circuit.p(-0.41, 0)
    ry = np.array([[np.cos(0.37 / 2), -np.sin(0.37 / 2)], [np.sin(0.37 / 2), np.cos(0.37 / 2)]], dtype=complex)
    rz = np.diag([np.exp(-0.73j / 2), np.exp(0.73j / 2)])
    phase = np.diag([1, np.exp(-0.41j)])
    cx = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    unitary = np.kron(np.eye(2), phase) @ cx @ np.kron(rz, np.eye(2)) @ np.kron(np.eye(2), ry)
    expected = [unitary]
    if with_reset:
        circuit.reset(1)
        reset = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
        expected = [np.kron(k, np.eye(2)) @ unitary for k in reset]
    source = circuit.to_instruction() if as_instruction else circuit
    result = Kraus(source)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    assert result.is_cptp()
    _qsc_assert_map_s3(result, expected)

@pytest.mark.parametrize('data', [[], (), np.array([1, 2j]), np.zeros((2, 2, 2)), ([], None), ([np.eye(2)], [np.eye(2)], [np.eye(2)])])
def test_qsc_r2_constructor_rejects_invalid_container_forms_s3_22(data):
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus(data)

@pytest.mark.parametrize('dimensions', [{'input_dims': (3,)}, {'output_dims': (3,)}, {'input_dims': (2, 2)}, {'output_dims': (2, 2)}])
def test_qsc_r2_constructor_rejects_inconsistent_subsystem_dimensions_s3_23(dimensions):
    with pytest.raises(QiskitError):
        Kraus(_qsc_ops_s3(290, count=1)[0], **dimensions)

@pytest.mark.parametrize('front', [False, True])
def test_qsc_r2_incompatible_compose_and_arithmetic_dimensions_raise_s3_24(front):
    qubit = Kraus([_qsc_unitary_s3(300, 2)])
    qutrit = Kraus([_qsc_unitary_s3(301, 3)])
    with pytest.raises(QiskitError, match="dimensions don't match"):
        qubit.compose(qutrit, front=front)
    with pytest.raises(QiskitError):
        qubit._add(qutrit)
    with pytest.raises(QiskitError):
        qubit + qutrit
    with pytest.raises(QiskitError):
        qubit - qutrit

@pytest.mark.parametrize('invalid', ['invalid', None, [2], np.array([2])])
def test_qsc_r2_scalar_multiplication_rejects_non_numbers_without_mutation_s3_25(invalid):
    operators = _qsc_ops_s3(310)
    channel = Kraus(operators)
    with pytest.raises(QiskitError, match='other is not a number'):
        channel._multiply(invalid)
    _qsc_assert_map_s3(channel, operators)

def test_qsc_r2_evolve_and_subsystem_compose_reject_dimension_mismatches_s3_26():
    local = Kraus([_qsc_unitary_s3(320, 2)])
    full = Kraus([_qsc_unitary_s3(321, 4)])
    with pytest.raises(QiskitError):
        local._evolve(_qsc_density_s3(322, 3))
    with pytest.raises(QiskitError):
        local._evolve(DensityMatrix(_qsc_density_s3(323, 4)), qargs=[0, 1])
    with pytest.raises(QiskitError):
        full.compose(local, qargs=[0, 1])

def test_qsc_r2_constructor_rejects_non_channel_instructions_s3_27():
    unsupported = Instruction('qsc_unsupported_instruction', 1, 0, [])
    with pytest.raises(QiskitError):
        Kraus(unsupported)
    measured = QuantumCircuit(1, 1)
    measured.ry(0.37, 0)
    measured.measure(0, 0)
    with pytest.raises(QiskitError):
        Kraus(measured)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus, QiskitError

@pytest.mark.parametrize('data, expected_error, message', [pytest.param([np.eye(2), np.ones((3, 2))], QiskitError, 'different dimensions', id='inconsistent-standard-operators'), pytest.param(([np.eye(2), np.ones((3, 2))], None), QiskitError, 'different dimensions', id='inconsistent-generalized-left-operators'), pytest.param(([np.eye(2)], [np.ones((3, 2))]), (QiskitError, ValueError), 'different dimensions|inhomogeneous shape|setting an array element with a sequence', id='inconsistent-generalized-left-right-dimensions')])
def test_qsc_r2_constructor_rejects_inconsistent_operator_shapes_s4_1(data, expected_error, message):
    with pytest.raises(expected_error, match=message):
        Kraus(data)
