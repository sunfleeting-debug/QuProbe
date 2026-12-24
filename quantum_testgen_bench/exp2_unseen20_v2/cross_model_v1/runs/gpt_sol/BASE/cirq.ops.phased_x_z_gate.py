# === Segment 0 ===
import itertools
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
ATOL = 1e-12

def _z_matrix(exponent):
    return np.diag([1.0, np.exp(1j * np.pi * exponent)])

def _x_matrix(exponent):
    phase = np.exp(1j * np.pi * exponent)
    return np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]], dtype=complex) / 2

def _expected_matrix(x, z, a):
    return _z_matrix(z + a) @ _x_matrix(x) @ _z_matrix(-a)

def _assert_equal_up_to_global_phase(actual, expected, atol=ATOL):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    index = np.unravel_index(np.argmax(np.abs(expected)), expected.shape)
    phase = actual[index] / expected[index]
    np.testing.assert_allclose(abs(phase), 1, atol=atol, rtol=0)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=0)

@pytest.mark.parametrize('x', [-2.5, -1.5, -0.5, 0, 0.37, 0.5, 1, 1.5, 2.5])
def test_unitary_matches_independent_matrix_and_preserves_complex_states_s0_1(x):
    z, a = (-0.43, 0.29)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected = _expected_matrix(x, z, a)
    actual = cirq.unitary(gate)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=ATOL, rtol=0)
    rng = np.random.default_rng(42)
    for _ in range(3):
        state = rng.normal(size=2) + 1j * rng.normal(size=2)
        state /= np.linalg.norm(state)
        output = actual @ state
        np.testing.assert_allclose(output, expected @ state, atol=ATOL, rtol=0)
        np.testing.assert_allclose(np.vdot(output, output), 1, atol=ATOL, rtol=0)

def test_decomposition_and_application_to_entangled_two_qubit_state_s0_2():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.61, axis_phase_exponent=0.23)
    q0, q1 = cirq.LineQubit.range(2)
    decomposition = list(cirq.decompose_once(gate.on(q1)))
    assert decomposition == [(cirq.Z ** (-0.23)).on(q1), (cirq.X ** 0.37).on(q1), (cirq.Z ** (0.23 - 0.61)).on(q1)]
    expected = _expected_matrix(0.37, -0.61, 0.23)
    np.testing.assert_allclose(cirq.Circuit(decomposition).unitary(), expected, atol=ATOL, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    assert abs(np.linalg.det(state.reshape(2, 2))) > 0.01
    result = cirq.Simulator(dtype=np.complex128).simulate(cirq.Circuit(gate.on(q1)), initial_state=state, qubit_order=[q0, q1])
    np.testing.assert_allclose(result.final_state_vector, np.kron(np.eye(2), expected) @ state, atol=ATOL, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(result.final_state_vector), 1, atol=ATOL, rtol=0)

@pytest.mark.parametrize('z0,y,z1', [(0, 0, 0), (0.23, -0.71, 0.42), (-1.2, 0.5, 2.3), (0.5, 1, -0.5)])
def test_zyz_constructors_match_rotation_product_s0_3(z0, y, z1):
    gate = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    radians_gate = PhasedXZGate.from_zyz_angles(z0 * np.pi, y * np.pi, z1 * np.pi)
    assert gate.x_exponent == y
    assert gate.z_exponent == z0 + z1
    assert gate.axis_phase_exponent == -z0 + 0.5
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(radians_gate), atol=ATOL, rtol=0)
    angle = np.pi * y / 2
    y_rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    expected = _z_matrix(z1) @ y_rotation @ _z_matrix(z0)
    _assert_equal_up_to_global_phase(cirq.unitary(gate), expected)

def test_from_matrix_recovers_general_unitaries_up_to_global_phase_s0_4():
    rng = np.random.default_rng(42)
    matrices = [np.eye(2), cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z), cirq.unitary(cirq.H), _expected_matrix(0.5, -0.25, 0.75)]
    for _ in range(6):
        matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, _ = np.linalg.qr(matrix)
        matrices.append(np.exp(0.37j) * q)
    for matrix in matrices:
        original = matrix.copy()
        gate = PhasedXZGate.from_matrix(matrix)
        np.testing.assert_array_equal(matrix, original)
        _assert_equal_up_to_global_phase(cirq.unitary(gate), matrix)
        assert 0 <= gate.x_exponent <= 1
        assert -1 <= gate.z_exponent <= 1
        assert -1 <= gate.axis_phase_exponent <= 1

@pytest.mark.parametrize('parameters,expected', [((-0.25, 0, 0), (0.25, 0, 1)), ((2, 0.25, 0.875), (0, 0.25, 0)), ((1.5, 0.25, 0), (0.5, 0.25, 1)), ((1, 0.5, 0.25), (1, 0, 0.5)), ((0.25, 1.5, 1.5), (0.25, -0.5, -0.5)), ((4.5, -2.5, -2.5), (0.5, -0.5, -0.5))])
def test_canonicalization_equality_hash_and_matrix_s0_5(parameters, expected):
    x, z, a = parameters
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == expected
    assert gate == canonical
    assert hash(gate) == hash(canonical)
    assert canonical._canonical() == canonical
    _assert_equal_up_to_global_phase(cirq.unitary(gate), cirq.unitary(canonical))

def test_equality_approximate_equality_and_inequality_s0_6():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    periodic = PhasedXZGate(x_exponent=2.25, z_exponent=-1.5, axis_phase_exponent=2.75)
    nearby = PhasedXZGate(x_exponent=0.25 + 1e-09, z_exponent=0.5, axis_phase_exponent=0.75)
    distinct = gate.with_z_exponent(0.625)
    assert gate == periodic
    assert hash(gate) == hash(periodic)
    assert len({gate, periodic, distinct}) == 2
    assert gate != nearby
    assert cirq.approx_eq(gate, nearby, atol=1e-08)
    assert not cirq.approx_eq(gate, distinct, atol=1e-08)
    assert gate != cirq.X

def test_properties_replacement_and_symbolic_canonicalization_s0_7():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    replacement = gate.with_z_exponent(z + 1)
    assert gate.x_exponent == x
    assert gate.z_exponent == z
    assert gate.axis_phase_exponent == a
    assert replacement.x_exponent == x
    assert replacement.z_exponent == z + 1
    assert replacement.axis_phase_exponent == a
    assert replacement != gate
    assert gate._canonical() == gate
    assert gate == PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)

def test_parameter_protocols_partial_and_recursive_resolution_s0_8():
    x, z, a, t = sympy.symbols('x z a t')
    gate = PhasedXZGate(x_exponent=x + 1, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    assert cirq.pauli_expansion(gate, default=None) is None
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    partial = cirq.resolve_parameters(gate, {'x': 0.25})
    assert partial.x_exponent == 1.25
    assert cirq.parameter_names(partial) == {'z', 'a'}
    resolver = cirq.ParamResolver({'x': t, 't': 0.25, 'z': -0.5, 'a': 0})
    nonrecursive = cirq.resolve_parameters(gate, resolver, recursive=False)
    assert nonrecursive.x_exponent == t + 1
    assert cirq.parameter_names(nonrecursive) == {'t'}
    resolved = cirq.resolve_parameters(gate, resolver, recursive=True)
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    assert resolved.x_exponent == 1.25
    assert resolved.z_exponent == -0.5
    assert resolved.axis_phase_exponent == 0
    np.testing.assert_allclose(cirq.unitary(resolved), _expected_matrix(1.25, -0.5, 0), atol=ATOL, rtol=0)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_parameter_resolution_rejects_complex_exponents_s0_9(field):
    parameters = dict(x_exponent=0, z_exponent=0, axis_phase_exponent=0)
    parameters[field] = sympy.Symbol('t')
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'t': 0.25 + 0.5j})

@pytest.mark.parametrize('value', [0, 1, np.int64(-1)])
def test_resolution_converts_real_integer_exponents_to_floats_s0_10(value):
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=t, axis_phase_exponent=t)
    resolved = cirq.resolve_parameters(gate, {'t': value})
    for exponent in (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent):
        assert isinstance(exponent, float)
        assert exponent == float(value)
    np.testing.assert_allclose(cirq.unitary(resolved), _expected_matrix(float(value), float(value), float(value)), atol=ATOL, rtol=0)

def test_inverse_supported_and_unsupported_powers_s0_11():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.61)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    assert inverse.x_exponent == -0.37
    assert inverse.z_exponent == 0.29
    assert inverse.axis_phase_exponent == -0.29 + 0.61
    np.testing.assert_allclose(cirq.unitary(inverse), cirq.unitary(gate).conj().T, atol=ATOL, rtol=0)
    np.testing.assert_allclose(cirq.unitary(inverse) @ cirq.unitary(gate), np.eye(2), atol=ATOL, rtol=0)
    assert inverse ** (-1) == gate
    for exponent in (0, 0.5, 2):
        assert gate.__pow__(exponent) is NotImplemented
        with pytest.raises(TypeError):
            _ = gate ** exponent

@pytest.mark.parametrize('turns', [-0.37, 0, 0.125, 0.5])
def test_phase_by_matches_z_conjugation_s0_12(turns):
    gate = PhasedXZGate(x_exponent=0.41, z_exponent=-0.23, axis_phase_exponent=0.17)
    phased = cirq.phase_by(gate, turns, 0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    assert phased.axis_phase_exponent == gate.axis_phase_exponent + 2 * turns
    expected = _z_matrix(2 * turns) @ cirq.unitary(gate) @ _z_matrix(-2 * turns)
    np.testing.assert_allclose(cirq.unitary(phased), expected, atol=ATOL, rtol=0)

def test_invalid_qubit_arguments_s0_13():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0, axis_phase_exponent=0)
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        gate.on()
    with pytest.raises(ValueError):
        gate.on(q0, q1)
    with pytest.raises(ValueError):
        gate.on(cirq.LineQid(0, dimension=3))
    with pytest.raises(AssertionError):
        gate._phase_by_(0.25, 1)

@pytest.mark.parametrize('x,z,a', [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.5, 0.25, -0.375), (-0.7, 1.2, 0.31)])
def test_pauli_expansion_matches_trace_coefficients_and_reconstructs_unitary_s0_14(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    matrix = _expected_matrix(x, z, a)
    basis = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion).issubset(basis)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for label, pauli in basis.items():
        coefficient = expansion.get(label, 0)
        np.testing.assert_allclose(coefficient, np.trace(pauli.conj().T @ matrix) / 2, atol=ATOL, rtol=0)
        reconstructed += coefficient * pauli
    np.testing.assert_allclose(reconstructed, matrix, atol=ATOL, rtol=0)
    np.testing.assert_allclose(sum((abs(c) ** 2 for c in expansion.values())), 1, atol=ATOL, rtol=0)

def test_repr_diagram_and_json_round_trip_s0_15():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=-0.5, axis_phase_exponent=0.125)
    expected_text = 'PhXZ(a=0.125,x=0.25,z=-0.5)'
    assert str(gate) == expected_text
    assert cirq.circuit_diagram_info(gate).wire_symbols == (expected_text,)
    assert eval(repr(gate), {'cirq': cirq}) == gate
    assert gate._json_dict_() == {'axis_phase_exponent': 0.125, 'x_exponent': 0.25, 'z_exponent': -0.5}
    restored = cirq.read_json(json_text=cirq.to_json(gate))
    assert restored == gate
    np.testing.assert_allclose(cirq.unitary(restored), cirq.unitary(gate), atol=ATOL, rtol=0)
    symbolic = gate.with_z_exponent(sympy.Symbol('theta'))
    assert eval(repr(symbolic), {'cirq': cirq, 'sympy': sympy}) == symbolic
    assert 'theta' in str(symbolic)

def test_qasm_uses_correct_u_gate_angles_s0_16():
    from cirq.circuits.qasm_output import QasmUGate
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.25, axis_phase_exponent=0.125)
    expected_gate = QasmUGate(theta=0.375, phi=-0.625, lmda=0.375)
    args = cirq.QasmArgs(version='2.0', qubit_id_map={q: 'q[0]'})
    actual = cirq.qasm(gate.on(q), args=args)
    expected = cirq.qasm(expected_gate.on(q), args=args)
    assert actual == expected
    assert 'q[0]' in actual
    assert actual.rstrip().endswith(';')
    _assert_equal_up_to_global_phase(cirq.unitary(gate), cirq.unitary(expected_gate))

@pytest.mark.parametrize('parameters,expected', [((-0.5, -0.5, 0), (0.5, 1.5, 1)), ((2, -0.5, 0.3), (0, 1.5, 0)), ((1.5, 2.5, 0), (0.5, 0.5, 1)), ((1, 0.5, 0), (1, 0, 0.25)), ((0.5, 0, -0.5), (0.5, 0, 1.5))])
def test_mod_two_canonical_helper_s0_17(parameters, expected):
    assert _canonical_xza_mod_2(*parameters) == expected
    assert _canonical_xza_mod_2(*expected) == expected
    _assert_equal_up_to_global_phase(_expected_matrix(*parameters), _expected_matrix(*expected))

def test_all_clifford_parameterizations_have_pauli_conjugation_action_s0_18():
    parameters = _clifford_as_phasedzx_params()
    assert isinstance(parameters, frozenset)
    assert len(parameters) == 28
    assert _clifford_as_phasedzx_params() is parameters
    paulis = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex)]
    representatives = []
    for x, z, a in sorted(parameters):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        matrix = cirq.unitary(gate)
        images = []
        for pauli in paulis:
            image = matrix @ pauli @ matrix.conj().T
            overlaps = np.array([np.trace(p @ image) / 2 for p in paulis])
            index = np.argmax(np.abs(overlaps))
            sign = 1 if overlaps[index].real > 0 else -1
            np.testing.assert_allclose(image, sign * paulis[index], atol=ATOL, rtol=0)
            images.append(index)
        assert len(set(images)) == 3
        if not any((abs(np.trace(previous.conj().T @ matrix)) > 2 - 1e-10 for previous in representatives)):
            representatives.append(matrix)
    assert len(representatives) == 24

def test_stabilizer_detection_matches_independent_small_parameter_grid_s0_19():
    paulis = [cirq.unitary(p) for p in (cirq.X, cirq.Y, cirq.Z)]
    for x, z, a in itertools.product((0, 0.25, 0.5, 1), repeat=3):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        matrix = _expected_matrix(x, z, a)
        expected = all((any((np.allclose(matrix @ p @ matrix.conj().T, sign * target, atol=ATOL, rtol=0) for target in paulis for sign in (-1, 1))) for p in paulis))
        assert bool(cirq.has_stabilizer_effect(gate)) == expected
        canonical = gate.canonical_clifford()
        if expected:
            assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) in _clifford_as_phasedzx_params()
            _assert_equal_up_to_global_phase(cirq.unitary(canonical), matrix)
        else:
            assert canonical is None

def test_canonical_clifford_rounds_small_errors_and_rejects_larger_errors_s0_20():
    noisy = PhasedXZGate(x_exponent=2.5 + 1e-10, z_exponent=-0.5 - 1e-10, axis_phase_exponent=-0.5 + 1e-10)
    assert cirq.has_stabilizer_effect(noisy)
    canonical = noisy.canonical_clifford()
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == (0.5, 1.5, 1.5)
    _assert_equal_up_to_global_phase(cirq.unitary(noisy), cirq.unitary(canonical), atol=2e-09)
    for field in ('x_exponent', 'z_exponent', 'axis_phase_exponent'):
        parameters = dict(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
        parameters[field] += 1e-05
        gate = PhasedXZGate(**parameters)
        assert not cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is None
