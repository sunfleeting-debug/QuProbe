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

# === Segment 1 ===
import itertools
import cirq
import numpy as np
import pytest
import sympy
from scipy.linalg import expm
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_PAULIS = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}

def _reference_phxz(x, z, a):

    def rotation(pauli, exponent):
        return np.exp(0.5j * np.pi * exponent) * expm(-0.5j * np.pi * exponent * pauli)
    return rotation(_Z, z + a) @ rotation(_X, x) @ rotation(_Z, -a)

def _assert_same_physical_unitary(actual, expected):
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, rtol=1e-07, atol=1e-08)
    for p, q in itertools.product((_X, _Y, _Z), repeat=2):
        np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ q) / 2, np.trace(expected.conj().T @ p @ expected @ q) / 2, rtol=1e-07, atol=1e-08)

@pytest.mark.parametrize('x', [0.37, -0.73, 0.5, -0.5, 1.5, 2.5])
def test_qsc_noobs_r1_unitary_decomposition_and_complex_state_action_s1_1(x):
    z, a = (-0.413, 0.271)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected = _reference_phxz(x, z, a)
    actual = cirq.unitary(gate)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)
    assert not cirq.is_parameterized(gate)
    np.testing.assert_allclose(actual, expected, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(actual.conj().T @ actual, _I, atol=1e-08)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    np.testing.assert_allclose(actual @ psi, expected @ psi, atol=1e-08)
    q = cirq.LineQubit(0)
    decomposed = cirq.Circuit(cirq.decompose_once(gate.on(q)))
    _assert_same_physical_unitary(cirq.unitary(decomposed), expected)

def test_qsc_noobs_r1_inverse_is_adjoint_not_conjugate_or_transpose_s1_2():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.413, axis_phase_exponent=0.271)
    expected = _reference_phxz(0.37, -0.413, 0.271)
    inverse = cirq.inverse(gate)
    assert gate ** 1 is gate
    assert gate.__pow__(0.5) is NotImplemented
    with pytest.raises(TypeError):
        _ = gate ** 0.5
    assert np.linalg.norm(expected - expected.conj().T) > 0.1
    assert np.linalg.norm(expected.conj().T - expected.T) > 0.1
    assert np.linalg.norm(expected.conj().T - expected.conj()) > 0.1
    np.testing.assert_allclose(cirq.unitary(inverse), expected.conj().T, atol=1e-08)
    np.testing.assert_allclose(cirq.unitary(inverse) @ expected, _I, atol=1e-08)
    np.testing.assert_allclose(cirq.unitary(cirq.inverse(inverse)), expected, atol=1e-08)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    evolved = expected @ rho @ expected.conj().T
    recovered = cirq.unitary(inverse) @ evolved @ cirq.unitary(inverse).conj().T
    np.testing.assert_allclose(recovered, rho, atol=1e-08)

@pytest.mark.parametrize('x,z,a', [(-0.37, 2.413, -2.271), (2.73, -3.413, 4.271), (0, 1.37, 0.731), (2, -0.413, 0.271), (1, 0.413, -0.271), (-1, -0.413, 0.271), (0.5, 1, 1)])
def test_qsc_noobs_r1_canonicalization_preserves_physical_action_s1_3(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    cx, cz, ca = (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent)
    assert 0 <= cx <= 1
    assert -1 < cz <= 1
    assert -1 < ca <= 1
    if cx == 0:
        assert ca == 0
    if cx == 1:
        assert cz == 0
    _assert_same_physical_unitary(cirq.unitary(canonical), _reference_phxz(x, z, a))
    assert canonical._canonical() == canonical
    assert gate == canonical
    assert hash(gate) == hash(canonical)
    mx, mz, ma = _canonical_xza_mod_2(x, z, a)
    assert 0 <= mx <= 1
    assert 0 <= mz < 2
    assert 0 <= ma < 2
    _assert_same_physical_unitary(_reference_phxz(mx, mz, ma), _reference_phxz(x, z, a))

@pytest.mark.parametrize('seed', [42, 81, 123])
def test_qsc_noobs_r1_from_matrix_generic_complex_unitary_s1_4(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(matrix)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    assert np.linalg.norm(unitary - unitary.T) > 0.01
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.01
    gate = PhasedXZGate.from_matrix(unitary)
    _assert_same_physical_unitary(cirq.unitary(gate), unitary)
    phase_shifted = PhasedXZGate.from_matrix(np.exp(0.731j) * unitary)
    _assert_same_physical_unitary(cirq.unitary(phase_shifted), unitary)

@pytest.mark.parametrize('z0,y,z1', [(0.37, -0.73, 0.413), (-1.21, 0.51, 1.73)])
def test_qsc_noobs_r1_zyz_constructors_s1_5(z0, y, z1):
    gate = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    angles_gate = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    assert gate.x_exponent == y
    assert gate.z_exponent == z0 + z1
    assert gate.axis_phase_exponent == -z0 + 0.5
    expected = expm(-0.5j * np.pi * z1 * _Z) @ expm(-0.5j * np.pi * y * _Y) @ expm(-0.5j * np.pi * z0 * _Z)
    _assert_same_physical_unitary(cirq.unitary(gate), expected)
    _assert_same_physical_unitary(cirq.unitary(angles_gate), expected)

def test_qsc_noobs_r1_pauli_expansion_all_complex_coefficients_s1_6():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.413, axis_phase_exponent=0.271)
    expected = _reference_phxz(0.37, -0.413, 0.271)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == set(_PAULIS)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for label, pauli in _PAULIS.items():
        coefficient = np.trace(pauli.conj().T @ expected) / 2
        assert abs(coefficient.real) > 0.001
        assert abs(coefficient.imag) > 0.001
        np.testing.assert_allclose(expansion[label], coefficient, atol=1e-08)
        reconstructed += expansion[label] * pauli
    np.testing.assert_allclose(reconstructed, expected, atol=1e-08)

def test_qsc_noobs_r1_phase_by_and_with_z_exponent_are_covariant_s1_7():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.413, axis_phase_exponent=0.271)
    original = _reference_phxz(0.37, -0.413, 0.271)
    turns = 0.193
    phased = cirq.phase_by(gate, turns, 0)
    basis_change = np.diag([1, np.exp(2j * np.pi * turns)])
    np.testing.assert_allclose(cirq.unitary(phased), basis_change @ original @ basis_change.conj().T, atol=1e-08)
    assert phased.axis_phase_exponent == pytest.approx(0.271 + 2 * turns)
    with pytest.raises(AssertionError):
        gate._phase_by_(turns, 1)
    replaced = gate.with_z_exponent(0.625)
    assert replaced.x_exponent == gate.x_exponent
    assert replaced.axis_phase_exponent == gate.axis_phase_exponent
    assert replaced.z_exponent == 0.625
    assert gate.z_exponent == -0.413
    np.testing.assert_allclose(cirq.unitary(replaced), _reference_phxz(0.37, 0.625, 0.271), atol=1e-08)

def test_qsc_noobs_r1_symbolic_resolution_and_recursive_contract_s1_8():
    x, z, a, t = sympy.symbols('x z a t')
    gate = PhasedXZGate(x_exponent=x + t, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a', 't'}
    assert not cirq.has_unitary(gate)
    assert gate._unitary_() is None
    assert gate._pauli_expansion_() is NotImplemented
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    partial = cirq.resolve_parameters(gate, {'x': 0.2, 't': 0.17, 'z': -0.413})
    assert cirq.parameter_names(partial) == {'a'}
    resolved = cirq.resolve_parameters(partial, {'a': 0.271})
    np.testing.assert_allclose(cirq.unitary(resolved), _reference_phxz(0.37, -0.413, 0.271), atol=1e-08)
    chained = PhasedXZGate(x_exponent=x, z_exponent=0, axis_phase_exponent=0)
    resolver = cirq.ParamResolver({'x': t, 't': 0.37})
    once = cirq.resolve_parameters_once(chained, resolver)
    assert once.x_exponent == t
    fully = cirq.resolve_parameters(chained, resolver)
    assert fully.x_exponent == pytest.approx(0.37)
    np.testing.assert_allclose(cirq.unitary(fully), _reference_phxz(0.37, 0, 0), atol=1e-08)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_noobs_r1_resolution_rejects_complex_exponents_s1_9(field):
    symbol = sympy.Symbol('t')
    parameters = dict(x_exponent=0.37, z_exponent=-0.413, axis_phase_exponent=0.271)
    parameters[field] = symbol
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'t': 0.31 + 0.27j})
    resolved = cirq.resolve_parameters(gate, {'t': 1})
    parameters[field] = 1.0
    assert getattr(resolved, field) == 1.0
    np.testing.assert_allclose(cirq.unitary(resolved), _reference_phxz(parameters['x_exponent'], parameters['z_exponent'], parameters['axis_phase_exponent']), atol=1e-08)

def test_qsc_noobs_r1_entire_clifford_lookup_has_exact_signed_pauli_actions_s1_10():
    table = _clifford_as_phasedzx_params()
    expected_keys = {(0.0, z, 0.0) for z in (0, 0.5, 1, 1.5)} | {(0.5, z, a) for z in (0, 0.5, 1, 1.5) for a in (0, 0.5, 1, 1.5)} | {(1.0, 0.0, k / 4) for k in range(8)}
    assert table == frozenset(expected_keys)
    actions = set()
    for x, z, a in sorted(table):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        expected = _reference_phxz(x, z, a)
        np.testing.assert_allclose(cirq.unitary(gate), expected, atol=1e-08)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        transfer = np.array([[np.trace(p @ expected @ q @ expected.conj().T).real / 2 for q in (_X, _Y, _Z)] for p in (_X, _Y, _Z)])
        rounded = np.rint(transfer).astype(int)
        np.testing.assert_allclose(transfer, rounded, atol=1e-08)
        np.testing.assert_array_equal(np.sum(abs(rounded), axis=0), [1, 1, 1])
        np.testing.assert_array_equal(np.sum(abs(rounded), axis=1), [1, 1, 1])
        assert round(np.linalg.det(rounded)) == 1
        actions.add(tuple(rounded.flat))
    assert len(actions) == 24

def test_qsc_noobs_r1_clifford_tolerance_and_nonclifford_rejection_s1_11():
    exact = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    noisy = PhasedXZGate(x_exponent=2.5 + 1e-10, z_exponent=-1.5 - 1e-10, axis_phase_exponent=2.5 + 1e-10)
    canonical = noisy.canonical_clifford()
    assert canonical == exact
    np.testing.assert_allclose(cirq.unitary(canonical), cirq.unitary(exact), atol=1e-08)
    for x, z, a in [(0.5 + 1e-06, 0.5, 0.5), (0.5, 0.5 + 1e-06, 0.5), (0.5, 0.5, 0.5 + 1e-06), (0.37, -0.413, 0.271), (0.5, 0.5, 0.25)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert not cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is None

def test_qsc_noobs_r1_repr_json_diagram_and_equality_roundtrips_s1_12():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.625, axis_phase_exponent=0.125)
    reconstructed = eval(repr(gate), {'cirq': cirq})
    restored = cirq.read_json(json_text=cirq.to_json(gate))
    for candidate in (reconstructed, restored):
        assert candidate == gate
        np.testing.assert_allclose(cirq.unitary(candidate), _reference_phxz(0.375, -0.625, 0.125), atol=1e-08)
    assert gate._json_dict_() == {'axis_phase_exponent': 0.125, 'x_exponent': 0.375, 'z_exponent': -0.625}
    assert str(gate) == 'PhXZ(a=0.125,x=0.375,z=-0.625)'
    assert cirq.circuit_diagram_info(gate).wire_symbols == (str(gate),)
    nearby = gate.with_z_exponent(-0.625 + 1e-09)
    assert cirq.approx_eq(gate, nearby, atol=1e-08)
    assert not cirq.approx_eq(gate, gate.with_z_exponent(-0.61), atol=1e-08)
