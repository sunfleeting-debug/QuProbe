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
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_QSC_R1_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _qsc_r1_reference_matrix(x, z, a):
    """Fixed-phase reference using spectral projectors, not the implementation's formula."""
    identity = _QSC_R1_PAULIS['I']
    pauli_x = _QSC_R1_PAULIS['X']
    x_power = (identity + pauli_x) / 2 + np.exp(1j * np.pi * float(x)) * (identity - pauli_x) / 2
    before = np.diag([1, np.exp(-1j * np.pi * float(a))])
    after = np.diag([1, np.exp(1j * np.pi * float(a + z))])
    return after @ x_power @ before

def _qsc_r1_pauli_transfer(unitary):
    paulis = [_QSC_R1_PAULIS[key] for key in ('X', 'Y', 'Z')]
    return np.array([[np.real(np.trace(unitary.conj().T @ p @ unitary @ q)) / 2 for q in paulis] for p in paulis])

def _qsc_r1_assert_projectively_equal(actual, reference):
    """For circuit and matrix-conversion APIs that discard global phase."""
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), rtol=0, atol=1e-11)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1, rtol=0, atol=1e-11)
    np.testing.assert_allclose(_qsc_r1_pauli_transfer(actual), _qsc_r1_pauli_transfer(reference), rtol=0, atol=1e-11)

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (0.5, 0.31, -0.27), (1.5, -0.41, 0.19), (-0.5, 0.37, 0.11), (-0.83, 1.27, -0.34)])
def test_qsc_r1_pauli_expansion_reads_every_complex_coefficient_s1_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    reference = _qsc_r1_reference_matrix(x, z, a)
    expansion = cirq.pauli_expansion(gate)
    expected = {key: np.trace(pauli.conj().T @ reference) / 2 for key, pauli in _QSC_R1_PAULIS.items()}
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    for coefficient in expected.values():
        assert abs(coefficient) > 0.001
        assert abs(coefficient.real) > 1e-05
        assert abs(coefficient.imag) > 1e-05
    np.testing.assert_allclose(expansion['I'], expected['I'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(expansion['X'], expected['X'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(expansion['Y'], expected['Y'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(expansion['Z'], expected['Z'], rtol=0, atol=1e-12)
    reconstructed = sum((expansion[key] * pauli for key, pauli in _QSC_R1_PAULIS.items()))
    np.testing.assert_allclose(reconstructed, reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sum((abs(expansion[key]) ** 2 for key in _QSC_R1_PAULIS)), 1, rtol=0, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, reference @ psi, rtol=0, atol=1e-12)

@pytest.mark.parametrize('x,z,a,nonzero_key', [(0.0, 0.0, 0.37, 'I'), (1.0, 0.0, 0.0, 'X'), (1.0, 0.0, 0.5, 'Y'), (0.0, 1.0, -0.28, 'Z')])
def test_qsc_r1_pauli_expansion_exact_basis_semantics_s1_2(x, z, a, nonzero_key):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(expansion[key], 1.0 if key == nonzero_key else 0.0, rtol=0, atol=1e-12)
    reconstructed = sum((expansion[key] * pauli for key, pauli in _QSC_R1_PAULIS.items()))
    np.testing.assert_allclose(reconstructed, _QSC_R1_PAULIS[nonzero_key], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), _QSC_R1_PAULIS[nonzero_key], rtol=0, atol=1e-12)

@pytest.mark.parametrize('x', [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.37, -0.73])
def test_qsc_r1_unitary_inverse_and_decomposition_are_nontrivial_s1_3(x):
    z, a = (0.31, -0.27)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    reference = _qsc_r1_reference_matrix(x, z, a)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)
    assert not cirq.is_parameterized(gate)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (x, z, a)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(reference.conj().T @ reference, np.eye(2), rtol=0, atol=1e-12)
    assert np.linalg.norm(reference - reference.conj().T) > 0.1
    assert np.linalg.norm(reference - reference.T) > 0.1
    inverse = cirq.inverse(gate)
    np.testing.assert_allclose([inverse.x_exponent, inverse.z_exponent, inverse.axis_phase_exponent], [-x, -z, z + a], rtol=0, atol=1e-14)
    inverse_matrix = cirq.unitary(inverse)
    np.testing.assert_allclose(inverse_matrix, reference.conj().T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(inverse_matrix @ reference, np.eye(2), rtol=0, atol=1e-12)
    assert gate ** 1 is gate
    q = cirq.LineQubit(2)
    decomposition = cirq.decompose_once(gate.on(q))
    assert decomposition == [cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z)]
    circuit_matrix = cirq.Circuit(decomposition).unitary(qubit_order=[q])
    _qsc_r1_assert_projectively_equal(circuit_matrix, reference)

@pytest.mark.parametrize('target_axis', [0, 1])
def test_qsc_r1_application_on_asymmetric_complex_bipartite_inputs_s1_4(target_axis):
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    local_reference = _qsc_r1_reference_matrix(x, z, a)
    identity = np.eye(2, dtype=complex)
    joint_references = [np.kron(local_reference, identity), np.kron(identity, local_reference)]
    reference = joint_references[target_axis]
    psi = np.array([0.22 + 0.13j, 0.31 - 0.29j, -0.17 + 0.41j, 0.53 + 0.07j])
    psi /= np.linalg.norm(psi)
    assert abs(np.linalg.det(psi.reshape(2, 2))) > 0.001
    tensor = psi.reshape(2, 2).copy()
    applied = cirq.apply_unitary(gate, cirq.ApplyUnitaryArgs(target_tensor=tensor, available_buffer=np.empty_like(tensor), axes=(target_axis,)))
    np.testing.assert_allclose(applied.reshape(-1), reference @ psi, rtol=0, atol=1e-12)
    inverse_target = applied.copy()
    recovered = cirq.apply_unitary(cirq.inverse(gate), cirq.ApplyUnitaryArgs(target_tensor=inverse_target, available_buffer=np.empty_like(inverse_target), axes=(target_axis,)))
    np.testing.assert_allclose(recovered.reshape(-1), psi, rtol=0, atol=1e-12)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    left_action = joint_references[0] @ rho @ joint_references[0].conj().T
    right_action = joint_references[1] @ rho @ joint_references[1].conj().T
    assert np.linalg.norm(left_action - right_action) > 0.001
    qubits = cirq.LineQubit.range(2)
    result = cirq.DensityMatrixSimulator(dtype=np.complex128).simulate(cirq.Circuit(gate.on(qubits[target_axis])), initial_state=rho, qubit_order=qubits)
    expected_rho = reference @ rho @ reference.conj().T
    np.testing.assert_allclose(result.final_density_matrix, expected_rho, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.trace(result.final_density_matrix), 1, rtol=0, atol=1e-12)

@pytest.mark.parametrize('z0,y,z1', [(-0.27, 0.41, 0.19), (0.17, -0.63, 0.37), (1.31, 1.5, -0.44)])
def test_qsc_r1_zyz_factories_match_ordered_spectral_reference_s1_5(z0, y, z1):
    identity = _QSC_R1_PAULIS['I']
    pauli_y = _QSC_R1_PAULIS['Y']
    y_power = (identity + pauli_y) / 2 + np.exp(1j * np.pi * y) * (identity - pauli_y) / 2
    before = np.diag([1, np.exp(1j * np.pi * z0)])
    after = np.diag([1, np.exp(1j * np.pi * z1)])
    reference = after @ y_power @ before
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    for gate in (from_exponents, from_angles):
        np.testing.assert_allclose([gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent], [y, z0 + z1, 0.5 - z0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=0, atol=1e-12)

@pytest.mark.parametrize('seed', [42, 314, 2718])
def test_qsc_r1_from_matrix_preserves_complex_projective_action_s1_6(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(matrix)
    diagonal = np.diag(r)
    reference = np.exp(0.43j) * q * (diagonal / np.abs(diagonal))
    assert np.linalg.norm(reference.imag) > 0.001
    assert np.linalg.norm(reference - reference.T) > 0.001
    assert np.linalg.norm(reference - reference.conj().T) > 0.001
    gate = PhasedXZGate.from_matrix(reference)
    actual = cirq.unitary(gate)
    assert 0 <= gate.x_exponent <= 1
    assert -1 < gate.z_exponent <= 1
    assert -1 < gate.axis_phase_exponent <= 1
    _qsc_r1_assert_projectively_equal(actual, reference)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    actual_state = actual @ psi
    expected_state = reference @ psi
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=0, atol=1e-12)
    pauli_y = _QSC_R1_PAULIS['Y']
    np.testing.assert_allclose(np.vdot(actual_state, pauli_y @ actual_state), np.vdot(expected_state, pauli_y @ expected_state), rtol=0, atol=1e-12)
    shifted = PhasedXZGate.from_matrix(np.exp(0.73j) * reference)
    assert cirq.approx_eq(gate, shifted, atol=1e-10)
    _qsc_r1_assert_projectively_equal(cirq.unitary(shifted), reference)

def test_qsc_r1_with_z_exponent_is_immutable_and_left_multiplies_z_s1_7():
    x, z, a = (0.37, -0.29, 0.23)
    new_z = 0.625
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    changed = gate.with_z_exponent(new_z)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (x, z, a)
    assert (changed.x_exponent, changed.z_exponent, changed.axis_phase_exponent) == (x, new_z, a)
    delta_z = np.diag([1, np.exp(1j * np.pi * (new_z - z))])
    reference = delta_z @ _qsc_r1_reference_matrix(x, z, a)
    np.testing.assert_allclose(cirq.unitary(changed), reference, rtol=0, atol=1e-12)
    assert np.linalg.norm(reference - cirq.unitary(gate)) > 0.1
    symbol = sympy.Symbol('new_z')
    symbolic = gate.with_z_exponent(symbol)
    assert cirq.parameter_names(symbolic) == {'new_z'}
    resolved = cirq.resolve_parameters(symbolic, {'new_z': new_z})
    np.testing.assert_allclose(cirq.unitary(resolved), reference, rtol=0, atol=1e-12)

@pytest.mark.parametrize('turns', [0.173, -0.219, 0.5])
def test_qsc_r1_phase_by_matches_z_conjugation_and_pauli_rotation_s1_8(turns):
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    phased = cirq.phase_by(gate, turns, 0)
    np.testing.assert_allclose([phased.x_exponent, phased.z_exponent, phased.axis_phase_exponent], [x, z, a + 2 * turns], rtol=0, atol=1e-14)
    diagonal = np.diag([1, np.exp(2j * np.pi * turns)])
    original_matrix = _qsc_r1_reference_matrix(x, z, a)
    reference = diagonal @ original_matrix @ diagonal.conj().T
    np.testing.assert_allclose(cirq.unitary(phased), reference, rtol=0, atol=1e-12)
    assert np.linalg.norm(reference - original_matrix) > 0.1
    original = cirq.pauli_expansion(gate)
    rotated = cirq.pauli_expansion(phased)
    cosine = np.cos(2 * np.pi * turns)
    sine = np.sin(2 * np.pi * turns)
    np.testing.assert_allclose(rotated['I'], original['I'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rotated['Z'], original['Z'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rotated['X'], cosine * original['X'] - sine * original['Y'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rotated['Y'], sine * original['X'] + cosine * original['Y'], rtol=0, atol=1e-12)
    recovered = cirq.phase_by(phased, -turns, 0)
    np.testing.assert_allclose(cirq.unitary(recovered), original_matrix, rtol=0, atol=1e-12)

def test_qsc_r1_symbolic_partial_resolution_and_inverse_semantics_s1_9():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=2 * x + sympy.Rational(1, 7), z_exponent=z - x / 3, axis_phase_exponent=a + z / 5)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    assert cirq.pauli_expansion(gate, default=None) is None
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    with pytest.raises(TypeError):
        cirq.unitary(gate)
    partial = cirq.resolve_parameters(gate, {'x': 0.23})
    assert cirq.parameter_names(partial) == {'z', 'a'}
    assert cirq.is_parameterized(partial)
    np.testing.assert_allclose(partial.x_exponent, 2 * 0.23 + 1 / 7, rtol=0, atol=1e-14)
    values = {'x': 0.23, 'z': -0.31, 'a': 0.19}
    resolved = cirq.resolve_parameters(partial, values)
    expected_parameters = (2 * 0.23 + 1 / 7, -0.31 - 0.23 / 3, 0.19 - 0.31 / 5)
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    np.testing.assert_allclose([resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent], expected_parameters, rtol=0, atol=1e-14)
    reference = _qsc_r1_reference_matrix(*expected_parameters)
    np.testing.assert_allclose(cirq.unitary(resolved), reference, rtol=0, atol=1e-12)
    resolved_inverse = cirq.resolve_parameters(cirq.inverse(gate), values)
    np.testing.assert_allclose(cirq.unitary(resolved_inverse), reference.conj().T, rtol=0, atol=1e-12)

def test_qsc_r1_recursive_and_single_step_parameter_resolution_s1_10():
    t, u = sympy.symbols('t u')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.37, axis_phase_exponent=-0.21)
    resolver = cirq.ParamResolver({'t': u, 'u': 0.43})
    once = cirq.resolve_parameters(gate, resolver, recursive=False)
    assert once.x_exponent == u
    assert cirq.parameter_names(once) == {'u'}
    recursive = cirq.resolve_parameters(gate, resolver, recursive=True)
    assert recursive.x_exponent == 0.43
    assert not cirq.is_parameterized(recursive)
    np.testing.assert_allclose(cirq.unitary(recursive), _qsc_r1_reference_matrix(0.43, 0.37, -0.21), rtol=0, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('bad_value', [0.25 + 0.125j, -0.4 + 0.3j])
def test_qsc_r1_resolution_rejects_complex_exponents_in_each_field_s1_11(field, bad_value):
    parameters = {'x_exponent': 0.37, 'z_exponent': -0.29, 'axis_phase_exponent': 0.23}
    parameters[field] = sympy.Symbol('t')
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed in cirq\\.PhasedXZGate'):
        cirq.resolve_parameters(gate, {'t': bad_value})

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('real_value', [1, np.int64(-1), np.float32(0.375), sympy.Rational(1, 3)])
def test_qsc_r1_resolution_accepts_and_normalizes_real_numeric_values_s1_12(field, real_value):
    parameters = {'x_exponent': 0.37, 'z_exponent': -0.29, 'axis_phase_exponent': 0.23}
    symbolic_parameters = dict(parameters)
    symbolic_parameters[field] = sympy.Symbol('t')
    resolved = cirq.resolve_parameters(PhasedXZGate(**symbolic_parameters), {'t': real_value})
    parameters[field] = float(real_value)
    assert isinstance(getattr(resolved, field), float)
    np.testing.assert_allclose([resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent], [parameters['x_exponent'], parameters['z_exponent'], parameters['axis_phase_exponent']], rtol=0, atol=1e-14)
    np.testing.assert_allclose(cirq.unitary(resolved), _qsc_r1_reference_matrix(parameters['x_exponent'], parameters['z_exponent'], parameters['axis_phase_exponent']), rtol=0, atol=1e-12)

@pytest.mark.parametrize('raw,expected', [((0.0, 2.375, -0.875), (0.0, 0.375, 0.0)), ((-0.375, 0.25, -0.625), (0.375, 0.25, 0.375)), ((1.625, -0.25, 0.125), (0.375, -0.25, -0.875)), ((2.375, 2.25, 2.125), (0.375, 0.25, 0.125)), ((1.0, 0.75, -0.25), (1.0, 0.0, 0.125)), ((-1.0, -0.5, 0.125), (1.0, 0.0, 0.875)), ((0.375, -1.625, 1.5), (0.375, 0.375, -0.5))])
def test_qsc_r1_canonicalization_equality_and_physical_action_s1_13(raw, expected):
    gate = PhasedXZGate(x_exponent=raw[0], z_exponent=raw[1], axis_phase_exponent=raw[2])
    expected_gate = PhasedXZGate(x_exponent=expected[0], z_exponent=expected[1], axis_phase_exponent=expected[2])
    canonical = gate._canonical()
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == expected
    assert gate == expected_gate
    assert hash(gate) == hash(expected_gate)
    assert canonical._canonical() == canonical
    assert _canonical_xza_mod_2(*raw) == (expected[0], expected[1] % 2, expected[2] % 2)
    assert _canonical_xza_mod_2(*_canonical_xza_mod_2(*raw)) == _canonical_xza_mod_2(*raw)
    _qsc_r1_assert_projectively_equal(cirq.unitary(canonical), _qsc_r1_reference_matrix(*raw))
    different = PhasedXZGate(x_exponent=expected[0] + 0.125, z_exponent=expected[1], axis_phase_exponent=expected[2])
    assert gate != different

def test_qsc_r1_approximate_equality_is_periodic_and_tolerance_sensitive_s1_14():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.25, axis_phase_exponent=0.125)
    periodic = PhasedXZGate(x_exponent=2.375, z_exponent=-1.75, axis_phase_exponent=4.125)
    near = gate.with_z_exponent(0.25 + 1e-09)
    far = gate.with_z_exponent(0.25 + 0.0001)
    assert gate == periodic
    assert hash(gate) == hash(periodic)
    assert gate != near
    assert cirq.approx_eq(gate, near, atol=1e-08)
    assert not cirq.approx_eq(gate, near, atol=1e-11)
    assert not cirq.approx_eq(gate, far, atol=1e-08)
    np.testing.assert_allclose(cirq.unitary(periodic), cirq.unitary(gate), rtol=0, atol=1e-12)

def test_qsc_r1_all_clifford_table_entries_have_exact_signed_pauli_actions_s1_15():
    half_turns = (0.0, 0.5, 1.0, 1.5)
    expected_table = {(0.0, z, 0.0) for z in half_turns} | {(0.5, z, a) for z in half_turns for a in half_turns} | {(1.0, 0.0, k / 4) for k in range(8)}
    table = _clifford_as_phasedzx_params()
    assert table == frozenset(expected_table)
    assert len(table) == 28
    distinct_actions = set()
    for x, z, a in sorted(table):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        reference = _qsc_r1_reference_matrix(x, z, a)
        np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=0, atol=1e-12)
        transfer = _qsc_r1_pauli_transfer(reference)
        signed_permutation = np.rint(transfer).astype(int)
        np.testing.assert_allclose(transfer, signed_permutation, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(signed_permutation.T @ signed_permutation, np.eye(3, dtype=int))
        np.testing.assert_allclose(np.linalg.det(signed_permutation), 1, rtol=0, atol=1e-12)
        distinct_actions.add(tuple(signed_permutation.ravel()))
        noisy = PhasedXZGate(x_exponent=x + 2e-10, z_exponent=z - 2e-10, axis_phase_exponent=a + 2e-10)
        assert cirq.has_stabilizer_effect(noisy)
        snapped = noisy.canonical_clifford()
        assert (snapped.x_exponent, snapped.z_exponent, snapped.axis_phase_exponent) == (x, z, a)
        np.testing.assert_allclose(cirq.unitary(snapped), reference, rtol=0, atol=1e-12)
    assert len(distinct_actions) == 24

@pytest.mark.parametrize('raw,expected', [((-0.5, -0.5, -0.5), (0.5, 1.5, 0.5)), ((1.0, 1.5, -0.25), (1.0, 0.0, 0.5)), ((2.0, -2.0, 0.37), (0.0, 0.0, 0.0)), ((1.5, 2.5, 1.5), (0.5, 0.5, 0.5))])
def test_qsc_r1_canonical_clifford_normalizes_noncanonical_parameters_s1_16(raw, expected):
    gate = PhasedXZGate(x_exponent=raw[0], z_exponent=raw[1], axis_phase_exponent=raw[2])
    assert cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == expected
    _qsc_r1_assert_projectively_equal(cirq.unitary(canonical), _qsc_r1_reference_matrix(*raw))

@pytest.mark.parametrize('x,z,a', [(0.37, 0.23, -0.17), (0.5, 0.0, 0.25), (1.0, 0.0, 0.125), (0.0, 0.25, 0.37), (0.5, 0.5, 0.5000002)])
def test_qsc_r1_noncliffords_are_rejected_by_exact_pauli_action_s1_17(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    transfer = _qsc_r1_pauli_transfer(_qsc_r1_reference_matrix(x, z, a))
    assert not np.allclose(transfer, np.rint(transfer), rtol=0, atol=1e-08)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('error,accepted', [(5e-09, True), (5e-08, False)])
def test_qsc_r1_clifford_snapping_checks_each_parameter_tolerance_s1_18(field, error, accepted):
    parameters = {'x_exponent': 0.5, 'z_exponent': 0.5, 'axis_phase_exponent': 0.5}
    parameters[field] += error
    gate = PhasedXZGate(**parameters)
    assert bool(cirq.has_stabilizer_effect(gate)) == accepted
    canonical = gate.canonical_clifford()
    if accepted:
        assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == (0.5, 0.5, 0.5)
        reference = _qsc_r1_reference_matrix(0.5, 0.5, 0.5)
        np.testing.assert_allclose(cirq.unitary(canonical), reference, rtol=0, atol=1e-12)
        difference = np.linalg.norm(cirq.unitary(gate) - reference)
        assert 1e-11 < difference < 1e-06
    else:
        assert canonical is None

@pytest.mark.parametrize('x', [0.375, sympy.Symbol('theta')])
def test_qsc_r1_repr_json_and_diagram_preserve_parameters_and_action_s1_19(x):
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.125, axis_phase_exponent=-0.25)
    expected_diagram = f'PhXZ(a=-0.25,x={x},z=0.125)'
    assert str(gate) == expected_diagram
    assert cirq.circuit_diagram_info(gate).wire_symbols == (expected_diagram,)
    from_repr = eval(repr(gate), {'cirq': cirq, 'sympy': sympy, 'np': np})
    from_json = cirq.read_json(json_text=cirq.to_json(gate))
    expected_x = 0.37 if isinstance(x, sympy.Symbol) else x
    reference = _qsc_r1_reference_matrix(expected_x, 0.125, -0.25)
    for restored in (from_repr, from_json):
        assert restored == gate
        assert (restored.x_exponent, restored.z_exponent, restored.axis_phase_exponent) == (x, 0.125, -0.25)
        resolved = cirq.resolve_parameters(restored, {'theta': 0.37})
        np.testing.assert_allclose(cirq.unitary(resolved), reference, rtol=0, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.375, 0.875, 0.125), (0.625, 0.875, -0.125)])
def test_qsc_r1_qasm_u3_angles_have_correct_complex_operator_semantics_s1_20(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(version='2.0', precision=12, qubit_id_map={q: 'q[0]'})
    output = cirq.qasm(gate, args=args, qubits=(q,))
    mnemonic, body = output.strip().split('(', 1)
    angle_text, wire = body.split(')', 1)
    assert mnemonic == 'u3'
    assert wire.strip() == 'q[0];'
    angles = np.array([float(sympy.sympify(piece.strip(), locals={'pi': sympy.pi})) for piece in angle_text.split(',')])
    np.testing.assert_allclose(angles, np.pi * np.array([x, z + a - 0.5, 0.5 - a]), rtol=0, atol=1e-11)
    theta, phi, lam = angles
    cosine, sine = (np.cos(theta / 2), np.sin(theta / 2))
    qasm_unitary = np.array([[cosine, -np.exp(1j * lam) * sine], [np.exp(1j * phi) * sine, np.exp(1j * (phi + lam)) * cosine]], dtype=complex)
    _qsc_r1_assert_projectively_equal(qasm_unitary, _qsc_r1_reference_matrix(x, z, a))

def test_qsc_r1_invalid_qubit_arguments_and_unsupported_powers_s1_21():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.23)
    q0, q1 = cirq.LineQubit.range(2)
    invalid_arguments = [(), (q0, q1), (cirq.LineQid(0, dimension=3),)]
    for qubits in invalid_arguments:
        with pytest.raises(ValueError):
            gate.on(*qubits)
    for exponent in (0, 0.5, 2, -2):
        with pytest.raises(TypeError):
            gate ** exponent
    np.testing.assert_allclose(cirq.unitary(gate), _qsc_r1_reference_matrix(0.37, -0.29, 0.23), rtol=0, atol=1e-12)

# === Segment 2 ===
import cirq
import numpy as np
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (-0.63, 0.41, -0.17), (1.27, -0.53, 0.38)])
def test_qsc_r1_close_pauli_expansion_all_coefficients_and_matrix_phase_s2_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1, -1]).astype(complex)
    plus_projector = (identity + pauli_x) / 2
    minus_projector = (identity - pauli_x) / 2
    x_power = plus_projector + np.exp(1j * np.pi * x) * minus_projector
    pre_z = np.diag([1, np.exp(-1j * np.pi * a)])
    post_z = np.diag([1, np.exp(1j * np.pi * (a + z))])
    expected_unitary = post_z @ x_power @ pre_z
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    coefficients = (expansion['I'], expansion['X'], expansion['Y'], expansion['Z'])
    basis = (identity, pauli_x, pauli_y, pauli_z)
    expected_coefficients = tuple((np.trace(pauli.conj().T @ expected_unitary) / 2 for pauli in basis))
    for coefficient, expected in zip(coefficients, expected_coefficients):
        assert abs(expected) > 0.05
        np.testing.assert_allclose(coefficient, expected, rtol=1e-12, atol=1e-12)
    reconstructed = sum((coefficient * pauli for coefficient, pauli in zip(coefficients, basis)))
    np.testing.assert_allclose(reconstructed, expected_unitary, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed.conj().T @ reconstructed, identity, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum((abs(coefficient) ** 2 for coefficient in coefficients)), 1.0, rtol=1e-12, atol=1e-12)

# === Segment 3 ===
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate
_QSC_R2_PAULIS = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
_QSC_R2_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

@pytest.mark.parametrize('x,z,a', [(0.37, 0.29, -0.23), (-0.63, 0.41, 0.17), (0.5, 0.73, 0.37), (-0.5, 0.37, -0.61), (1.5, -0.43, 0.29), (2.37, -1.23, 1.41)])
def test_qsc_r2_pauli_expansion_all_keys_match_spectral_oracle_s3_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    x_power = _QSC_R2_H @ np.diag([1, np.exp(1j * np.pi * x)]) @ _QSC_R2_H
    reference = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    expected = np.array([np.trace(p.conj().T @ reference) / 2 for p in _QSC_R2_PAULIS])
    assert np.min(np.abs(expected)) > 0.02
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    np.testing.assert_allclose(coefficients, expected, rtol=1e-12, atol=1e-12)
    reconstructed = sum((c * p for c, p in zip(coefficients, _QSC_R2_PAULIS)))
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(coefficients, coefficients), 1, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(reconstructed), np.exp(1j * np.pi * (x + z)), rtol=1e-12, atol=1e-12)
    states = (np.array([1, 1], dtype=complex) / np.sqrt(2), np.array([1, 1j], dtype=complex) / np.sqrt(2), np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    for psi in states:
        rho = np.outer(psi, psi.conj())
        actual_rho = reconstructed @ rho @ reconstructed.conj().T
        expected_rho = reference @ rho @ reference.conj().T
        np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual_rho), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.trace(_QSC_R2_PAULIS[2] @ actual_rho), np.trace(_QSC_R2_PAULIS[2] @ expected_rho), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('x,z,a,expected', [(0, 0, 0.37, (1, 0, 0, 0)), (1, 0, 0, (0, 1, 0, 0)), (1, 0, 0.5, (0, 0, 1, 0)), (0, 1, 0.37, (0, 0, 0, 1)), (1, 0, -0.5, (0, 0, -1, 0)), (1, 0, 1, (0, -1, 0, 0)), (1, 1, 0, (0, 0, 1j, 0)), (1, 1, 0.5, (0, -1j, 0, 0)), (0.5, 0, 0, (0.5 + 0.5j, 0.5 - 0.5j, 0, 0)), (-0.5, 0, 0, (0.5 - 0.5j, 0.5 + 0.5j, 0, 0)), (0, -0.5, 1.37, (0.5 - 0.5j, 0, 0, 0.5 + 0.5j))])
def test_qsc_r2_pauli_expansion_exact_basis_and_global_phase_boundaries_s3_2(x, z, a, expected):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    np.testing.assert_allclose(coefficients, expected, rtol=1e-12, atol=1e-12)
    reference = sum((c * p for c, p in zip(expected, _QSC_R2_PAULIS)))
    reconstructed = sum((c * p for c, p in zip(coefficients, _QSC_R2_PAULIS)))
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('phase_turns', [0.137, -0.281])
def test_qsc_r2_pauli_expansion_adjoint_and_phase_covariance_s3_3(phase_turns):
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.29, axis_phase_exponent=-0.23)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']])
    unitary = cirq.unitary(gate)
    inverse = cirq.inverse(gate)
    inverse_expansion = cirq.pauli_expansion(inverse)
    inverse_coefficients = np.array([inverse_expansion['I'], inverse_expansion['X'], inverse_expansion['Y'], inverse_expansion['Z']])
    np.testing.assert_allclose(inverse_coefficients, coefficients.conj(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse), unitary.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse) @ unitary, _QSC_R2_PAULIS[0], rtol=1e-12, atol=1e-12)
    phased = cirq.phase_by(gate, phase_turns, 0)
    phased_expansion = cirq.pauli_expansion(phased)
    phased_coefficients = np.array([phased_expansion['I'], phased_expansion['X'], phased_expansion['Y'], phased_expansion['Z']])
    theta = 2 * np.pi * phase_turns
    expected = np.array([coefficients[0], np.cos(theta) * coefficients[1] - np.sin(theta) * coefficients[2], np.sin(theta) * coefficients[1] + np.cos(theta) * coefficients[2], coefficients[3]])
    np.testing.assert_allclose(phased_coefficients, expected, rtol=1e-12, atol=1e-12)
    basis_change = np.diag([1, np.exp(1j * theta)])
    np.testing.assert_allclose(cirq.unitary(phased), basis_change @ unitary @ basis_change.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.phase_by(phased, -phase_turns, 0)), unitary, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_r2_pauli_expansion_symbolic_contract_and_resolution_s3_4(field):
    numeric = {'x_exponent': 0.37, 'z_exponent': 0.29, 'axis_phase_exponent': -0.23}
    symbolic = dict(numeric)
    symbolic[field] = sympy.Symbol('theta')
    gate = PhasedXZGate(**symbolic)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'theta'}
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    assert cirq.pauli_expansion(gate, default=None) is None
    with pytest.raises(TypeError):
        cirq.pauli_expansion(gate)
    resolved = cirq.resolve_parameters(gate, {'theta': numeric[field]})
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    x, z, a = (numeric[k] for k in ('x_exponent', 'z_exponent', 'axis_phase_exponent'))
    np.testing.assert_allclose([resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent], [x, z, a], rtol=0, atol=1e-15)
    x_power = _QSC_R2_H @ np.diag([1, np.exp(1j * np.pi * x)]) @ _QSC_R2_H
    reference = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    expansion = cirq.pauli_expansion(resolved)
    np.testing.assert_allclose([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], [np.trace(p.conj().T @ reference) / 2 for p in _QSC_R2_PAULIS], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(resolved), reference, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'theta': 0.23 + 0.41j})

@pytest.mark.parametrize('seed', [42, 123])
@pytest.mark.parametrize('global_phase', [0.0, 0.731])
def test_qsc_r2_from_matrix_pauli_expansion_preserves_gauge_free_channel_s3_5(seed, global_phase):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(data)
    diagonal = np.diag(r)
    reference = q * (diagonal / np.abs(diagonal))
    reference = np.exp(1j * global_phase) * reference
    gate = PhasedXZGate.from_matrix(reference)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']])
    reconstructed = sum((c * p for c, p in zip(coefficients, _QSC_R2_PAULIS)))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ reconstructed)) / 2, 1, rtol=1e-12, atol=1e-12)
    actual_transfer = np.array([[np.trace(reconstructed.conj().T @ p @ reconstructed @ s).real / 2 for s in _QSC_R2_PAULIS] for p in _QSC_R2_PAULIS])
    expected_transfer = np.array([[np.trace(reference.conj().T @ p @ reference @ s).real / 2 for s in _QSC_R2_PAULIS] for p in _QSC_R2_PAULIS])
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.37, 0.29, -0.23), (-0.63, 0.41, 0.17)])
def test_qsc_r2_controlled_pauli_expansion_retains_phases_and_qubit_order_s3_6(x, z, a):
    identity, px, py, pz = _QSC_R2_PAULIS
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    x_power = _QSC_R2_H @ np.diag([1, np.exp(1j * np.pi * x)]) @ _QSC_R2_H
    single_reference = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    expansion = cirq.pauli_expansion(gate)
    reconstructed = expansion['I'] * identity + expansion['X'] * px + expansion['Y'] * py + expansion['Z'] * pz
    p0, p1 = ((identity + pz) / 2, (identity - pz) / 2)
    reference = np.kron(p0, identity) + np.kron(p1, single_reference)
    expanded_controlled = np.kron(p0, identity) + np.kron(p1, reconstructed)
    actual = cirq.unitary(gate.controlled())
    np.testing.assert_allclose(expanded_controlled, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)
    reversed_control = np.kron(identity, p0) + np.kron(single_reference, p1)
    assert np.linalg.norm(reference - reversed_control) > 0.1
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = data @ data.conj().T
    rho /= np.trace(rho)
    actual_rho = actual @ rho @ actual.conj().T
    expected_rho = reference @ rho @ reference.conj().T
    np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual_rho), 1, rtol=0, atol=1e-12)
    for observable in (np.kron(identity, py), np.kron(px, py), np.kron(py, py)):
        np.testing.assert_allclose(np.trace(observable @ actual_rho), np.trace(observable @ expected_rho), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('z0,y,z1', [(0.23, 0.37, -0.41), (-0.63, -0.5, 0.29), (1.27, 1.5, -0.83)])
def test_qsc_r2_zyz_factories_and_decomposition_cross_paths_s3_7(z0, y, z1):
    identity, _, py, _ = _QSC_R2_PAULIS
    y_power = (identity + py) / 2 + np.exp(1j * np.pi * y) * (identity - py) / 2
    reference = np.diag([1, np.exp(1j * np.pi * z1)]) @ y_power @ np.diag([1, np.exp(1j * np.pi * z0)])
    expected_coefficients = [np.trace(p.conj().T @ reference) / 2 for p in _QSC_R2_PAULIS]
    gates = (PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1), PhasedXZGate.from_zyz_angles(np.pi * z0, np.pi * y, np.pi * z1))
    for gate in gates:
        np.testing.assert_allclose([gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent], [y, z0 + z1, 0.5 - z0], rtol=1e-12, atol=1e-12)
        expansion = cirq.pauli_expansion(gate)
        np.testing.assert_allclose([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], expected_coefficients, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)
        circuit = cirq.Circuit(cirq.decompose_once(gate.on(cirq.LineQubit(0))))
        actual = cirq.unitary(circuit)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1, rtol=1e-12, atol=1e-12)
        for p in _QSC_R2_PAULIS:
            for s in _QSC_R2_PAULIS:
                np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ s).real / 2, np.trace(reference.conj().T @ p @ reference @ s).real / 2, rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import cirq
import numpy as np
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (-0.63, 0.41, -0.17), (1.27, 0.58, 0.36)])
def test_qsc_r2_close_pauli_expansion_every_key_with_exact_phase_s4_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1, -1]).astype(complex)
    x_power = (identity + pauli_x) / 2 + np.exp(1j * np.pi * x) * (identity - pauli_x) / 2
    z_before = np.diag([1, np.exp(-1j * np.pi * a)])
    z_after = np.diag([1, np.exp(1j * np.pi * (a + z))])
    reference = z_after @ x_power @ z_before
    assert np.linalg.norm(reference - reference.conj().T) > 0.1
    assert np.linalg.norm(reference @ reference - identity) > 0.1
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    coefficient_i = expansion['I']
    coefficient_x = expansion['X']
    coefficient_y = expansion['Y']
    coefficient_z = expansion['Z']
    for coefficient, pauli in ((coefficient_i, identity), (coefficient_x, pauli_x), (coefficient_y, pauli_y), (coefficient_z, pauli_z)):
        expected = np.trace(pauli.conj().T @ reference) / 2
        assert abs(expected) > 0.001
        assert abs(expected.real) > 0.001
        assert abs(expected.imag) > 0.001
        np.testing.assert_allclose(coefficient, expected, rtol=1e-12, atol=1e-12)
    reconstructed = coefficient_i * identity + coefficient_x * pauli_x + coefficient_y * pauli_y + coefficient_z * pauli_z
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum((abs(coefficient) ** 2 for coefficient in (coefficient_i, coefficient_x, coefficient_y, coefficient_z))), 1.0, rtol=1e-12, atol=1e-12)
