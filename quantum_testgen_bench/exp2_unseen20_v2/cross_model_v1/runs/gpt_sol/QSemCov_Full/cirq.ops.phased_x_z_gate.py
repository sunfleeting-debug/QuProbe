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
import json
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_QSC_R1_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _qsc_r1_reference_unitary(x, z, a):
    """Independent spectral-projector oracle, including Cirq's global phase."""
    identity = _QSC_R1_PAULIS['I']
    pauli_x = _QSC_R1_PAULIS['X']
    x_power = (identity + pauli_x + np.exp(1j * np.pi * x) * (identity - pauli_x)) / 2
    z_before = np.diag([1, np.exp(-1j * np.pi * a)])
    z_after = np.diag([1, np.exp(1j * np.pi * (a + z))])
    return z_after @ x_power @ z_before

def _qsc_r1_pauli_transfer(unitary):
    basis = tuple(_QSC_R1_PAULIS.values())
    return np.array([[np.trace(unitary.conj().T @ p @ unitary @ q).real / 2 for q in basis] for p in basis])

def _qsc_r1_assert_same_qubit_action(actual, reference):
    """Compare phase-free APIs without fixing their global-phase gauge."""
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1.0, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(_qsc_r1_pauli_transfer(actual), _qsc_r1_pauli_transfer(reference), rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (-0.61, 0.42, -0.18), (0.5, 0.73, -0.17), (1.5, -0.37, 0.21)])
def test_qsc_r1_pauli_expansion_reads_every_key_with_complex_coefficients_s1_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    reference = _qsc_r1_reference_unitary(x, z, a)
    expansion = cirq.pauli_expansion(gate)
    coefficient_i = expansion['I']
    coefficient_x = expansion['X']
    coefficient_y = expansion['Y']
    coefficient_z = expansion['Z']
    coefficients = np.array([coefficient_i, coefficient_x, coefficient_y, coefficient_z], dtype=complex)
    expected = np.array([np.trace(pauli.conj().T @ reference) / 2 for pauli in _QSC_R1_PAULIS.values()])
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    assert np.min(np.abs(expected.real)) > 0.001
    assert np.min(np.abs(expected.imag)) > 0.001
    np.testing.assert_allclose(coefficients, expected, rtol=1e-11, atol=1e-12)
    reconstructed = coefficient_i * _QSC_R1_PAULIS['I'] + coefficient_x * _QSC_R1_PAULIS['X'] + coefficient_y * _QSC_R1_PAULIS['Y'] + coefficient_z * _QSC_R1_PAULIS['Z']
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.vdot(coefficients, coefficients), 1.0, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, reference @ psi, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('x,z,a,key,phase', [(0.0, 0.0, 0.37, 'I', 1), (1.0, 0.0, 0.0, 'X', 1), (1.0, 0.0, 0.5, 'Y', 1), (0.0, 1.0, 0.23, 'Z', 1), (1.0, 1.0, 0.0, 'Y', 1j), (1.0, 1.0, 0.5, 'X', -1j)])
def test_qsc_r1_pauli_expansion_exact_basis_and_imaginary_phase_semantics_s1_2(x, z, a, key, phase):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    observed = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    expected = np.array([phase if name == key else 0 for name in _QSC_R1_PAULIS], dtype=complex)
    np.testing.assert_allclose(observed, expected, rtol=1e-11, atol=1e-12)
    expected_matrix = phase * _QSC_R1_PAULIS[key]
    reconstructed = sum((coefficient * pauli for coefficient, pauli in zip(observed, _QSC_R1_PAULIS.values())))
    np.testing.assert_allclose(reconstructed, expected_matrix, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), expected_matrix, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('x', [0.37, -0.61, 0.5, 1.5, -0.5, -1.5, 2.5, -2.5, 2.37])
def test_qsc_r1_unitary_half_integer_branches_and_phase_exact_inverse_s1_3(x):
    z, a = (-0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    reference = _qsc_r1_reference_unitary(x, z, a)
    actual = cirq.unitary(gate)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)
    assert not cirq.is_parameterized(gate)
    np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(actual), np.exp(1j * np.pi * (x + z)), rtol=1e-11, atol=1e-12)
    assert np.linalg.norm(actual - actual.conj().T) > 0.1
    assert np.linalg.norm(actual - actual.T) > 0.1
    assert gate ** 1 is gate
    inverse = cirq.inverse(gate)
    np.testing.assert_allclose([inverse.x_exponent, inverse.z_exponent, inverse.axis_phase_exponent], [-x, -z, z + a], atol=1e-14)
    inverse_unitary = cirq.unitary(inverse)
    np.testing.assert_allclose(inverse_unitary, reference.conj().T, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(inverse_unitary @ actual, np.eye(2), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.inverse(inverse)), reference, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('power', [0, 2, 0.5])
def test_qsc_r1_unsupported_powers_have_public_protocol_contract_s1_4(power):
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.23)
    with pytest.raises(TypeError):
        _ = gate ** power
    sentinel = object()
    assert cirq.pow(gate, power, default=sentinel) is sentinel

@pytest.mark.parametrize('x,z,a', [(0.37, 0.73, -0.19), (-0.61, -0.42, 0.33)])
def test_qsc_r1_decomposition_order_and_heisenberg_action_s1_5(x, z, a):
    qubit = cirq.LineQubit(2)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    decomposed = cirq.decompose_once(gate.on(qubit))
    assert decomposed == [cirq.Z(qubit) ** (-a), cirq.X(qubit) ** x, cirq.Z(qubit) ** (a + z)]
    circuit_unitary = cirq.unitary(cirq.Circuit(decomposed))
    reference = _qsc_r1_reference_unitary(x, z, a)
    _qsc_r1_assert_same_qubit_action(circuit_unitary, reference)
    wrong_order = np.diag([1, np.exp(-1j * np.pi * a)]) @ _qsc_r1_reference_unitary(x, 0, 0) @ np.diag([1, np.exp(1j * np.pi * (a + z))])
    assert np.linalg.norm(_qsc_r1_pauli_transfer(reference) - _qsc_r1_pauli_transfer(wrong_order)) > 0.1

@pytest.mark.parametrize('z0,y,z1', [(0.31, -0.73, 0.47), (-0.61, 0.29, 1.13), (1.25, 0.5, -0.375)])
def test_qsc_r1_zyz_factories_match_textbook_rotations_s1_6(z0, y, z1):
    identity = _QSC_R1_PAULIS['I']
    pauli_y = _QSC_R1_PAULIS['Y']
    pauli_z = _QSC_R1_PAULIS['Z']
    rz0 = np.cos(np.pi * z0 / 2) * identity - 1j * np.sin(np.pi * z0 / 2) * pauli_z
    ry = np.cos(np.pi * y / 2) * identity - 1j * np.sin(np.pi * y / 2) * pauli_y
    rz1 = np.cos(np.pi * z1 / 2) * identity - 1j * np.sin(np.pi * z1 / 2) * pauli_z
    reference = rz1 @ ry @ rz0
    gates = [PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1), PhasedXZGate.from_zyz_angles(np.pi * z0, np.pi * y, np.pi * z1)]
    for gate in gates:
        np.testing.assert_allclose([gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent], [y, z0 + z1, 0.5 - z0], rtol=1e-12, atol=1e-12)
        _qsc_r1_assert_same_qubit_action(cirq.unitary(gate), reference)

def test_qsc_r1_from_matrix_generic_complex_unitaries_and_mixed_state_action_s1_7():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    assert abs(rho[0, 1].imag) > 0.001
    for _ in range(3):
        ginibre = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(ginibre)
        diagonal = np.diag(r)
        reference = q * (diagonal / np.abs(diagonal))
        assert np.linalg.norm(reference - reference.T) > 0.001
        assert np.linalg.norm(reference - reference.conj().T) > 0.001
        for global_phase in [0.0, 0.713]:
            phased_reference = np.exp(1j * global_phase) * reference
            gate = PhasedXZGate.from_matrix(phased_reference)
            assert 0 <= gate.x_exponent <= 1
            assert -1 <= gate.z_exponent <= 1
            assert -1 <= gate.axis_phase_exponent <= 1
            actual = cirq.unitary(gate)
            _qsc_r1_assert_same_qubit_action(actual, phased_reference)
            np.testing.assert_allclose(actual @ rho @ actual.conj().T, phased_reference @ rho @ phased_reference.conj().T, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('turns', [0.137, -0.271])
def test_qsc_r1_phase_by_is_nontrivial_z_conjugation_s1_8(turns):
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    shifted = cirq.phase_by(gate, turns, 0)
    np.testing.assert_allclose([shifted.x_exponent, shifted.z_exponent, shifted.axis_phase_exponent], [x, z, a + 2 * turns], atol=1e-14)
    original = _qsc_r1_reference_unitary(x, z, a)
    phase_gate = np.diag([1, np.exp(2j * np.pi * turns)])
    expected = phase_gate @ original @ phase_gate.conj().T
    assert np.linalg.norm(expected - original) > 0.1
    np.testing.assert_allclose(cirq.unitary(shifted), expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.phase_by(shifted, -turns, 0)), original, rtol=1e-11, atol=1e-12)
    with pytest.raises(AssertionError):
        cirq.phase_by(gate, turns, 1)

def test_qsc_r1_with_z_exponent_replaces_only_terminal_rotation_s1_9():
    x, z, a, replacement_z = (0.37, -0.29, 0.23, 0.625)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    replacement = gate.with_z_exponent(replacement_z)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (x, z, a)
    assert (replacement.x_exponent, replacement.z_exponent, replacement.axis_phase_exponent) == (x, replacement_z, a)
    original = _qsc_r1_reference_unitary(x, z, a)
    delta_z = np.diag([1, np.exp(1j * np.pi * (replacement_z - z))])
    expected = delta_z @ original
    np.testing.assert_allclose(cirq.unitary(replacement), expected, rtol=1e-11, atol=1e-12)
    symbol = sympy.Symbol('replacement_z')
    symbolic = gate.with_z_exponent(symbol)
    assert cirq.parameter_names(symbolic) == {'replacement_z'}
    resolved = cirq.resolve_parameters(symbolic, {'replacement_z': replacement_z})
    np.testing.assert_allclose(cirq.unitary(resolved), expected, rtol=1e-11, atol=1e-12)

def test_qsc_r1_symbolic_protocols_recursive_resolution_and_serialization_s1_10():
    x, z, a, u = sympy.symbols('x z a u')
    gate = PhasedXZGate(x_exponent=x, z_exponent=2 * z - sympy.Rational(1, 4), axis_phase_exponent=a + z / 2)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    sentinel = object()
    assert cirq.unitary(gate, default=sentinel) is sentinel
    assert cirq.pauli_expansion(gate, default=sentinel) is sentinel
    with pytest.raises(TypeError):
        cirq.unitary(gate)
    with pytest.raises(TypeError):
        cirq.pauli_expansion(gate)
    resolver = {'x': u + sympy.Rational(1, 8), 'u': sympy.Rational(1, 4), 'z': sympy.Rational(3, 8), 'a': -sympy.Rational(1, 2)}
    partial = cirq.resolve_parameters(gate, resolver, recursive=False)
    assert cirq.parameter_names(partial) == {'u'}
    assert sympy.simplify(partial.x_exponent - (u + sympy.Rational(1, 8))) == 0
    np.testing.assert_allclose([partial.z_exponent, partial.axis_phase_exponent], [0.5, -0.3125], atol=1e-14)
    reference = _qsc_r1_reference_unitary(0.375, 0.5, -0.3125)
    clones = [gate, eval(repr(gate), {'cirq': cirq, 'sympy': sympy}), cirq.read_json(json_text=cirq.to_json(gate))]
    for clone in clones:
        assert clone == gate
        resolved = cirq.resolve_parameters(clone, resolver)
        assert not cirq.is_parameterized(resolved)
        assert cirq.parameter_names(resolved) == set()
        np.testing.assert_allclose([resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent], [0.375, 0.5, -0.3125], atol=1e-14)
        np.testing.assert_allclose(cirq.unitary(resolved), reference, rtol=1e-11, atol=1e-12)
    resolved_partial = cirq.resolve_parameters(partial, {'u': 0.25})
    np.testing.assert_allclose(cirq.unitary(resolved_partial), reference, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('value', [1, np.int64(-1)])
def test_qsc_r1_resolve_real_integer_exponents_s1_11(field, value):
    parameters = {'x_exponent': 0.37, 'z_exponent': -0.29, 'axis_phase_exponent': 0.23}
    parameters[field] = sympy.Symbol('theta')
    gate = PhasedXZGate(**parameters)
    resolved = cirq.resolve_parameters(gate, {'theta': value})
    parameters[field] = float(value)
    assert getattr(resolved, field) == float(value)
    expected = _qsc_r1_reference_unitary(parameters['x_exponent'], parameters['z_exponent'], parameters['axis_phase_exponent'])
    np.testing.assert_allclose(cirq.unitary(resolved), expected, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_r1_resolve_rejects_complex_exponents_in_every_position_s1_12(field):
    parameters = {'x_exponent': 0.37, 'z_exponent': -0.29, 'axis_phase_exponent': 0.23}
    parameters[field] = sympy.Symbol('theta')
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed in cirq\\.PhasedXZGate'):
        cirq.resolve_parameters(gate, {'theta': 0.2 + 0.3j})

@pytest.mark.parametrize('parameters,expected', [((-0.25, -0.5, 0.125), (0.25, 1.5, 1.125)), ((1.75, 2.75, -0.875), (0.25, 0.75, 0.125)), ((1.0, 0.75, 0.125), (1.0, 0.0, 0.5)), ((0.0, -0.75, 1.625), (0.0, 1.25, 0.0)), ((-2.25, -2.5, 4.125), (0.25, 1.5, 1.125)), ((3.5, -3.25, -2.625), (0.5, 0.75, 0.375)), ((2.0, 0.375, -0.25), (0.0, 0.375, 0.0))])
def test_qsc_r1_canonical_parameters_preserve_physical_gate_s1_13(parameters, expected):
    assert _canonical_xza_mod_2(*parameters) == expected
    assert _canonical_xza_mod_2(*expected) == expected
    x, z, a = parameters
    canonical_x, canonical_z, canonical_a = expected
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical_gate = PhasedXZGate(x_exponent=canonical_x, z_exponent=canonical_z, axis_phase_exponent=canonical_a)
    assert gate == canonical_gate
    assert hash(gate) == hash(canonical_gate)
    _qsc_r1_assert_same_qubit_action(cirq.unitary(canonical_gate), _qsc_r1_reference_unitary(x, z, a))

def test_qsc_r1_periodic_equality_and_approximate_equality_are_quantitative_s1_14():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.25, axis_phase_exponent=0.125)
    periodic = PhasedXZGate(x_exponent=2.375, z_exponent=1.75, axis_phase_exponent=2.125)
    assert gate == periodic
    assert hash(gate) == hash(periodic)
    _qsc_r1_assert_same_qubit_action(cirq.unitary(periodic), cirq.unitary(gate))
    near = PhasedXZGate(x_exponent=0.375 + 1e-10, z_exponent=-0.25 - 2e-10, axis_phase_exponent=0.125 + 3e-10)
    assert cirq.approx_eq(gate, near, atol=1e-08)
    assert not cirq.approx_eq(gate, near, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(near), cirq.unitary(gate), rtol=1e-08, atol=1e-08)
    different = gate.with_z_exponent(0.25)
    assert not cirq.approx_eq(gate, different, atol=1e-08)
    np.testing.assert_allclose(abs(np.trace(cirq.unitary(gate).conj().T @ cirq.unitary(different))) / 2, np.sqrt(0.5), atol=1e-12)

def test_qsc_r1_numeric_rendering_repr_and_json_preserve_exponents_and_phase_s1_15():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.25, axis_phase_exponent=-0.125)
    label = 'PhXZ(a=-0.125,x=0.375,z=0.25)'
    assert str(gate) == label
    assert cirq.circuit_diagram_info(gate).wire_symbols == (label,)
    encoded = cirq.to_json(gate)
    assert json.loads(encoded) == {'cirq_type': 'PhasedXZGate', 'axis_phase_exponent': -0.125, 'x_exponent': 0.375, 'z_exponent': 0.25}
    reference = _qsc_r1_reference_unitary(0.375, 0.25, -0.125)
    for restored in [eval(repr(gate), {'cirq': cirq, 'sympy': sympy}), cirq.read_json(json_text=encoded)]:
        assert (restored.x_exponent, restored.z_exponent, restored.axis_phase_exponent) == (0.375, 0.25, -0.125)
        np.testing.assert_allclose(cirq.unitary(restored), reference, rtol=1e-11, atol=1e-12)

def test_qsc_r1_clifford_parameter_table_spans_all_24_physical_cliffords_s1_16():
    rotations = set()
    for x, z, a in sorted(_clifford_as_phasedzx_params()):
        assert _canonical_xza_mod_2(x, z, a) == (x, z, a)
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        reference = _qsc_r1_reference_unitary(x, z, a)
        np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-11, atol=1e-12)
        rotation = _qsc_r1_pauli_transfer(reference)[1:, 1:]
        integer_rotation = np.rint(rotation)
        np.testing.assert_allclose(rotation, integer_rotation, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.abs(integer_rotation).sum(axis=0), np.ones(3))
        np.testing.assert_array_equal(np.abs(integer_rotation).sum(axis=1), np.ones(3))
        np.testing.assert_allclose(np.linalg.det(integer_rotation), 1, atol=1e-12)
        rotations.add(tuple((int(value) for value in integer_rotation.ravel())))
    assert len(rotations) == 24

def test_qsc_r1_stabilizer_detection_matches_independent_pauli_conjugation_s1_17():
    for x, z, a in itertools.product([0.0, 0.5, 1.0], [0.0, 0.5, 1.0, 1.5], [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]):
        reference = _qsc_r1_reference_unitary(x, z, a)
        rotation = _qsc_r1_pauli_transfer(reference)[1:, 1:]
        expected_clifford = bool(np.allclose(rotation, np.rint(rotation), rtol=0, atol=1e-10))
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate) == expected_clifford
        canonical = gate.canonical_clifford()
        if expected_clifford:
            _qsc_r1_assert_same_qubit_action(cirq.unitary(canonical), reference)
        else:
            assert canonical is None

def test_qsc_r1_canonical_clifford_rounding_and_each_tolerance_boundary_s1_18():
    exact_parameters = {'x_exponent': 0.5, 'z_exponent': 1.5, 'axis_phase_exponent': 1.0}
    noisy = PhasedXZGate(x_exponent=0.5 + 2e-09, z_exponent=1.5 - 3e-09, axis_phase_exponent=1.0 + 4e-09)
    assert cirq.has_stabilizer_effect(noisy)
    canonical = noisy.canonical_clifford()
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == (0.5, 1.5, 1.0)
    assert canonical is not noisy
    assert canonical.canonical_clifford() is canonical
    np.testing.assert_allclose(cirq.unitary(canonical), _qsc_r1_reference_unitary(0.5, 1.5, 1.0), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(noisy), cirq.unitary(canonical), rtol=0, atol=5e-08)
    for field in exact_parameters:
        parameters = dict(exact_parameters)
        parameters[field] += 2e-08
        outside_tolerance = PhasedXZGate(**parameters)
        assert not cirq.has_stabilizer_effect(outside_tolerance)
        assert outside_tolerance.canonical_clifford() is None

@pytest.mark.parametrize('axis', [0, 1])
def test_qsc_r1_apply_unitary_on_asymmetric_entangled_complex_state_s1_19(axis):
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.23)
    psi = np.array([0.2, 0.3 * np.exp(0.37j), 0.4 * np.exp(-0.71j), 0.5 * np.exp(1.19j)], dtype=complex)
    psi /= np.linalg.norm(psi)
    assert abs(np.linalg.det(psi.reshape(2, 2))) > 0.1
    single_qubit_reference = _qsc_r1_reference_unitary(0.37, -0.29, 0.23)
    identity = _QSC_R1_PAULIS['I']
    full_reference = np.kron(single_qubit_reference, identity) if axis == 0 else np.kron(identity, single_qubit_reference)
    opposite_axis_reference = np.kron(identity, single_qubit_reference) if axis == 0 else np.kron(single_qubit_reference, identity)
    expected_state = full_reference @ psi
    expected_rho = np.outer(expected_state, expected_state.conj())
    opposite_state = opposite_axis_reference @ psi
    opposite_rho = np.outer(opposite_state, opposite_state.conj())
    assert np.linalg.norm(expected_rho - opposite_rho) > 0.001
    target = psi.reshape(2, 2).copy()
    actual = cirq.apply_unitary(gate, cirq.ApplyUnitaryArgs(target_tensor=target, available_buffer=np.empty_like(target), axes=(axis,))).reshape(4)
    actual_rho = np.outer(actual, actual.conj())
    np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-11, atol=1e-12)
    for first, second in [('I', 'Y'), ('Y', 'I'), ('X', 'Y'), ('Y', 'X'), ('Y', 'Y')]:
        observable = np.kron(_QSC_R1_PAULIS[first], _QSC_R1_PAULIS[second])
        np.testing.assert_allclose(np.trace(actual_rho @ observable), np.trace(expected_rho @ observable), rtol=1e-11, atol=1e-12)
    inverse_target = actual.reshape(2, 2).copy()
    restored = cirq.apply_unitary(cirq.inverse(gate), cirq.ApplyUnitaryArgs(target_tensor=inverse_target, available_buffer=np.empty_like(inverse_target), axes=(axis,))).reshape(4)
    np.testing.assert_allclose(np.outer(restored, restored.conj()), np.outer(psi, psi.conj()), rtol=1e-11, atol=1e-12)

# === Segment 2 ===
import re
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate
_QSC_R1_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _qsc_r1_reference_unitary_s2(x, z, a):
    """Independent spectral-projector oracle, including Cirq's global phase."""
    identity = _QSC_R1_PAULIS['I']
    pauli_x = _QSC_R1_PAULIS['X']
    x_power = (identity + pauli_x + np.exp(1j * np.pi * x) * (identity - pauli_x)) / 2
    z_before = np.diag([1, np.exp(-1j * np.pi * a)])
    z_after = np.diag([1, np.exp(1j * np.pi * (a + z))])
    return z_after @ x_power @ z_before

def _qsc_r1_pauli_transfer_s2(unitary):
    basis = tuple(_QSC_R1_PAULIS.values())
    return np.array([[np.trace(unitary.conj().T @ p @ unitary @ q).real / 2 for q in basis] for p in basis])

def _qsc_r1_assert_same_qubit_action_s2(actual, reference):
    """Compare physical action without fixing the global-phase gauge."""
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1.0, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(_qsc_r1_pauli_transfer_s2(actual), _qsc_r1_pauli_transfer_s2(reference), rtol=1e-11, atol=1e-12)

def test_qsc_r1_qasm_u3_parameters_have_correct_complex_rotation_semantics_s2_1():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.25, axis_phase_exponent=-0.125)
    qubit = cirq.LineQubit(0)
    args = cirq.QasmArgs(version='2.0', precision=10, qubit_id_map={qubit: 'q[0]'})
    qasm_text = cirq.qasm(gate, args=args, qubits=(qubit,))
    match = re.fullmatch('\\s*u3\\s*\\(\\s*([^,()]+),\\s*([^,()]+),\\s*([^,()]+)\\)\\s+q\\[0\\]\\s*;\\s*', qasm_text)
    assert match is not None, f'Expected one u3 instruction on q[0]: {qasm_text!r}'
    theta, phi, lam = (float(sympy.sympify(angle, locals={'pi': sympy.pi})) for angle in match.groups())
    qasm_matrix = np.array([[np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + lam)) * np.cos(theta / 2)]], dtype=complex)
    reference = _qsc_r1_reference_unitary_s2(0.375, 0.25, -0.125)
    _qsc_r1_assert_same_qubit_action_s2(qasm_matrix, reference)
    _qsc_r1_assert_same_qubit_action_s2(cirq.unitary(gate), qasm_matrix)
    with pytest.raises(ValueError):
        cirq.qasm(gate, args=cirq.QasmArgs(version='1.0', qubit_id_map={qubit: 'q[0]'}), qubits=(qubit,))

@pytest.mark.parametrize('x,z,a', [(0.375, 0.25, 0.1875), (-0.625, 0.375, -0.3125), (1.25, -0.625, 0.1875)])
def test_qsc_r1_pauli_expansion_all_keys_have_exact_complex_semantics_s2_2(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    reference = _qsc_r1_reference_unitary_s2(x, z, a)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    actual_coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    expected_coefficients = np.array([np.trace(pauli @ reference) / 2 for pauli in _QSC_R1_PAULIS.values()], dtype=complex)
    assert np.all(np.abs(expected_coefficients) > 0.1)
    np.testing.assert_allclose(actual_coefficients, expected_coefficients, rtol=1e-11, atol=1e-12)
    reconstructed = sum((coefficient * pauli for coefficient, pauli in zip(actual_coefficients, _QSC_R1_PAULIS.values())), np.zeros((2, 2), dtype=complex))
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-11, atol=1e-12)

# === Segment 3 ===
import cirq
import numpy as np
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

@pytest.mark.parametrize('x,z,a', [(0.37, -0.23, 0.19), (-0.63, 0.41, -0.27), (0.5, 0.73, 0.17), (1.5, -0.42, 0.61), (-0.5, 0.29, -0.33), (2.5, -0.61, 1.23)])
def test_qsc_r2_pauli_expansion_reads_every_key_against_exact_matrix_s3_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    eigenphase = np.exp(1j * np.pi * x)
    x_power = 0.5 * np.array([[1 + eigenphase, 1 - eigenphase], [1 - eigenphase, 1 + eigenphase]], dtype=complex)
    reference = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    expected = np.array([np.trace(p @ reference) / 2 for p in paulis])
    assert np.min(np.abs(expected)) > 0.05
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    np.testing.assert_allclose(coefficients, expected, rtol=1e-12, atol=1e-12)
    ci, cx, cy, cz = coefficients
    reconstructed = np.array([[ci + cz, cx - 1j * cy], [cx + 1j * cy, ci - cz]], dtype=complex)
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(coefficients, coefficients), 1, atol=1e-12)

@pytest.mark.parametrize('x,z,a,expected', [(0, 0.5, -0.37, ((1 + 1j) / 2, 0, 0, (1 - 1j) / 2)), (0.5, 0, 0, ((1 + 1j) / 2, (1 - 1j) / 2, 0, 0)), (0.5, 0, 0.5, ((1 + 1j) / 2, 0, (1 - 1j) / 2, 0)), (1, 0, 0.25, (0, np.sqrt(0.5), np.sqrt(0.5), 0)), (1, 1, 0, (0, 0, 1j, 0)), (0, 0, 0.91, (1, 0, 0, 0))])
def test_qsc_r2_pauli_expansion_known_axes_zeros_and_global_phase_s3_2(x, z, a, expected):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    actual = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    ci, cx, cy, cz = expected
    expected_matrix = np.array([[ci + cz, cx - 1j * cy], [cx + 1j * cy, ci - cz]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(gate), expected_matrix, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.37, -0.23, 0.19), (-0.5, 0.29, -0.33)])
def test_qsc_r2_pauli_expansion_adjoint_phase_covariance_and_z_updates_s3_3(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    unitary = cirq.unitary(gate)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    inverse = gate ** (-1)
    inverse_unitary = cirq.unitary(inverse)
    np.testing.assert_allclose(inverse_unitary, unitary.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inverse_unitary @ unitary, np.eye(2), atol=1e-12)
    inverse_expansion = cirq.pauli_expansion(inverse)
    np.testing.assert_allclose([inverse_expansion['I'], inverse_expansion['X'], inverse_expansion['Y'], inverse_expansion['Z']], coefficients.conj(), rtol=1e-12, atol=1e-12)
    for turns in (-0.173, 0.137):
        phased = cirq.phase_by(gate, turns, 0)
        theta = 2 * np.pi * turns
        basis_phase = np.diag([1, np.exp(1j * theta)])
        np.testing.assert_allclose(cirq.unitary(phased), basis_phase @ unitary @ basis_phase.conj().T, rtol=1e-12, atol=1e-12)
        phased_expansion = cirq.pauli_expansion(phased)
        ci, cx, cy, cz = coefficients
        np.testing.assert_allclose([phased_expansion['I'], phased_expansion['X'], phased_expansion['Y'], phased_expansion['Z']], [ci, np.cos(theta) * cx - np.sin(theta) * cy, np.sin(theta) * cx + np.cos(theta) * cy, cz], rtol=1e-12, atol=1e-12)
    for new_z in (-0.625, 0.625):
        changed = gate.with_z_exponent(new_z)
        extra_z = np.diag([1, np.exp(1j * np.pi * (new_z - z))])
        np.testing.assert_allclose(cirq.unitary(changed), extra_z @ unitary, rtol=1e-12, atol=1e-12)
    assert gate.z_exponent == z
    assert gate ** 1 is gate
    for unsupported_power in (0, 0.5, 2):
        with pytest.raises(TypeError):
            _ = gate ** unsupported_power
