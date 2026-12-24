# === Segment 0 ===
import itertools
import json
from fractions import Fraction
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
ATOL = 1e-12
PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
NUMERIC_CASES = [(0.0, 0.0, 0.375), (0.0, -0.625, 1.125), (0.5, 0.25, -0.375), (-0.5, -0.25, 0.625), (1.5, -0.375, 0.125), (-1.5, 0.625, -1.25), (1.0, 0.75, -0.125), (2.0, -1.25, 0.375), (0.317, -0.829, 0.271), (-2.375, 3.125, -4.625)]
CANONICAL_CASES = [((0.0, 3.5, 0.375), (0.0, -0.5, 0.0)), ((2.0, -3.0, 17.0), (0.0, 1.0, 0.0)), ((-0.25, 0.5, 0.125), (0.25, 0.5, -0.875)), ((1.75, 0.5, -0.25), (0.25, 0.5, 0.75)), ((4.25, 2.5, 4.75), (0.25, 0.5, 0.75)), ((-1.0, 0.5, 0.125), (1.0, 0.0, -0.625)), ((1.0, 0.5, 0.125), (1.0, 0.0, 0.375)), ((1.0, 0.0, 1.25), (1.0, 0.0, -0.75)), ((0.5, -1.0, -1.0), (0.5, 1.0, 1.0)), ((0.5, 1.25, 1.75), (0.5, -0.75, -0.25)), ((-2.5, -4.25, -2.25), (0.5, -0.25, 0.75))]

def _gate(x, z, a):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)

def _fields(gate):
    return (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent)

def _z_matrix(exponent):
    return np.diag([1.0, np.exp(1j * np.pi * exponent)])

def _reference_unitary(x, z, a):
    phase = np.exp(1j * np.pi * x)
    x_power = ((1 + phase) * PAULIS['I'] + (1 - phase) * PAULIS['X']) / 2
    return _z_matrix(a + z) @ x_power @ _z_matrix(-a)

def _assert_up_to_global_phase(actual, expected, atol=ATOL):
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    phase = np.vdot(expected, actual) / np.vdot(expected, expected)
    assert abs(phase) == pytest.approx(1.0, abs=atol, rel=0)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=0)

def test_constructor_properties_qubit_shape_and_read_only_properties_s0_1():
    gate = _gate(-2.375, 3.125, -4.625)
    assert _fields(gate) == (-2.375, 3.125, -4.625)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.parameter_names(gate) == set()
    assert not cirq.is_parameterized(gate)
    q = cirq.LineQubit(0)
    operation = gate.on(q)
    assert operation.qubits == (q,)
    assert operation.gate is gate
    for name in ('x_exponent', 'z_exponent', 'axis_phase_exponent'):
        with pytest.raises(AttributeError):
            setattr(gate, name, 0.0)
    x, z, a = sympy.symbols('x z a')
    symbolic = _gate(2 * x + z, z - a, a / 2)
    assert _fields(symbolic) == (2 * x + z, z - a, a / 2)
    assert cirq.parameter_names(symbolic) == {'x', 'z', 'a'}

def test_constructor_requires_all_keyword_arguments_s0_2():
    with pytest.raises(TypeError):
        PhasedXZGate(0.1, 0.2, 0.3)
    kwargs = {'x_exponent': 0.1, 'z_exponent': 0.2, 'axis_phase_exponent': 0.3}
    for missing in kwargs:
        with pytest.raises(TypeError):
            PhasedXZGate(**{k: v for k, v in kwargs.items() if k != missing})
    with pytest.raises(TypeError):
        PhasedXZGate(**kwargs, unexpected=1)

def test_operation_rejects_wrong_qubit_count_and_dimension_s0_3():
    gate = _gate(0.375, -0.25, 0.125)
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        gate.on()
    with pytest.raises(ValueError):
        gate.on(q0, q1)
    with pytest.raises(ValueError):
        gate.on(cirq.LineQid(0, dimension=3))

@pytest.mark.parametrize('x,z,a', NUMERIC_CASES)
def test_unitary_matches_independent_reference_and_preserves_inner_products_s0_4(x, z, a):
    gate = _gate(x, z, a)
    actual = cirq.unitary(gate)
    expected = _reference_unitary(x, z, a)
    assert cirq.has_unitary(gate)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(actual.conj().T @ actual, PAULIS['I'], atol=ATOL, rtol=0)
    assert np.linalg.det(actual) == pytest.approx(np.exp(1j * np.pi * (x + z)), abs=ATOL, rel=0)
    rng = np.random.default_rng(42)
    states = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    states /= np.linalg.norm(states, axis=0)
    evolved = actual @ states
    np.testing.assert_allclose(evolved, expected @ states, atol=ATOL, rtol=0)
    np.testing.assert_allclose(np.sum(np.abs(evolved) ** 2, axis=0), np.ones(3), atol=ATOL, rtol=0)
    np.testing.assert_allclose(evolved.conj().T @ evolved, states.conj().T @ states, atol=ATOL, rtol=0)

@pytest.mark.parametrize('x', [0.5, 1.5, -0.5, -1.5, 2.5, -2.5])
def test_half_integer_x_unitaries_have_exact_entries_s0_5(x):
    diagonal = 0.5 + (0.5j if x % 2 == 0.5 else -0.5j)
    off_diagonal = diagonal.conjugate()
    expected = np.array([[diagonal, off_diagonal], [off_diagonal, diagonal]])
    np.testing.assert_array_equal(cirq.unitary(_gate(x, 0, 0)), expected)

@pytest.mark.parametrize('parameters,expected', [((0.0, 0.0, 0.375), PAULIS['I']), ((1.0, 0.0, 0.0), PAULIS['X']), ((1.0, 0.0, 0.5), PAULIS['Y']), ((0.0, 1.0, -0.625), PAULIS['Z']), ((0.0, 0.5, 0.375), np.diag([1, 1j]))])
def test_known_gates_have_correct_global_phase_s0_6(parameters, expected):
    np.testing.assert_allclose(cirq.unitary(_gate(*parameters)), expected, atol=ATOL, rtol=0)

@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('parameters', [(0.5, -0.25, 0.375), (0.317, 0.829, -0.271)])
def test_apply_unitary_on_each_axis_of_general_three_qubit_state_s0_7(axis, parameters):
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    original = state.copy()
    local = _reference_unitary(*parameters)
    full_matrix = np.kron(np.eye(2 ** axis), np.kron(local, np.eye(2 ** (2 - axis))))
    expected = full_matrix @ state
    tensor = state.reshape(2, 2, 2).copy()
    result = cirq.apply_unitary(_gate(*parameters), cirq.ApplyUnitaryArgs(target_tensor=tensor, available_buffer=np.empty_like(tensor), axes=(axis,)))
    np.testing.assert_allclose(result.reshape(8), expected, atol=ATOL, rtol=0)
    assert np.vdot(result.reshape(8), result.reshape(8)) == pytest.approx(1, abs=ATOL, rel=0)
    np.testing.assert_array_equal(state, original)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_parameterized_gate_reports_missing_numeric_protocols_s0_8(field):
    t = sympy.Symbol('t')
    kwargs = {'x_exponent': 0.375, 'z_exponent': -0.25, 'axis_phase_exponent': 0.125}
    kwargs[field] = t + 2
    gate = PhasedXZGate(**kwargs)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'t'}
    assert not cirq.has_unitary(gate)
    assert gate._unitary_() is None
    assert cirq.unitary(gate, default=None) is None
    with pytest.raises(TypeError):
        cirq.unitary(gate)
    assert gate._pauli_expansion_() is NotImplemented
    assert cirq.pauli_expansion(gate, default=None) is None
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None

@pytest.mark.parametrize('parameters', [(0.317, -0.829, 0.271), (0.0, 0.5, -0.25), (sympy.Symbol('x'), 2 * sympy.Symbol('z'), sympy.Symbol('a') + sympy.Rational(1, 4))])
def test_decomposition_has_exact_order_exponents_and_unitary_s0_9(parameters):
    x, z, a = parameters
    q = cirq.LineQubit(0)
    gate = _gate(x, z, a)
    operations = cirq.decompose_once(gate.on(q))
    assert operations == [cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z)]
    assert [op.qubits for op in operations] == [(q,), (q,), (q,)]
    assert [op.gate.exponent for op in operations] == [-a, x, a + z]
    resolver = {'x': 0.375, 'z': -0.125, 'a': 0.625}
    resolved_gate = cirq.resolve_parameters(gate, resolver)
    resolved_circuit = cirq.resolve_parameters(cirq.Circuit(operations), resolver)
    np.testing.assert_allclose(cirq.unitary(resolved_circuit), _reference_unitary(*_fields(resolved_gate)), atol=ATOL, rtol=0)

@pytest.mark.parametrize('x,z,a', NUMERIC_CASES)
def test_inverse_and_identity_power_s0_10(x, z, a):
    gate = _gate(x, z, a)
    assert gate ** 1 is gate
    assert gate ** 1.0 is gate
    inverse = gate ** (-1)
    assert _fields(inverse) == (-x, -z, a + z)
    assert cirq.inverse(gate) == inverse
    unitary = _reference_unitary(x, z, a)
    np.testing.assert_allclose(cirq.unitary(inverse), unitary.conj().T, atol=ATOL, rtol=0)
    np.testing.assert_allclose(cirq.unitary(inverse) @ unitary, PAULIS['I'], atol=ATOL, rtol=0)
    np.testing.assert_allclose(_fields(inverse ** (-1)), _fields(gate), atol=ATOL, rtol=0)

def test_symbolic_inverse_resolves_to_conjugate_transpose_s0_11():
    x, z, a = sympy.symbols('x z a')
    gate = _gate(x, z, a)
    inverse = gate ** (-1)
    assert _fields(inverse) == (-x, -z, z + a)
    assert inverse ** (-1) == gate
    assert cirq.parameter_names(inverse) == {'x', 'z', 'a'}
    resolver = {'x': 0.317, 'z': -0.829, 'a': 0.271}
    np.testing.assert_allclose(cirq.unitary(cirq.resolve_parameters(inverse, resolver)), _reference_unitary(0.317, -0.829, 0.271).conj().T, atol=ATOL, rtol=0)

@pytest.mark.parametrize('exponent', [-2, 0, 0.5, 2])
def test_unsupported_powers_return_not_implemented_and_raise_s0_12(exponent):
    gate = _gate(0.375, -0.25, 0.125)
    assert gate.__pow__(exponent) is NotImplemented
    with pytest.raises(TypeError):
        _ = gate ** exponent

@pytest.mark.parametrize('z0,y,z1', [(0, 0, 0), (0.2, 0.37, -0.8), (-1.25, 1.5, 2.75), (0.5, -0.25, -0.5)])
def test_zyz_constructors_match_time_order_and_angle_units_s0_13(z0, y, z1):
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_angles = PhasedXZGate.from_zyz_angles(z0 * np.pi, y * np.pi, z1 * np.pi)
    expected_fields = (y, z0 + z1, 0.5 - z0)
    np.testing.assert_allclose(_fields(from_exponents), expected_fields, atol=ATOL, rtol=0)
    np.testing.assert_allclose(_fields(from_angles), expected_fields, atol=ATOL, rtol=0)
    phase = np.exp(1j * np.pi * y)
    y_power = ((1 + phase) * PAULIS['I'] + (1 - phase) * PAULIS['Y']) / 2
    expected = _z_matrix(z1) @ y_power @ _z_matrix(z0)
    for gate in (from_exponents, from_angles):
        np.testing.assert_allclose(cirq.unitary(gate), expected, atol=ATOL, rtol=0)

def test_from_zyz_exponents_preserves_symbolic_expressions_s0_14():
    z0, y, z1 = sympy.symbols('z0 y z1')
    gate = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    assert _fields(gate) == (y, z0 + z1, 0.5 - z0)
    assert cirq.parameter_names(gate) == {'z0', 'y', 'z1'}
    resolved = cirq.resolve_parameters(gate, {'z0': 0.25, 'y': -0.375, 'z1': 0.625})
    np.testing.assert_allclose(cirq.unitary(resolved), _reference_unitary(-0.375, 0.875, 0.25), atol=ATOL, rtol=0)

def test_from_matrix_reconstructs_known_and_general_complex_unitaries_s0_15():
    matrices = [PAULIS['I'], PAULIS['X'], PAULIS['Y'], PAULIS['Z'], np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2), np.diag([1, 1j]), np.diag([1, np.exp(1j * np.pi / 4)])]
    rng = np.random.default_rng(42)
    for _ in range(6):
        raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        unitary, _ = np.linalg.qr(raw)
        matrices.append(unitary)
    for matrix, phase in itertools.product(matrices, [1, np.exp(0.713j)]):
        supplied = phase * matrix
        original = supplied.copy()
        gate = PhasedXZGate.from_matrix(supplied)
        np.testing.assert_array_equal(supplied, original)
        _assert_up_to_global_phase(cirq.unitary(gate), supplied)
        np.testing.assert_allclose(cirq.unitary(gate).conj().T @ cirq.unitary(gate), PAULIS['I'], atol=ATOL, rtol=0)
        x, z, a = _fields(gate)
        assert 0 <= x <= 1
        assert -1 < z <= 1
        assert -1 < a <= 1
        if x == 0:
            assert a == 0
        if x == 1:
            assert z == 0
        np.testing.assert_allclose(_fields(gate._canonical()), (x, z, a), atol=ATOL, rtol=0)

@pytest.mark.parametrize('parameters,expected', CANONICAL_CASES)
def test_canonicalization_equality_hash_and_modulo_two_helper_s0_16(parameters, expected):
    gate = _gate(*parameters)
    canonical = gate._canonical()
    expected_gate = _gate(*expected)
    assert _fields(canonical) == expected
    assert _fields(canonical._canonical()) == expected
    assert gate == canonical == expected_gate
    assert hash(gate) == hash(canonical) == hash(expected_gate)
    assert len({gate, canonical, expected_gate}) == 1
    assert cirq.approx_eq(gate, expected_gate, atol=ATOL)
    _assert_up_to_global_phase(_reference_unitary(*parameters), _reference_unitary(*expected))
    expected_mod_two = (expected[0], expected[1] % 2, expected[2] % 2)
    actual_mod_two = _canonical_xza_mod_2(*parameters)
    assert actual_mod_two == expected_mod_two
    assert _canonical_xza_mod_2(*actual_mod_two) == expected_mod_two
    assert 0 <= actual_mod_two[0] <= 1
    assert 0 <= actual_mod_two[1] < 2
    assert 0 <= actual_mod_two[2] < 2

def test_symbolic_canonicalization_branches_without_numeric_coercion_s0_17():
    x, z, a = sympy.symbols('x z a')
    cases = [((x, z, a), (x, z, a)), ((0, z, a), (0, z, 0)), ((1, z, a), (1, 0, a + z / 2)), ((x, 3, -3), (x, 1, 1)), ((-0.5, z, a), (0.5, z, a + 1))]
    resolver = {'x': 0.375, 'z': -0.625, 'a': 0.125}
    for parameters, expected in cases:
        gate = _gate(*parameters)
        canonical = gate._canonical()
        assert _fields(canonical) == expected
        _assert_up_to_global_phase(cirq.unitary(cirq.resolve_parameters(gate, resolver)), cirq.unitary(cirq.resolve_parameters(canonical, resolver)))

def test_parameterized_equality_uses_raw_expressions_s0_18():
    t = sympy.Symbol('t')
    gate = _gate(t, 0.5, 0.125)
    identical = _gate(t, 0.5, 0.125)
    assert gate == identical
    assert hash(gate) == hash(identical)
    assert cirq.approx_eq(gate, identical, atol=ATOL)
    assert gate != _gate(t + 2, 0.5, 0.125)
    assert gate != _gate(t, 2.5, 0.125)
    assert gate != _gate(t, 0.5, 2.125)
    assert gate != cirq.X
    assert gate != object()
    assert _gate(0, t, sympy.Symbol('a')) != _gate(0, t, 0)

def test_approximate_equality_tolerance_and_periodic_boundaries_s0_19():
    base = _gate(0.375, 0.25, -0.125)
    nearby = _gate(0.375 + 2e-09, 0.25 - 2e-09, -0.125 + 2e-09)
    assert base != nearby
    assert cirq.approx_eq(base, nearby, atol=1e-08)
    assert not cirq.approx_eq(base, nearby, atol=1e-11)
    assert not cirq.approx_eq(base, _gate(0.5, 0.25, -0.125), atol=0.001)
    for index in (1, 2):
        left = [0.375, 0.25, 0.125]
        right = left.copy()
        left[index] = 1 - 1e-09
        right[index] = -1 + 1e-09
        assert _gate(*left) != _gate(*right)
        assert cirq.approx_eq(_gate(*left), _gate(*right), atol=3e-09)
        assert not cirq.approx_eq(_gate(*left), _gate(*right), atol=1e-10)

@pytest.mark.parametrize('replacement', [-0.625, sympy.Symbol('z') + sympy.Rational(1, 4)])
def test_with_z_exponent_preserves_other_fields_and_original_s0_20(replacement):
    original = _gate(0.375, 0.125, -0.25)
    modified = original.with_z_exponent(replacement)
    assert modified is not original
    assert _fields(original) == (0.375, 0.125, -0.25)
    assert _fields(modified) == (0.375, replacement, -0.25)
    resolved = cirq.resolve_parameters(modified, {'z': 0.5})
    expected_z = -0.625 if replacement == -0.625 else 0.75
    np.testing.assert_allclose(cirq.unitary(resolved), _reference_unitary(0.375, expected_z, -0.25), atol=ATOL, rtol=0)

def test_parameter_resolution_full_and_partial_expressions_s0_21():
    t, u, v = sympy.symbols('t u v')
    gate = _gate(2 * t + u, t - u / 2, v + sympy.Rational(1, 4))
    original_fields = _fields(gate)
    assert cirq.parameter_names(gate) == {'t', 'u', 'v'}
    partial = cirq.resolve_parameters(gate, {'t': 0.125})
    assert cirq.parameter_names(partial) == {'u', 'v'}
    expected_partial = (u + sympy.Rational(1, 4), sympy.Rational(1, 8) - u / 2, v + sympy.Rational(1, 4))
    for actual, expected in zip(_fields(partial), expected_partial):
        assert sympy.simplify(actual - expected).equals(0)
    resolved = cirq.resolve_parameters(gate, {'t': 0.125, 'u': 0.5, 'v': -0.75})
    assert _fields(resolved) == (0.75, -0.125, -0.5)
    assert cirq.parameter_names(resolved) == set()
    assert not cirq.is_parameterized(resolved)
    np.testing.assert_allclose(cirq.unitary(resolved), _reference_unitary(0.75, -0.125, -0.5), atol=ATOL, rtol=0)
    assert _fields(gate) == original_fields

def test_recursive_and_single_step_parameter_resolution_s0_22():
    t, u, v = sympy.symbols('t u v')
    gate = _gate(t, u, v)
    resolver = cirq.ParamResolver({'t': u, 'u': v, 'v': 0.25})
    once = cirq.resolve_parameters(gate, resolver, recursive=False)
    recursive = cirq.resolve_parameters(gate, resolver, recursive=True)
    assert _fields(once) == (u, v, 0.25)
    assert cirq.parameter_names(once) == {'u', 'v'}
    assert _fields(recursive) == (0.25, 0.25, 0.25)
    assert cirq.parameter_names(recursive) == set()
    np.testing.assert_allclose(cirq.unitary(recursive), _reference_unitary(0.25, 0.25, 0.25), atol=ATOL, rtol=0)

def test_resolution_converts_non_float_real_numbers_to_floats_s0_23():
    x, z, a = sympy.symbols('x z a')
    resolved = cirq.resolve_parameters(_gate(x, z, a), {'x': np.int64(2), 'z': -1, 'a': Fraction(3, 4)})
    assert _fields(resolved) == (2.0, -1.0, 0.75)
    assert all((isinstance(value, float) for value in _fields(resolved)))
    np.testing.assert_allclose(cirq.unitary(resolved), _reference_unitary(2.0, -1.0, 0.75), atol=ATOL, rtol=0)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('value', [0.25 + 0.5j, np.complex128(-0.375j)])
def test_resolution_rejects_complex_exponents_in_every_field_s0_24(field, value):
    t = sympy.Symbol('t')
    kwargs = {'x_exponent': 0.375, 'z_exponent': -0.25, 'axis_phase_exponent': 0.125}
    kwargs[field] = t
    gate = PhasedXZGate(**kwargs)
    with pytest.raises(ValueError, match='Complex exponent .*not allowed'):
        cirq.resolve_parameters(gate, {'t': value})
    assert getattr(gate, field) == t
    assert cirq.parameter_names(gate) == {'t'}

@pytest.mark.parametrize('turns', [0.0, 0.125, -0.37, 1.25])
def test_phase_by_matches_z_conjugation_s0_25(turns):
    gate = _gate(0.317, -0.829, 0.271)
    phased = cirq.phase_by(gate, turns, 0)
    assert _fields(phased) == (0.317, -0.829, 0.271 + 2 * turns)
    expected = _z_matrix(2 * turns) @ _reference_unitary(0.317, -0.829, 0.271) @ _z_matrix(-2 * turns)
    np.testing.assert_allclose(cirq.unitary(phased), expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(_fields(cirq.phase_by(phased, -turns, 0)), _fields(gate), atol=ATOL, rtol=0)
    assert _fields(gate) == (0.317, -0.829, 0.271)

def test_symbolic_phase_by_and_invalid_qubit_index_s0_26():
    x, z, a, t = sympy.symbols('x z a t')
    gate = _gate(x, z, a)
    phased = cirq.phase_by(gate, t, 0)
    assert _fields(phased) == (x, z, a + 2 * t)
    assert cirq.parameter_names(phased) == {'x', 'z', 'a', 't'}
    for invalid_index in (-1, 1, 2):
        with pytest.raises(AssertionError):
            gate._phase_by_(0.125, invalid_index)

@pytest.mark.parametrize('x,z,a', NUMERIC_CASES)
def test_pauli_expansion_matches_trace_coefficients_and_reconstructs_unitary_s0_27(x, z, a):
    gate = _gate(x, z, a)
    expansion = cirq.pauli_expansion(gate)
    expected = _reference_unitary(x, z, a)
    assert set(expansion).issubset(PAULIS)
    reconstructed = np.zeros((2, 2), dtype=complex)
    squared_coefficients = 0.0
    for name, pauli in PAULIS.items():
        coefficient = expansion.get(name, 0)
        expected_coefficient = np.trace(pauli.conj().T @ expected) / 2
        assert coefficient == pytest.approx(expected_coefficient, abs=ATOL, rel=0)
        reconstructed += coefficient * pauli
        squared_coefficients += abs(coefficient) ** 2
    np.testing.assert_allclose(reconstructed, expected, atol=ATOL, rtol=0)
    assert squared_coefficients == pytest.approx(1.0, abs=ATOL, rel=0)

def test_numeric_repr_str_and_diagram_information_s0_28():
    gate = _gate(-0.5, 0.25, 0.125)
    expected_symbol = 'PhXZ(a=0.125,x=-0.5,z=0.25)'
    expected_repr = 'cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=-0.5, z_exponent=0.25)'
    assert str(gate) == expected_symbol
    assert repr(gate) == expected_repr
    info = cirq.circuit_diagram_info(gate)
    assert info.wire_symbols == (expected_symbol,)
    assert info.exponent == 1
    restored = eval(repr(gate), {'cirq': cirq, 'sympy': sympy, 'np': np})
    assert _fields(restored) == _fields(gate)
    np.testing.assert_allclose(cirq.unitary(restored), _reference_unitary(-0.5, 0.25, 0.125), atol=ATOL, rtol=0)

def test_numeric_json_preserves_raw_noncanonical_parameters_s0_29():
    gate = _gate(2.5, -3.25, 4.125)
    expected_fields = {'axis_phase_exponent': 4.125, 'x_exponent': 2.5, 'z_exponent': -3.25}
    assert gate._json_dict_() == expected_fields
    text = cirq.to_json(gate)
    assert json.loads(text) == {'cirq_type': 'PhasedXZGate', **expected_fields}
    restored = cirq.read_json(json_text=text)
    assert _fields(restored) == (2.5, -3.25, 4.125)
    np.testing.assert_allclose(cirq.unitary(restored), _reference_unitary(2.5, -3.25, 4.125), atol=ATOL, rtol=0)

def test_symbolic_repr_and_json_round_trips_s0_30():
    theta, phi = sympy.symbols('theta phi')
    gate = _gate(theta, 0.25, 2 * phi + sympy.Rational(1, 3))
    restored_values = [eval(repr(gate), {'cirq': cirq, 'sympy': sympy, 'np': np}), cirq.read_json(json_text=cirq.to_json(gate))]
    for restored in restored_values:
        assert _fields(restored) == _fields(gate)
        assert restored == gate
        assert cirq.parameter_names(restored) == {'theta', 'phi'}
        numeric = cirq.resolve_parameters(restored, {'theta': 0.375, 'phi': -0.125})
        np.testing.assert_allclose(cirq.unitary(numeric), _reference_unitary(0.375, 0.25, 1 / 12), atol=ATOL, rtol=0)

@pytest.mark.parametrize('x,z,a', [(0.25, 1.0, 0.125), (0.5, 0.5, 0.5), (0.0, 0.0, 0.5)])
def test_qasm_u3_parameters_and_encoded_unitary_s0_31(x, z, a):
    gate = _gate(x, z, a)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(version='2.0', precision=10, qubit_id_map={q: 'q[0]'})
    theta = x
    phi = z + a - 0.5
    lmda = 0.5 - a
    expected_text = args.format('u3({0:half_turns}, {1:half_turns}, {2:half_turns}) {3};\n', theta, phi, lmda, q)
    actual_text = cirq.qasm(gate, args=args, qubits=(q,))
    assert ''.join(actual_text.split()) == ''.join(expected_text.split())
    assert cirq.qasm(gate.on(q), args=args) == actual_text
    c = np.cos(np.pi * theta / 2)
    s = np.sin(np.pi * theta / 2)
    u3 = np.array([[c, -np.exp(1j * np.pi * lmda) * s], [np.exp(1j * np.pi * phi) * s, np.exp(1j * np.pi * (phi + lmda)) * c]])
    _assert_up_to_global_phase(u3, _reference_unitary(x, z, a))

def test_qasm_rejects_unsupported_version_s0_32():
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(version='9.9', qubit_id_map={q: 'q[0]'})
    with pytest.raises(ValueError):
        cirq.qasm(_gate(0.25, 1.0, 0.125), args=args, qubits=(q,))

def test_clifford_parameter_table_cache_and_all_pauli_conjugation_actions_s0_33():
    expected = {(0.0, j / 2, 0.0) for j in range(4)} | {(0.5, j / 2, k / 2) for j in range(4) for k in range(4)} | {(1.0, 0.0, k / 4) for k in range(8)}
    table = _clifford_as_phasedzx_params()
    assert table == frozenset(expected)
    assert len(table) == 28
    assert isinstance(table, frozenset)
    assert _clifford_as_phasedzx_params() is table
    nonidentity_paulis = [PAULIS[name] for name in ('X', 'Y', 'Z')]
    distinct_actions = set()
    for parameters in sorted(table):
        gate = _gate(*parameters)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        assert _canonical_xza_mod_2(*parameters) == parameters
        unitary = cirq.unitary(gate)
        np.testing.assert_allclose(unitary, _reference_unitary(*parameters), atol=ATOL, rtol=0)
        transfer = np.array([[np.trace(p @ unitary @ q @ unitary.conj().T) / 2 for q in nonidentity_paulis] for p in nonidentity_paulis])
        signed_permutation = np.rint(transfer.real)
        np.testing.assert_allclose(transfer, signed_permutation, atol=ATOL, rtol=0)
        np.testing.assert_array_equal(np.sum(np.abs(signed_permutation), axis=0), np.ones(3))
        np.testing.assert_array_equal(np.sum(np.abs(signed_permutation), axis=1), np.ones(3))
        np.testing.assert_allclose(signed_permutation.T @ signed_permutation, np.eye(3), atol=ATOL, rtol=0)
        assert np.linalg.det(signed_permutation) == pytest.approx(1.0, abs=ATOL, rel=0)
        distinct_actions.add(tuple(signed_permutation.astype(int).ravel()))
    assert len(distinct_actions) == 24

@pytest.mark.parametrize('parameters,expected', [((-0.5, 2.5, -1.5), (0.5, 0.5, 1.5)), ((1.0, 0.5, 0.0), (1.0, 0.0, 0.25)), ((1.0, -0.5, 0.0), (1.0, 0.0, 1.75)), ((1.5, 3.0, -0.5), (0.5, 1.0, 0.5)), ((2.0, -0.5, 1.23), (0.0, 1.5, 0.0))])
def test_canonical_clifford_normalizes_noncanonical_parameters_s0_34(parameters, expected):
    gate = _gate(*parameters)
    assert cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    assert _fields(canonical) == expected
    assert canonical is not gate
    assert canonical.canonical_clifford() is canonical
    assert _fields(gate) == parameters
    _assert_up_to_global_phase(cirq.unitary(canonical), _reference_unitary(*parameters))

@pytest.mark.parametrize('field_index', [0, 1, 2])
@pytest.mark.parametrize('perturbation', [-5e-09, 5e-09])
def test_canonical_clifford_snaps_small_errors_in_each_field_s0_35(field_index, perturbation):
    parameters = [0.5, 0.5, 0.5]
    parameters[field_index] += perturbation
    gate = _gate(*parameters)
    assert cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    assert _fields(canonical) == (0.5, 0.5, 0.5)
    assert canonical is not gate
    assert canonical.canonical_clifford() is canonical
    assert _fields(gate) == tuple(parameters)
    np.testing.assert_allclose(cirq.unitary(gate), _reference_unitary(*parameters), atol=ATOL, rtol=0)
    _assert_up_to_global_phase(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-07)

@pytest.mark.parametrize('field_index', [0, 1, 2])
@pytest.mark.parametrize('perturbation', [-2e-08, 2e-08])
def test_clifford_detection_rejects_errors_outside_tolerance_s0_36(field_index, perturbation):
    parameters = [0.5, 0.5, 0.5]
    parameters[field_index] += perturbation
    gate = _gate(*parameters)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    assert _fields(gate) == tuple(parameters)

@pytest.mark.parametrize('parameters', [(0.25, 0.0, 0.0), (0.5, 0.25, 0.0), (0.5, 0.0, 0.25), (1.0, 0.0, 0.1)])
def test_non_clifford_two_decimal_parameters_are_not_in_clifford_table_s0_37(parameters):
    gate = _gate(*parameters)
    assert all((round(value, 2) == value for value in parameters))
    assert _canonical_xza_mod_2(*parameters) not in _clifford_as_phasedzx_params()
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    unitary = _reference_unitary(*parameters)
    paulis = [PAULIS[name] for name in ('X', 'Y', 'Z')]
    transfer = np.array([[np.trace(p @ unitary @ q @ unitary.conj().T) / 2 for q in paulis] for p in paulis])
    assert np.max(np.abs(transfer - np.rint(transfer.real))) > 0.001

# === Segment 1 ===
import cirq
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _gate_s1(x, z, a):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)

@pytest.mark.parametrize('use_unicode', [False, True])
def test_diagram_precision_and_symbolic_formatting_s1_1(use_unicode):
    args = cirq.CircuitDiagramInfoArgs(known_qubits=None, known_qubit_count=1, use_unicode_characters=use_unicode, precision=2, label_map=None)
    gate = _gate_s1(-0.654321, 0.987654, 0.123456)
    assert cirq.circuit_diagram_info(gate, args=args).wire_symbols == ('PhXZ(a=0.12,x=-0.65,z=0.99)',)
    x, z, a = sympy.symbols('x z a')
    symbolic = _gate_s1(x, z, a)
    assert str(symbolic) == 'PhXZ(a=a,x=x,z=z)'
    assert cirq.circuit_diagram_info(symbolic, args=args).wire_symbols == ('PhXZ(a=a,x=x,z=z)',)

# === Segment 2 ===
import json
from fractions import Fraction
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_PAULIS = (_I, _X, _Y, _Z)

def _qsc_r1_reference_unitary(x, z, a):
    """Independent oracle using X's spectral projectors and diagonal Z powers."""
    x_power = (_I + _X) / 2 + np.exp(1j * np.pi * x) * (_I - _X) / 2
    before = np.diag([1, np.exp(-1j * np.pi * a)])
    after = np.diag([1, np.exp(1j * np.pi * (a + z))])
    return after @ x_power @ before

def _qsc_r1_pauli_transfer(unitary):
    return np.array([[np.real(np.trace(unitary.conj().T @ p @ unitary @ q)) / 2 for q in _PAULIS[1:]] for p in _PAULIS[1:]])

def _qsc_r1_assert_same_rotation(actual, expected):
    """Compare gauge-free representations without fixing their global phase."""
    np.testing.assert_allclose(actual.conj().T @ actual, _I, rtol=0, atol=1e-12)
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_qsc_r1_pauli_transfer(actual), _qsc_r1_pauli_transfer(expected), rtol=0, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (-0.63, 0.41, -0.28), (1.5, 0.27, 0.19), (-0.5, -0.37, 0.61), (2.37, -1.29, -1.17)])
def test_qsc_r1_pauli_expansion_all_keys_have_phase_sensitive_values_s2_1(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected_unitary = _qsc_r1_reference_unitary(x, z, a)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    actual_coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    expected_coefficients = np.array([np.trace(p.conj().T @ expected_unitary) / 2 for p in _PAULIS])
    assert np.min(np.abs(expected_coefficients.real)) > 0.001
    assert np.min(np.abs(expected_coefficients.imag)) > 0.001
    np.testing.assert_allclose(actual_coefficients, expected_coefficients, rtol=0, atol=1e-12)
    reconstructed = sum((coefficient * p for coefficient, p in zip(actual_coefficients, _PAULIS)), np.zeros((2, 2), dtype=complex))
    np.testing.assert_allclose(reconstructed, expected_unitary, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), expected_unitary, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual_coefficients, actual_coefficients), 1, rtol=0, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    np.testing.assert_allclose(reconstructed @ psi, expected_unitary @ psi, rtol=0, atol=1e-12)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)

@pytest.mark.parametrize('x,z,a,expected_coefficients', [(0, 0, 0.271, (1, 0, 0, 0)), (1, 0, 0, (0, 1, 0, 0)), (1, 0, 0.5, (0, 0, 1, 0)), (0, 1, 0.271, (0, 0, 0, 1)), (0.5, 0, 0, (0.5 + 0.5j, 0.5 - 0.5j, 0, 0)), (-0.5, 0, 0.5, (0.5 - 0.5j, 0, 0.5 + 0.5j, 0)), (0, 0.5, 0.271, (0.5 + 0.5j, 0, 0, 0.5 - 0.5j))])
def test_qsc_r1_pauli_expansion_sparse_and_quarter_turn_limits_s2_2(x, z, a, expected_coefficients):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    actual = [expansion['I'], expansion['X'], expansion['Y'], expansion['Z']]
    np.testing.assert_allclose(actual, expected_coefficients, rtol=0, atol=1e-12)
    expected_matrix = sum((coefficient * p for coefficient, p in zip(expected_coefficients, _PAULIS)), np.zeros((2, 2), dtype=complex))
    np.testing.assert_allclose(cirq.unitary(gate), expected_matrix, rtol=0, atol=1e-12)
    np.testing.assert_allclose(expected_matrix, _qsc_r1_reference_unitary(x, z, a), rtol=0, atol=1e-12)

@pytest.mark.parametrize('x', [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
def test_qsc_r1_half_integer_x_unitaries_s2_3(x):
    z, a = (-0.417, 0.319)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    actual = cirq.unitary(gate)
    np.testing.assert_allclose(actual, _qsc_r1_reference_unitary(x, z, a), rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[0, 0].real, 0.5, rtol=0, atol=1e-14)
    np.testing.assert_allclose(abs(actual[0, 0].imag), 0.5, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.abs(actual), np.full((2, 2), 1 / np.sqrt(2)), rtol=0, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (-1.5, 0.27, -0.19)])
def test_qsc_r1_decomposition_preserves_noncommuting_rotation_s2_4(x, z, a):
    q = cirq.LineQubit(3)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    operations = list(cirq.decompose_once(gate.on(q)))
    assert operations == [cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z)]
    actual = cirq.unitary(cirq.Circuit(operations))
    _qsc_r1_assert_same_rotation(actual, _qsc_r1_reference_unitary(x, z, a))

def test_qsc_r1_inverse_is_complex_adjoint_and_unsupported_powers_raise_s2_5():
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected = _qsc_r1_reference_unitary(x, z, a)
    assert np.linalg.norm(expected - expected.conj().T) > 0.1
    assert np.linalg.norm(expected - expected.T) > 0.1
    assert np.linalg.norm(expected - expected.conj()) > 0.1
    inverse = cirq.inverse(gate)
    assert inverse.x_exponent == -x
    assert inverse.z_exponent == -z
    assert inverse.axis_phase_exponent == a + z
    actual_inverse = cirq.unitary(inverse)
    np.testing.assert_allclose(actual_inverse, expected.conj().T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual_inverse @ expected, _I, rtol=0, atol=1e-12)
    np.testing.assert_allclose(expected @ actual_inverse, _I, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.inverse(inverse)), expected, rtol=0, atol=1e-12)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    evolved = expected @ rho @ expected.conj().T
    np.testing.assert_allclose(actual_inverse @ evolved @ actual_inverse.conj().T, rho, rtol=0, atol=1e-12)
    assert gate ** 1 is gate
    for exponent in (0, 0.5, 2):
        with pytest.raises(TypeError):
            _ = gate ** exponent

@pytest.mark.parametrize('turns', [0.137, -0.213])
def test_qsc_r1_phase_by_conjugates_and_rotates_xy_coefficients_s2_6(turns):
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    phased = cirq.phase_by(gate, turns, 0)
    assert phased.x_exponent == x
    assert phased.z_exponent == z
    assert phased.axis_phase_exponent == a + 2 * turns
    reference = _qsc_r1_reference_unitary(x, z, a)
    diagonal = np.diag([1, np.exp(2j * np.pi * turns)])
    expected = diagonal @ reference @ diagonal.conj().T
    assert np.linalg.norm(expected - reference) > 0.1
    np.testing.assert_allclose(cirq.unitary(phased), expected, rtol=0, atol=1e-12)
    before = cirq.pauli_expansion(gate)
    after = cirq.pauli_expansion(phased)
    cosine, sine = (np.cos(2 * np.pi * turns), np.sin(2 * np.pi * turns))
    np.testing.assert_allclose([after['I'], after['X'], after['Y'], after['Z']], [before['I'], cosine * before['X'] - sine * before['Y'], sine * before['X'] + cosine * before['Y'], before['Z']], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.phase_by(phased, -turns, 0)), reference, rtol=0, atol=1e-12)

def test_qsc_r1_with_z_exponent_is_immutable_and_left_multiplies_z_s2_7():
    x, z, a, replacement_z = (0.37, -0.29, 0.23, 0.43)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    replacement = gate.with_z_exponent(replacement_z)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (x, z, a)
    assert (replacement.x_exponent, replacement.z_exponent, replacement.axis_phase_exponent) == (x, replacement_z, a)
    original_unitary = _qsc_r1_reference_unitary(x, z, a)
    extra_z = np.diag([1, np.exp(1j * np.pi * (replacement_z - z))])
    expected = extra_z @ original_unitary
    assert np.linalg.norm(expected - original_unitary) > 0.1
    np.testing.assert_allclose(cirq.unitary(replacement), expected, rtol=0, atol=1e-12)
    symbol = sympy.Symbol('replacement')
    symbolic = gate.with_z_exponent(symbol)
    assert cirq.parameter_names(symbolic) == {'replacement'}
    assert symbolic.x_exponent == x
    assert symbolic.axis_phase_exponent == a
    resolved = cirq.resolve_parameters(symbolic, {'replacement': replacement_z})
    np.testing.assert_allclose(cirq.unitary(resolved), expected, rtol=0, atol=1e-12)

@pytest.mark.parametrize('z0,y,z1', [(0.23, 0.47, -0.61), (-0.37, -0.53, 0.29)])
def test_qsc_r1_zyz_constructors_respect_rotation_order_s2_8(z0, y, z1):
    rz0 = np.diag(np.exp(np.array([-0.5j, 0.5j]) * np.pi * z0))
    rz1 = np.diag(np.exp(np.array([-0.5j, 0.5j]) * np.pi * z1))
    cosine, sine = (np.cos(np.pi * y / 2), np.sin(np.pi * y / 2))
    ry = np.array([[cosine, -sine], [sine, cosine]], dtype=complex)
    expected = rz1 @ ry @ rz0
    assert np.linalg.norm(expected - rz0 @ ry @ rz1) > 0.1
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    for gate in (from_exponents, from_angles):
        _qsc_r1_assert_same_rotation(cirq.unitary(gate), expected)

@pytest.mark.parametrize('seed', [42, 314159])
def test_qsc_r1_from_matrix_reconstructs_generic_complex_rotations_s2_9(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(matrix)
    diagonal = np.diag(r)
    unitary = q * (diagonal / np.abs(diagonal))
    assert np.linalg.norm(unitary - unitary.T) > 0.001
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.001
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    for reference in (unitary, np.exp(0.413j) * unitary, unitary.conj().T):
        gate = PhasedXZGate.from_matrix(reference)
        actual = cirq.unitary(gate)
        _qsc_r1_assert_same_rotation(actual, reference)
        actual_state = actual @ psi
        expected_state = reference @ psi
        np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.vdot(actual_state, _Y @ actual_state), np.vdot(expected_state, _Y @ expected_state), rtol=0, atol=1e-12)
        reconstructed = PhasedXZGate.from_matrix(actual)
        _qsc_r1_assert_same_rotation(cirq.unitary(reconstructed), reference)

def test_qsc_r1_recursive_and_single_step_parameter_resolution_s2_10():
    x, y, z, a = sympy.symbols('x y z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': y, 'y': 0.375, 'z': -0.125, 'a': 0.625})
    once = cirq.resolve_parameters(gate, resolver, recursive=False)
    assert once.x_exponent == y
    assert once.z_exponent == -0.125
    assert once.axis_phase_exponent == 0.625
    assert cirq.parameter_names(once) == {'y'}
    assert not cirq.has_unitary(once)
    recursive = cirq.resolve_parameters(gate, resolver, recursive=True)
    second_step = cirq.resolve_parameters(once, resolver, recursive=False)
    expected = _qsc_r1_reference_unitary(0.375, -0.125, 0.625)
    for resolved in (recursive, second_step):
        assert cirq.parameter_names(resolved) == set()
        np.testing.assert_allclose(cirq.unitary(resolved), expected, rtol=0, atol=1e-12)

def test_qsc_r1_real_numeric_parameter_resolution_s2_11():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = cirq.resolve_parameters(gate, {'x': Fraction(3, 8), 'z': Fraction(-1, 8), 'a': 1})
    assert (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent) == (0.375, -0.125, 1.0)
    np.testing.assert_allclose(cirq.unitary(resolved), _qsc_r1_reference_unitary(0.375, -0.125, 1.0), rtol=0, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_r1_parameter_resolution_rejects_complex_exponents_s2_12(field):
    parameters = {'x_exponent': 0.37, 'z_exponent': -0.29, 'axis_phase_exponent': 0.23}
    parameters[field] = sympy.Symbol('t')
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        cirq.resolve_parameters(gate, {'t': 0.125 + 0.25j})

@pytest.mark.parametrize('original,canonical', [((-0.25, 0.375, 0.125), (0.25, 0.375, -0.875)), ((1.75, 2.375, -0.875), (0.25, 0.375, 0.125)), ((2.0, -1.625, 0.731), (0.0, 0.375, 0.0)), ((1.0, 0.5, 0.125), (1.0, 0.0, 0.375)), ((0.375, -1.25, 2.125), (0.375, 0.75, 0.125)), ((0.375, 1.0, 0.125), (0.375, -1.0, 0.125))])
def test_qsc_r1_canonical_equality_is_phase_insensitive_s2_13(original, canonical):
    x, z, a = original
    cx, cz, ca = canonical
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    equivalent = PhasedXZGate(x_exponent=cx, z_exponent=cz, axis_phase_exponent=ca)
    assert gate == equivalent
    assert equivalent == gate
    assert hash(gate) == hash(equivalent)
    assert cirq.approx_eq(gate, equivalent, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), _qsc_r1_reference_unitary(x, z, a), rtol=0, atol=1e-12)
    _qsc_r1_assert_same_rotation(cirq.unitary(gate), cirq.unitary(equivalent))

def test_qsc_r1_approximate_equality_uses_numeric_tolerance_s2_14():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.23)
    near = PhasedXZGate(x_exponent=0.37 + 2e-09, z_exponent=-0.29 - 3e-09, axis_phase_exponent=0.23 + 4e-09)
    far = gate.with_z_exponent(-0.19)
    assert gate != near
    assert cirq.approx_eq(gate, near, atol=1e-07)
    assert not cirq.approx_eq(gate, near, atol=1e-11)
    assert gate != far
    assert not cirq.approx_eq(gate, far, atol=1e-07)
    np.testing.assert_allclose(cirq.unitary(near), cirq.unitary(gate), rtol=0, atol=5e-08)
    assert np.linalg.norm(cirq.unitary(far) - cirq.unitary(gate)) > 0.1

def test_qsc_r1_every_canonical_clifford_has_exact_signed_pauli_action_s2_15():
    halves = (0.0, 0.5, 1.0, 1.5)
    parameters = [(0.0, z, 0.0) for z in halves] + [(0.5, z, a) for z in halves for a in halves] + [(1.0, 0.0, k / 4) for k in range(8)]
    assert len(parameters) == 28
    for x, z, a in parameters:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate), (x, z, a)
        assert gate.canonical_clifford() is gate
        expected = _qsc_r1_reference_unitary(x, z, a)
        actual = cirq.unitary(gate)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        transfer = _qsc_r1_pauli_transfer(actual)
        signed_permutation = np.rint(_qsc_r1_pauli_transfer(expected))
        np.testing.assert_allclose(transfer, signed_permutation, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.sum(np.abs(signed_permutation), axis=0), np.ones(3))
        np.testing.assert_array_equal(np.sum(np.abs(signed_permutation), axis=1), np.ones(3))
        np.testing.assert_allclose(np.linalg.det(signed_permutation), 1, rtol=0, atol=1e-12)
        noisy = PhasedXZGate(x_exponent=x + 2e-10, z_exponent=z - 3e-10, axis_phase_exponent=a + 4e-10)
        assert cirq.has_stabilizer_effect(noisy), (x, z, a)
        snapped = noisy.canonical_clifford()
        assert snapped == gate
        np.testing.assert_allclose(cirq.unitary(snapped), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cirq.unitary(noisy), expected, rtol=0, atol=1e-08)

@pytest.mark.parametrize('x,z,a', [(0.37, -0.29, 0.23), (0.5, 0.25, 0.0), (1.0, 0.0, 0.125), (0.0, 0.125, 0.31), (0.5 + 2e-08, 0.5, 0.5), (0.5, 0.5 + 2e-08, 0.5), (0.5, 0.5, 0.5 + 2e-08)])
def test_qsc_r1_noncliffords_and_out_of_tolerance_are_rejected_s2_16(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    expected = _qsc_r1_reference_unitary(x, z, a)
    np.testing.assert_allclose(cirq.unitary(gate), expected, rtol=0, atol=1e-12)
    transfer = _qsc_r1_pauli_transfer(expected)
    assert np.max(np.abs(transfer - np.rint(transfer))) > 1e-08

def test_qsc_r1_repr_json_and_diagram_round_trip_s2_17():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.125, axis_phase_exponent=0.625)
    expected_text = 'PhXZ(a=0.625,x=0.375,z=-0.125)'
    assert str(gate) == expected_text
    diagram_info = cirq.circuit_diagram_info(gate)
    assert diagram_info.wire_symbols == (expected_text,)
    assert diagram_info.exponent == 1
    serialized = cirq.to_json(gate)
    assert json.loads(serialized) == {'cirq_type': 'PhasedXZGate', 'axis_phase_exponent': 0.625, 'x_exponent': 0.375, 'z_exponent': -0.125}
    expected = _qsc_r1_reference_unitary(0.375, -0.125, 0.625)
    for reconstructed in (cirq.read_json(json_text=serialized), eval(repr(gate), {'cirq': cirq})):
        assert reconstructed == gate
        assert (reconstructed.x_exponent, reconstructed.z_exponent, reconstructed.axis_phase_exponent) == (0.375, -0.125, 0.625)
        np.testing.assert_allclose(cirq.unitary(reconstructed), expected, rtol=0, atol=1e-12)

def test_qsc_r1_qasm_encodes_correct_order_and_angles_s2_18():
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(version='2.0', precision=12, qubit_id_map={q: 'q[0]'})
    text = cirq.qasm(gate, args=args, qubits=(q,))
    assert text.strip().endswith(';')
    instruction, destination = text.strip()[:-1].rsplit(')', 1)
    assert destination.strip() == 'q[0]'
    mnemonic, angle_text = instruction.split('(', 1)
    assert mnemonic.strip() == 'u3'
    theta, phi, lam = [float(sympy.sympify(token.strip(), locals={'pi': sympy.pi})) for token in angle_text.split(',')]
    cosine, sine = (np.cos(theta / 2), np.sin(theta / 2))
    qasm_unitary = np.array([[cosine, -np.exp(1j * lam) * sine], [np.exp(1j * phi) * sine, np.exp(1j * (phi + lam)) * cosine]], dtype=complex)
    _qsc_r1_assert_same_rotation(qasm_unitary, _qsc_r1_reference_unitary(x, z, a))
    with pytest.raises(ValueError):
        cirq.qasm(gate, args=cirq.QasmArgs(version='1.0', qubit_id_map={q: 'q[0]'}), qubits=(q,))

def test_qsc_r1_apply_unitary_respects_tensor_axis_and_controlled_global_phase_s2_19():
    x, z, a = (0.37, -0.29, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected_unitary = _qsc_r1_reference_unitary(x, z, a)
    psi = np.array([0.3, 0.4 * np.exp(1j * np.pi / 7), 0.5 * np.exp(-1j * np.pi / 3), np.sqrt(0.5) * np.exp(1j * np.pi / 5)])
    np.testing.assert_allclose(np.vdot(psi, psi), 1, rtol=0, atol=1e-12)
    for axis, expected_operator in ((0, np.kron(expected_unitary, _I)), (1, np.kron(_I, expected_unitary))):
        tensor = psi.reshape(2, 2).copy()
        actual = cirq.apply_unitary(gate, cirq.ApplyUnitaryArgs(target_tensor=tensor, available_buffer=np.empty_like(tensor), axes=(axis,)))
        np.testing.assert_allclose(actual.reshape(-1), expected_operator @ psi, rtol=0, atol=1e-12)
    controlled = gate.controlled()
    expected_controlled = np.zeros((4, 4), dtype=complex)
    expected_controlled[:2, :2] = _I
    expected_controlled[2:, 2:] = expected_unitary
    np.testing.assert_allclose(cirq.unitary(controlled), expected_controlled, rtol=0, atol=1e-12)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    expected_rho = expected_controlled @ rho @ expected_controlled.conj().T
    actual_rho = sum((k @ rho @ k.conj().T for k in cirq.kraus(controlled)), np.zeros((4, 4), dtype=complex))
    np.testing.assert_allclose(actual_rho, expected_rho, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual_rho), 1, rtol=0, atol=1e-12)
    for observable in (np.kron(_I, _Y), np.kron(_Y, _I), np.kron(_X, _Y), np.kron(_Y, _Y)):
        np.testing.assert_allclose(np.trace(observable @ actual_rho), np.trace(observable @ expected_rho), rtol=0, atol=1e-12)

def test_qsc_r1_gate_application_rejects_wrong_qubit_count_and_dimension_s2_20():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.23)
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        gate.on()
    with pytest.raises(ValueError):
        gate.on(q0, q1)
    with pytest.raises(ValueError):
        gate.on(cirq.LineQid(0, dimension=3))

# === Segment 3 ===
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_PAULIS = (_I, _X, _Y, _Z)

def _qsc_r1_reference_unitary_s3(x, z, a):
    """Independent oracle using X spectral projectors and diagonal Z powers."""
    x_power = (_I + _X) / 2 + np.exp(1j * np.pi * x) * (_I - _X) / 2
    before = np.diag([1, np.exp(-1j * np.pi * a)])
    after = np.diag([1, np.exp(1j * np.pi * (a + z))])
    return after @ x_power @ before

def _qsc_r1_pauli_transfer_s3(unitary):
    return np.array([[np.real(np.trace(unitary.conj().T @ p @ unitary @ q)) / 2 for q in _PAULIS[1:]] for p in _PAULIS[1:]])

def _qsc_r1_assert_same_rotation_s3(actual, expected):
    """Compare rotations without fixing their global phase."""
    np.testing.assert_allclose(actual.conj().T @ actual, _I, rtol=0, atol=1e-12)
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_qsc_r1_pauli_transfer_s3(actual), _qsc_r1_pauli_transfer_s3(expected), rtol=0, atol=1e-12)

def test_qsc_r1_parameter_resolution_and_symbolic_inverse_s3_1():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x + sympy.Rational(1, 8), z_exponent=2 * z, axis_phase_exponent=a - sympy.Rational(1, 4))
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    assert cirq.pauli_expansion(gate, default=None) is None
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    partial = cirq.resolve_parameters(gate, {'x': 0.25})
    assert cirq.is_parameterized(partial)
    assert cirq.parameter_names(partial) == {'z', 'a'}
    assert partial.x_exponent == 0.375
    assert sympy.simplify(partial.z_exponent - 2 * z).equals(0)
    assert sympy.simplify(partial.axis_phase_exponent - (a - sympy.Rational(1, 4))).equals(0)
    values = {'x': 0.25, 'z': -0.0625, 'a': 0.875}
    resolved = cirq.resolve_parameters(gate, values)
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    assert cirq.has_unitary(resolved)
    assert (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent) == (0.375, -0.125, 0.625)
    expected = _qsc_r1_reference_unitary_s3(0.375, -0.125, 0.625)
    np.testing.assert_allclose(cirq.unitary(resolved), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.resolve_parameters(partial, values)), expected, rtol=0, atol=1e-12)
    resolved_inverse = cirq.resolve_parameters(cirq.inverse(gate), values)
    np.testing.assert_allclose(cirq.unitary(resolved_inverse), expected.conj().T, rtol=0, atol=1e-12)
    q = cirq.LineQubit(0)
    operations = list(cirq.decompose_once(gate.on(q)))
    assert operations == [cirq.Z(q) ** (-gate.axis_phase_exponent), cirq.X(q) ** gate.x_exponent, cirq.Z(q) ** (gate.axis_phase_exponent + gate.z_exponent)]
    resolved_circuit = cirq.resolve_parameters(cirq.Circuit(operations), values)
    _qsc_r1_assert_same_rotation_s3(cirq.unitary(resolved_circuit), expected)

@pytest.mark.parametrize('parameters,expected_parameters', [((-0.5, 2.5, -1.5), (0.5, 0.5, 1.5)), ((1.5, -0.5, 0.5), (0.5, 1.5, 1.5)), ((2.0, -0.5, 0.375), (0.0, 1.5, 0.0)), ((1.0, 0.5, 0.25), (1.0, 0.0, 0.5)), ((-1.0, 0.5, 0.25), (1.0, 0.0, 1.5))])
def test_qsc_r1_canonical_clifford_reduces_periods_signs_and_absorbs_z_s3_2(parameters, expected_parameters):
    x, z, a = parameters
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected = _qsc_r1_reference_unitary_s3(x, z, a)
    _qsc_r1_assert_same_rotation_s3(cirq.unitary(gate), expected)
    recognized = cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    if parameters == (2.0, -0.5, 0.375):
        _qsc_r1_assert_same_rotation_s3(cirq.unitary(gate), _qsc_r1_reference_unitary_s3(*expected_parameters))
        if canonical is None:
            assert not recognized
            reduced = PhasedXZGate(x_exponent=0.0, z_exponent=z, axis_phase_exponent=0.0)
            _qsc_r1_assert_same_rotation_s3(cirq.unitary(reduced), expected)
            assert cirq.has_stabilizer_effect(reduced)
            canonical = reduced.canonical_clifford()
    else:
        assert recognized
    assert canonical is not None
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == expected_parameters
    _qsc_r1_assert_same_rotation_s3(cirq.unitary(canonical), expected)

@pytest.mark.parametrize('x,z,a', [(0.5, 0.5, 0.125), (0.375, -0.125, 0.625), (-0.625, 0.375, -0.25)])
def test_qsc_r1_pauli_expansion_reads_all_keys_with_exact_phase_semantics_s3_3(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    coefficient_i = expansion['I']
    coefficient_x = expansion['X']
    coefficient_y = expansion['Y']
    coefficient_z = expansion['Z']
    half_x = np.pi * x / 2
    half_z = np.pi * z / 2
    axis_angle = np.pi * a + half_z
    phase = np.exp(1j * (half_x + half_z))
    np.testing.assert_allclose(coefficient_i, phase * np.cos(half_x) * np.cos(half_z), rtol=0, atol=1e-12)
    np.testing.assert_allclose(coefficient_x, -1j * phase * np.sin(half_x) * np.cos(axis_angle), rtol=0, atol=1e-12)
    np.testing.assert_allclose(coefficient_y, -1j * phase * np.sin(half_x) * np.sin(axis_angle), rtol=0, atol=1e-12)
    np.testing.assert_allclose(coefficient_z, -1j * phase * np.cos(half_x) * np.sin(half_z), rtol=0, atol=1e-12)
    coefficients = np.array([coefficient_i, coefficient_x, coefficient_y, coefficient_z], dtype=complex)
    assert np.all(np.abs(coefficients) > 0.01)
    expected = _qsc_r1_reference_unitary_s3(x, z, a)
    np.testing.assert_allclose(coefficients, [np.trace(pauli.conj().T @ expected) / 2 for pauli in _PAULIS], rtol=0, atol=1e-12)
    reconstructed = coefficient_i * _I + coefficient_x * _X + coefficient_y * _Y + coefficient_z * _Z
    np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reconstructed, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.sum(np.abs(coefficients) ** 2), 1.0, rtol=0, atol=1e-12)

# === Segment 4 ===
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate
_QSC_R2_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _qsc_r2_reference_unitary(*, x_exponent, z_exponent, axis_phase_exponent):
    """Independent reference using X's spectral projectors and diagonal Z powers."""
    identity = _QSC_R2_PAULIS['I']
    x_matrix = _QSC_R2_PAULIS['X']
    x_power = (identity + x_matrix) / 2 + np.exp(1j * np.pi * x_exponent) * (identity - x_matrix) / 2
    before = np.diag([1, np.exp(-1j * np.pi * axis_phase_exponent)])
    after = np.diag([1, np.exp(1j * np.pi * (axis_phase_exponent + z_exponent))])
    return after @ x_power @ before

@pytest.mark.parametrize('x,z,a', [(0.37, 0.73, -0.19), (-0.61, 0.27, 0.33), (1.43, -0.58, 0.21), (2.37, -1.27, 2.81), (0.5, 0.37, 0.21), (-0.5, -0.63, 0.27), (1.5, 0.41, -0.13)])
def test_qsc_r2_pauli_expansion_every_key_against_spectral_reference_s4_1(x, z, a):
    parameters = dict(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    gate = PhasedXZGate(**parameters)
    reference = _qsc_r2_reference_unitary(**parameters)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    basis = [_QSC_R2_PAULIS[key] for key in 'IXYZ']
    expected_coefficients = np.array([np.trace(pauli.conj().T @ reference) / 2 for pauli in basis])
    assert set(expansion.keys()) == set('IXYZ')
    assert np.min(np.abs(expected_coefficients)) > 0.001
    np.testing.assert_allclose(coefficients, expected_coefficients, rtol=1e-12, atol=1e-12)
    reconstructed = sum((coefficient * pauli for coefficient, pauli in zip(coefficients, basis)))
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed.conj().T @ reconstructed, np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(coefficients, coefficients), 1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(reconstructed), np.exp(1j * np.pi * (x + z)), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('x,z,a,expected_coefficients', [(0.0, 0.0, 0.37, (1, 0, 0, 0)), (1.0, 0.0, 0.0, (0, 1, 0, 0)), (1.0, 0.0, 0.5, (0, 0, 1, 0)), (0.0, 1.0, -0.29, (0, 0, 0, 1)), (1.0, 0.0, 1.0, (0, -1, 0, 0)), (1.0, 1.0, 0.0, (0, 0, 1j, 0)), (1.0, 1.0, 0.5, (0, -1j, 0, 0)), (0.5, 0.0, 0.0, (0.5 + 0.5j, 0.5 - 0.5j, 0, 0)), (0.0, 0.5, 0.73, (0.5 + 0.5j, 0, 0, 0.5 - 0.5j))])
def test_qsc_r2_pauli_expansion_exact_boundaries_and_global_phases_s4_2(x, z, a, expected_coefficients):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']], dtype=complex)
    np.testing.assert_allclose(coefficients, expected_coefficients, rtol=1e-12, atol=1e-12)
    expected_matrix = sum((coefficient * _QSC_R2_PAULIS[key] for key, coefficient in zip('IXYZ', expected_coefficients)))
    reconstructed = sum((coefficient * _QSC_R2_PAULIS[key] for key, coefficient in zip('IXYZ', coefficients)))
    np.testing.assert_allclose(reconstructed, expected_matrix, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), expected_matrix, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('turns', [0.137, -0.283, 0.25])
def test_qsc_r2_pauli_expansion_adjoint_and_phase_covariance_s4_3(turns):
    parameters = dict(x_exponent=-0.61, z_exponent=0.27, axis_phase_exponent=0.33)
    gate = PhasedXZGate(**parameters)
    reference = _qsc_r2_reference_unitary(**parameters)
    expansion = cirq.pauli_expansion(gate)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']])
    inverse = cirq.inverse(gate)
    inverse_expansion = cirq.pauli_expansion(inverse)
    inverse_coefficients = np.array([inverse_expansion['I'], inverse_expansion['X'], inverse_expansion['Y'], inverse_expansion['Z']])
    np.testing.assert_allclose(inverse_coefficients, coefficients.conj(), rtol=1e-12, atol=1e-12)
    inverse_unitary = cirq.unitary(inverse)
    np.testing.assert_allclose(inverse_unitary, reference.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inverse_unitary @ cirq.unitary(gate), np.eye(2), rtol=1e-12, atol=1e-12)
    shifted = cirq.phase_by(gate, turns, 0)
    shifted_expansion = cirq.pauli_expansion(shifted)
    shifted_coefficients = np.array([shifted_expansion['I'], shifted_expansion['X'], shifted_expansion['Y'], shifted_expansion['Z']])
    angle = 2 * np.pi * turns
    c, s = (np.cos(angle), np.sin(angle))
    expected_shifted_coefficients = np.array([coefficients[0], c * coefficients[1] - s * coefficients[2], s * coefficients[1] + c * coefficients[2], coefficients[3]])
    np.testing.assert_allclose(shifted_coefficients, expected_shifted_coefficients, rtol=1e-12, atol=1e-12)
    diagonal_phase = np.diag([1, np.exp(1j * angle)])
    np.testing.assert_allclose(cirq.unitary(shifted), diagonal_phase @ reference @ diagonal_phase.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r2_decomposition_matches_reference_and_heisenberg_action_s4_4():
    parameters = dict(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.19)
    gate = PhasedXZGate(**parameters)
    reference = _qsc_r2_reference_unitary(**parameters)
    qubit = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.decompose_once(gate.on(qubit)))
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1, rtol=1e-12, atol=1e-12)
    for output_key in 'XYZ':
        for input_key in 'XYZ':
            p = _QSC_R2_PAULIS[output_key]
            q = _QSC_R2_PAULIS[input_key]
            actual_transfer = np.trace(actual.conj().T @ p @ actual @ q).real / 2
            expected_transfer = np.trace(reference.conj().T @ p @ reference @ q).real / 2
            np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_phase_is_preserved_under_coherent_control_s4_5():
    parameters = dict(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.19)
    gate = PhasedXZGate(**parameters)
    reference = _qsc_r2_reference_unitary(**parameters)
    expansion = cirq.pauli_expansion(gate)
    reconstructed = expansion['I'] * _QSC_R2_PAULIS['I'] + expansion['X'] * _QSC_R2_PAULIS['X'] + expansion['Y'] * _QSC_R2_PAULIS['Y'] + expansion['Z'] * _QSC_R2_PAULIS['Z']
    p0 = np.diag([1, 0])
    p1 = np.diag([0, 1])
    expected_controlled = np.kron(p0, np.eye(2)) + np.kron(p1, reference)
    reconstructed_controlled = np.kron(p0, np.eye(2)) + np.kron(p1, reconstructed)
    actual_controlled = cirq.unitary(gate.controlled())
    np.testing.assert_allclose(reconstructed_controlled, expected_controlled, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual_controlled, expected_controlled, rtol=1e-12, atol=1e-12)
    control = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    target = np.array([np.sqrt(0.3), np.sqrt(0.7) * np.exp(-1j * np.pi / 5)])
    state = np.kron(control, target)
    actual_state = actual_controlled @ state
    expected_state = expected_controlled @ state
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual_state, actual_state), 1, rtol=1e-12, atol=1e-12)
    for left, right in [('X', 'I'), ('Y', 'I'), ('I', 'Y'), ('X', 'Y')]:
        observable = np.kron(_QSC_R2_PAULIS[left], _QSC_R2_PAULIS[right])
        np.testing.assert_allclose(np.vdot(actual_state, observable @ actual_state), np.vdot(expected_state, observable @ expected_state), rtol=1e-12, atol=1e-12)

def test_qsc_r2_from_matrix_pauli_reconstruction_preserves_physical_action_s4_6():
    rng = np.random.default_rng(42)
    for _ in range(3):
        matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(matrix)
        diagonal = np.diag(r)
        reference = q * (diagonal / np.abs(diagonal))
        gate = PhasedXZGate.from_matrix(reference)
        expansion = cirq.pauli_expansion(gate)
        reconstructed = expansion['I'] * _QSC_R2_PAULIS['I'] + expansion['X'] * _QSC_R2_PAULIS['X'] + expansion['Y'] * _QSC_R2_PAULIS['Y'] + expansion['Z'] * _QSC_R2_PAULIS['Z']
        np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ reconstructed)) / 2, 1, rtol=1e-12, atol=1e-12)
        for output_key in 'XYZ':
            for input_key in 'XYZ':
                p = _QSC_R2_PAULIS[output_key]
                q = _QSC_R2_PAULIS[input_key]
                actual_transfer = np.trace(reconstructed.conj().T @ p @ reconstructed @ q).real / 2
                expected_transfer = np.trace(reference.conj().T @ p @ reference @ q).real / 2
                np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_r2_parameterized_expansion_resolution_and_complex_rejection_s4_7(field):
    parameters = dict(x_exponent=0.37, z_exponent=-0.29, axis_phase_exponent=0.23)
    parameters[field] = sympy.Symbol('t')
    gate = PhasedXZGate(**parameters)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'t'}
    assert not cirq.has_unitary(gate)
    sentinel = object()
    assert cirq.pauli_expansion(gate, default=sentinel) is sentinel
    with pytest.raises(TypeError):
        cirq.pauli_expansion(gate)
    resolved = cirq.resolve_parameters(gate, {'t': 0.41})
    expected_parameters = dict(parameters)
    expected_parameters[field] = 0.41
    reference = _qsc_r2_reference_unitary(**expected_parameters)
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    for name, expected in expected_parameters.items():
        assert getattr(resolved, name) == pytest.approx(expected)
    np.testing.assert_allclose(cirq.unitary(resolved), reference, rtol=1e-12, atol=1e-12)
    expansion = cirq.pauli_expansion(resolved)
    coefficients = np.array([expansion['I'], expansion['X'], expansion['Y'], expansion['Z']])
    expected_coefficients = np.array([np.trace(_QSC_R2_PAULIS[key].conj().T @ reference) / 2 for key in 'IXYZ'])
    np.testing.assert_allclose(coefficients, expected_coefficients, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        cirq.resolve_parameters(gate, {'t': 0.41 + 0.17j})

# === Segment 5 ===
import cirq
import numpy as np
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

@pytest.mark.parametrize(('x', 'z', 'a'), [(0.375, -0.625, 0.21875), (-0.6875, 0.3125, -0.40625), (1.3125, -0.4375, 0.15625), (2.375, -1.6875, 2.15625)])
def test_qsc_r2_close_pauli_expansion_all_keys_exact_operator_s5_1(x, z, a):
    paulis = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=np.complex128)
    identity, px, py, pz = paulis
    x_power = (identity + px) / 2 + np.exp(1j * np.pi * x) * (identity - px) / 2
    reference = np.diag([1.0, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1.0, np.exp(-1j * np.pi * a)])
    expected = np.array([np.trace(p.conj().T @ reference) / 2 for p in paulis])
    assert np.min(np.abs(expected.real)) > 0.001
    assert np.min(np.abs(expected.imag)) > 0.001
    assert np.linalg.norm(reference - reference.conj().T) > 0.1
    assert np.linalg.norm(reference @ reference - identity) > 0.1
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    c_i = expansion['I']
    c_x = expansion['X']
    c_y = expansion['Y']
    c_z = expansion['Z']
    np.testing.assert_allclose(c_i, expected[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_x, expected[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_y, expected[2], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_z, expected[3], rtol=1e-12, atol=1e-12)
    reconstructed = c_i * identity + c_x * px + c_y * py + c_z * pz
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed.conj().T @ reconstructed, identity, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(reconstructed), np.exp(1j * np.pi * (x + z)), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('phase_turns', [3 / 16, -5 / 32])
def test_qsc_r2_close_pauli_expansion_keys_under_nontrivial_phase_by_s5_2(phase_turns):
    paulis = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=np.complex128)
    identity, px, _, _ = paulis
    x, z, a = (0.375, -0.625, 0.21875)
    x_power = (identity + px) / 2 + np.exp(1j * np.pi * x) * (identity - px) / 2
    reference = np.diag([1.0, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1.0, np.exp(-1j * np.pi * a)])
    angle = 2 * np.pi * phase_turns
    phase_matrix = np.diag([1.0, np.exp(1j * angle)])
    shifted_reference = phase_matrix @ reference @ phase_matrix.conj().T
    expected = np.array([np.trace(p.conj().T @ reference) / 2 for p in paulis])
    shifted_expected = np.array([np.trace(p.conj().T @ shifted_reference) / 2 for p in paulis])
    assert np.min(np.abs(shifted_expected.real)) > 0.001
    assert np.min(np.abs(shifted_expected.imag)) > 0.001
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    original = cirq.pauli_expansion(gate)
    shifted = cirq.pauli_expansion(cirq.phase_by(gate, phase_turns, 0))
    original_values = np.array([original['I'], original['X'], original['Y'], original['Z']], dtype=np.complex128)
    shifted_values = np.array([shifted['I'], shifted['X'], shifted['Y'], shifted['Z']], dtype=np.complex128)
    np.testing.assert_allclose(original_values, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(shifted_values, shifted_expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(shifted_values[[0, 3]], original_values[[0, 3]], rtol=1e-12, atol=1e-12)
    xy_rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    np.testing.assert_allclose(shifted_values[1:3], xy_rotation @ original_values[1:3], rtol=1e-12, atol=1e-12)
    assert abs(shifted_values[1] - original_values[1]) > 0.1
    assert abs(shifted_values[2] - original_values[2]) > 0.1
    reconstructed = np.einsum('k,kij->ij', shifted_values, paulis)
    np.testing.assert_allclose(reconstructed, shifted_reference, rtol=1e-12, atol=1e-12)
