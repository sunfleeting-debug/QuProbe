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
import itertools
import json
import re
from fractions import Fraction
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

@pytest.mark.parametrize('x', [0.371, -0.613, 2.417, -2.283, 0.5, 1.5, -0.5, -1.5, 2.5])
def test_qsc_noobs_r1_unitary_matches_spectral_power_reference_s2_1(x):
    z, a = (-0.283, 0.197)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]], dtype=complex) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (z + a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    actual = cirq.unitary(gate)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.parameter_names(gate) == set()
    assert not cirq.is_parameterized(gate)
    assert cirq.has_unitary(gate)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (x, z, a)
    assert np.linalg.norm(expected.imag) > 0.1
    assert np.linalg.norm(expected - expected.T) > 0.1
    assert np.linalg.norm(expected - expected.conj().T) > 0.1
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(actual), np.exp(1j * np.pi * (x + z)), atol=1e-12)

@pytest.mark.parametrize('axis', [0, 1])
def test_qsc_noobs_r1_action_on_asymmetric_entangled_state_and_mixed_state_s2_2(axis):
    x, z, a = (0.371, -0.283, 0.197)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    u = np.diag([1, np.exp(1j * np.pi * (z + a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    full_u = np.kron(u, np.eye(2)) if axis == 0 else np.kron(np.eye(2), u)
    psi = np.array([0.31, 0.47 * np.exp(0.29j), 0.61 * np.exp(1.13j), 0.52 * np.exp(-0.79j)])
    psi /= np.linalg.norm(psi)
    assert abs(np.linalg.det(psi.reshape(2, 2))) > 0.05
    tensor = psi.reshape(2, 2).copy()
    actual = cirq.apply_unitary(gate, cirq.ApplyUnitaryArgs(target_tensor=tensor, available_buffer=np.empty_like(tensor), axes=(axis,))).reshape(4)
    expected = full_u @ psi
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.vdot(actual, actual), 1, atol=1e-12)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    expected_rho = full_u @ rho @ full_u.conj().T
    qubits = cirq.LineQubit.range(2)
    result = cirq.DensityMatrixSimulator(dtype=np.complex128).simulate(cirq.Circuit(gate(qubits[axis])), initial_state=rho, qubit_order=qubits)
    actual_rho = result.final_density_matrix
    np.testing.assert_allclose(actual_rho, expected_rho, atol=1e-12, rtol=1e-12)
    y = np.array([[0, -1j], [1j, 0]])
    yz = np.kron(y, np.diag([1, -1]))
    np.testing.assert_allclose(np.trace(actual_rho @ yz), np.trace(expected_rho @ yz), atol=1e-12)
    np.testing.assert_allclose(np.trace(actual_rho), 1, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.37, 0.73, 0.19), (-0.61, 0.27, -0.31)])
def test_qsc_noobs_r1_inverse_is_adjoint_not_transpose_or_conjugate_s2_3(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    inverse = cirq.inverse(gate)
    assert gate ** 1 is gate
    np.testing.assert_allclose([inverse.x_exponent, inverse.z_exponent, inverse.axis_phase_exponent], [-x, -z, z + a], atol=1e-15)
    assert np.linalg.norm(expected.conj().T - expected) > 0.1
    assert np.linalg.norm(expected.conj().T - expected.T) > 0.1
    assert np.linalg.norm(expected.conj().T - expected.conj()) > 0.1
    np.testing.assert_allclose(cirq.unitary(inverse), expected.conj().T, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse) @ cirq.unitary(gate), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse ** (-1)), expected, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    np.testing.assert_allclose(cirq.unitary(inverse) @ (expected @ psi), psi, atol=1e-12)

@pytest.mark.parametrize('exponent', [0, 0.5, 2, -2, sympy.Symbol('t')])
def test_qsc_noobs_r1_unsupported_powers_preserve_notimplemented_contract_s2_4(exponent):
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate.__pow__(exponent) is NotImplemented
    with pytest.raises(TypeError):
        _ = gate ** exponent

@pytest.mark.parametrize('turns', [0.137, -0.293])
def test_qsc_noobs_r1_phase_by_is_complex_z_conjugation_s2_5(turns):
    x, z, a = (0.37, -0.281, 0.173)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    shifted = cirq.phase_by(gate, turns, 0)
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    original = np.diag([1, np.exp(1j * np.pi * (z + a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    basis_change = np.diag([1, np.exp(2j * np.pi * turns)])
    expected = basis_change @ original @ basis_change.conj().T
    assert shifted.x_exponent == x
    assert shifted.z_exponent == z
    assert shifted.axis_phase_exponent == a + 2 * turns
    assert gate.axis_phase_exponent == a
    assert np.linalg.norm(expected - original) > 0.1
    np.testing.assert_allclose(cirq.unitary(shifted), expected, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.phase_by(shifted, -turns, 0)), original, atol=1e-12)
    with pytest.raises(AssertionError):
        gate._phase_by_(turns, 1)

def test_qsc_noobs_r1_with_z_exponent_and_operation_arity_contracts_s2_6():
    x, z, a = (-0.613, 0.731, -0.289)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    new_z = -0.4375
    changed = gate.with_z_exponent(new_z)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (x, z, a)
    assert (changed.x_exponent, changed.z_exponent, changed.axis_phase_exponent) == (x, new_z, a)
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (new_z + a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    np.testing.assert_allclose(cirq.unitary(changed), expected, atol=1e-12)
    assert np.linalg.norm(cirq.unitary(changed) - cirq.unitary(gate)) > 0.1
    t = sympy.Symbol('t')
    symbolic = gate.with_z_exponent(t + sympy.Rational(1, 8))
    assert cirq.parameter_names(symbolic) == {'t'}
    resolved = cirq.resolve_parameters(symbolic, {'t': -0.5625})
    np.testing.assert_allclose(cirq.unitary(resolved), expected, atol=1e-12)
    q0, q1 = cirq.LineQubit.range(2)
    np.testing.assert_allclose(cirq.unitary(changed(q0)), expected, atol=1e-12)
    for qubits in [(), (q0, q1), (cirq.LineQid(0, dimension=3),)]:
        with pytest.raises(ValueError):
            gate.on(*qubits)

@pytest.mark.parametrize('z0,y,z1', [(0.37, 0.73, -0.29), (-0.61, -0.43, 0.82), (1.27, 1.5, -0.18)])
def test_qsc_noobs_r1_zyz_constructors_respect_rotation_order_s2_7(z0, y, z1):
    gates = [PhasedXZGate.from_zyz_exponents(z0, y, z1), PhasedXZGate.from_zyz_angles(np.pi * z0, np.pi * y, np.pi * z1)]
    rz0 = np.diag(np.exp(np.array([-0.5j, 0.5j]) * np.pi * z0))
    rz1 = np.diag(np.exp(np.array([-0.5j, 0.5j]) * np.pi * z1))
    c, s = (np.cos(np.pi * y / 2), np.sin(np.pi * y / 2))
    expected = rz1 @ np.array([[c, -s], [s, c]]) @ rz0
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    for gate in gates:
        np.testing.assert_allclose([gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent], [y, z0 + z1, 0.5 - z0], atol=1e-14)
        actual = cirq.unitary(gate)
        np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, atol=1e-12)
        for pauli in paulis:
            np.testing.assert_allclose(actual.conj().T @ pauli @ actual, expected.conj().T @ pauli @ expected, atol=1e-12)

@pytest.mark.parametrize('seed', [42, 123, 917])
def test_qsc_noobs_r1_from_matrix_preserves_phase_rich_unitary_action_s2_8(seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(matrix)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    assert np.linalg.norm(unitary.imag) > 0.001
    assert np.linalg.norm(unitary - unitary.T) > 0.001
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.001
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    for expected in [unitary, np.exp(0.43j) * unitary, unitary.conj().T, unitary.conj(), unitary.T]:
        gate = PhasedXZGate.from_matrix(expected)
        actual = cirq.unitary(gate)
        assert 0 <= gate.x_exponent <= 1
        assert -1 < gate.z_exponent <= 1
        assert -1 < gate.axis_phase_exponent <= 1
        np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, atol=1e-12)
        for pauli in paulis:
            np.testing.assert_allclose(actual.conj().T @ pauli @ actual, expected.conj().T @ pauli @ expected, atol=1e-12)
        actual_state, expected_state = (actual @ psi, expected @ psi)
        np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), atol=1e-12)
        np.testing.assert_allclose(np.vdot(actual_state, paulis[1] @ actual_state), np.vdot(expected_state, paulis[1] @ expected_state), atol=1e-12)

@pytest.mark.parametrize('symbolic', [False, True])
def test_qsc_noobs_r1_decomposition_has_correct_time_order_and_pauli_transfer_s2_9(symbolic):
    q = cirq.LineQubit(0)
    values = (0.375, -0.625, 0.1875)
    x, z, a = sympy.symbols('x z a') if symbolic else values
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    operations = cirq.decompose_once(gate(q))
    assert operations == [cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z)]
    circuit = cirq.Circuit(operations)
    if symbolic:
        assert cirq.parameter_names(circuit) == {'x', 'z', 'a'}
        circuit = cirq.resolve_parameters(circuit, dict(zip(('x', 'z', 'a'), values)))
    x, z, a = values
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    actual = cirq.unitary(circuit)
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1, atol=1e-12)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    for p, q_matrix in itertools.product(paulis, repeat=2):
        np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ q_matrix).real / 2, np.trace(expected.conj().T @ p @ expected @ q_matrix).real / 2, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.371, -0.283, 0.197), (-0.613, 0.731, -0.289), (0.5, 0.31, 0.23)])
def test_qsc_noobs_r1_pauli_expansion_has_correct_complex_coefficients_s2_10(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    phase = np.exp(1j * np.pi * x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (a + z))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
    paulis = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == set(paulis)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for label, pauli in paulis.items():
        coefficient = np.trace(pauli.conj().T @ expected) / 2
        assert abs(coefficient) > 0.001
        np.testing.assert_allclose(expansion[label], coefficient, atol=1e-12)
        reconstructed += expansion[label] * pauli
    assert abs(expansion['Y'].real) > 0.001
    assert abs(expansion['Y'].imag) > 0.001
    np.testing.assert_allclose(reconstructed, expected, atol=1e-12)

@pytest.mark.parametrize('original,expected', [((-0.375, -0.625, 0.2), (0.375, -0.625, -0.8)), ((2.375, 2.625, -2.3), (0.375, 0.625, -0.3)), ((1.625, -2.375, 0.1875), (0.375, -0.375, -0.8125)), ((-2.375, -3.125, 2.125), (0.375, 0.875, -0.875)), ((0.0, -0.375, 0.739), (0.0, -0.375, 0.0)), ((2.0, 1.375, -0.7), (0.0, -0.625, 0.0)), ((1.0, 0.625, -0.25), (1.0, 0.0, 0.0625)), ((1.0, -0.75, 0.625), (1.0, 0.0, 0.25)), ((-1.0, 0.5, 0.125), (1.0, 0.0, -0.625)), ((3.0, 0.0, -1.0), (1.0, 0.0, 1.0)), ((0.375, -1.0, -1.0), (0.375, 1.0, 1.0))])
def test_qsc_noobs_r1_numeric_canonicalization_preserves_physics_s2_11(original, expected):
    x, z, a = original
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    actual_parameters = (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent)
    np.testing.assert_allclose(actual_parameters, expected, atol=1e-14)
    expected_mod_2 = (expected[0], expected[1] % 2, expected[2] % 2)
    np.testing.assert_allclose(_canonical_xza_mod_2(*original), expected_mod_2, atol=1e-14)
    np.testing.assert_allclose(_canonical_xza_mod_2(*expected_mod_2), expected_mod_2, atol=1e-14)
    assert canonical._canonical() == canonical
    assert gate == canonical
    assert hash(gate) == hash(canonical)
    before, after = (cirq.unitary(gate), cirq.unitary(canonical))
    np.testing.assert_allclose(abs(np.trace(before.conj().T @ after)) / 2, 1, atol=1e-12)
    for pauli in [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]:
        np.testing.assert_allclose(after.conj().T @ pauli @ after, before.conj().T @ pauli @ before, atol=1e-12)

def test_qsc_noobs_r1_equality_hashing_and_approximate_periodic_values_s2_12():
    base = PhasedXZGate(x_exponent=0.375, z_exponent=-0.625, axis_phase_exponent=0.1875)
    equivalents = [PhasedXZGate(x_exponent=2.375, z_exponent=-4.625, axis_phase_exponent=2.1875), PhasedXZGate(x_exponent=-0.375, z_exponent=-0.625, axis_phase_exponent=-0.8125)]
    y = np.array([[0, -1j], [1j, 0]])
    u = cirq.unitary(base)
    for equivalent in equivalents:
        assert equivalent == base
        assert hash(equivalent) == hash(base)
        v = cirq.unitary(equivalent)
        np.testing.assert_allclose(abs(np.trace(u.conj().T @ v)) / 2, 1, atol=1e-12)
        np.testing.assert_allclose(v.conj().T @ y @ v, u.conj().T @ y @ u, atol=1e-12)
    assert len({base, *equivalents}) == 1
    near = base.with_z_exponent(base.z_exponent + 2e-09)
    assert near != base
    assert cirq.approx_eq(base, near, atol=1e-08)
    assert not cirq.approx_eq(base, near, atol=1e-10)
    different = base.with_z_exponent(-0.5)
    assert different != base
    assert abs(np.trace(u.conj().T @ cirq.unitary(different))) / 2 < 0.99
    t = sympy.Symbol('t')
    symbolic = PhasedXZGate(x_exponent=t, z_exponent=-0.625, axis_phase_exponent=0.1875)
    same = PhasedXZGate(x_exponent=t, z_exponent=-0.625, axis_phase_exponent=0.1875)
    shifted = symbolic.with_z_exponent(1.375)
    assert symbolic == same
    assert hash(symbolic) == hash(same)
    assert symbolic != shifted
    assert len({symbolic, same, shifted}) == 2

def test_qsc_noobs_r1_recursive_and_single_step_resolution_are_distinct_s2_13():
    x, z, a, t = sympy.symbols('x z a t')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': t + sympy.Rational(1, 8), 't': 0.375, 'z': -0.25, 'a': 0.625})
    once = cirq.resolve_parameters_once(gate, resolver)
    assert once.x_exponent == t + sympy.Rational(1, 8)
    assert once.z_exponent == -0.25
    assert once.axis_phase_exponent == 0.625
    assert cirq.parameter_names(once) == {'t'}
    recursive = cirq.resolve_parameters(gate, resolver)
    twice = cirq.resolve_parameters_once(once, resolver)
    for resolved in [recursive, twice]:
        assert (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent) == (0.5, -0.25, 0.625)
        expected = np.diag([1, np.exp(1j * np.pi * 0.375)]) @ np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]]) @ np.diag([1, np.exp(-1j * np.pi * 0.625)])
        np.testing.assert_allclose(cirq.unitary(resolved), expected, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('bad_value', [0.3 + 0.2j, -0.25 - 0.375j])
def test_qsc_noobs_r1_parameter_resolution_rejects_complex_exponents_s2_14(field, bad_value):
    parameters = {'x_exponent': 0.375, 'z_exponent': -0.625, 'axis_phase_exponent': 0.1875}
    parameters[field] = sympy.Symbol('t')
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        cirq.resolve_parameters(gate, {'t': bad_value})

@pytest.mark.parametrize('values', [(1, np.int64(-1), Fraction(3, 8)), (Fraction(3, 8), Fraction(-5, 8), np.int64(1))])
def test_qsc_noobs_r1_real_number_resolution_normalizes_without_losing_phase_s2_15(values):
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = cirq.resolve_parameters(gate, dict(zip(('x', 'z', 'a'), values)))
    actual_values = (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent)
    assert all((type(value) is float for value in actual_values))
    assert actual_values == tuple((float(value) for value in values))
    numeric_x, numeric_z, numeric_a = map(float, values)
    phase = np.exp(1j * np.pi * numeric_x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (numeric_z + numeric_a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * numeric_a)])
    np.testing.assert_allclose(cirq.unitary(resolved), expected, atol=1e-12)

def test_qsc_noobs_r1_every_clifford_lookup_key_has_correct_unitary_and_action_s2_16():
    expected_keys = {(0.0, z / 2, 0.0) for z in range(4)} | {(0.5, z / 2, a / 2) for z in range(4) for a in range(4)} | {(1.0, 0.0, a / 4) for a in range(8)}
    keys = _clifford_as_phasedzx_params()
    assert keys == frozenset(expected_keys)
    assert len(keys) == 28
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    distinct_actions = set()
    for x, z, a in sorted(keys):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        phase = np.exp(1j * np.pi * x)
        x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
        expected = np.diag([1, np.exp(1j * np.pi * (z + a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * a)])
        actual = cirq.unitary(gate)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        transfer = np.array([[np.trace(actual.conj().T @ p @ actual @ q).real / 2 for q in paulis] for p in paulis])
        integer_transfer = np.rint(transfer).astype(int)
        np.testing.assert_allclose(transfer, integer_transfer, atol=1e-12)
        np.testing.assert_array_equal(np.abs(integer_transfer).sum(axis=0), [1, 1, 1])
        np.testing.assert_array_equal(np.abs(integer_transfer).sum(axis=1), [1, 1, 1])
        np.testing.assert_allclose(np.linalg.det(transfer), 1, atol=1e-12)
        distinct_actions.add(tuple(integer_transfer.ravel()))
        noisy_periodic = PhasedXZGate(x_exponent=x + 2 + 2e-09, z_exponent=z + 4 - 2e-09, axis_phase_exponent=a - 2 + 2e-09)
        assert cirq.has_stabilizer_effect(noisy_periodic)
        snapped = noisy_periodic.canonical_clifford()
        assert isinstance(snapped, PhasedXZGate)
        assert (snapped.x_exponent, snapped.z_exponent, snapped.axis_phase_exponent) == (x, z, a)
        np.testing.assert_allclose(cirq.unitary(snapped), expected, atol=1e-12)
        np.testing.assert_allclose(cirq.unitary(noisy_periodic), expected, rtol=0, atol=5e-08)
    assert len(distinct_actions) == 24

@pytest.mark.parametrize('x,z,a', [(0.500001, 0.5, 0.5), (0.5, 0.500001, 0.5), (0.5, 0.5, 0.500001), (0.37, 0.5, 0.5), (0.5, 0.25, 0.5), (0.5, 0.5, 0.25), (1.0, 0.125, 0.125)])
def test_qsc_noobs_r1_noncliffords_are_not_snapped_to_lookup_entries_s2_17(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    u = cirq.unitary(gate)
    transfer = np.array([[np.trace(u.conj().T @ p @ u @ q).real / 2 for q in paulis] for p in paulis])
    assert np.max(np.abs(transfer - np.rint(transfer))) > 1e-08
    np.testing.assert_allclose(transfer.T @ transfer, np.eye(3), atol=1e-12)

def test_qsc_noobs_r1_qasm_u3_angles_have_correct_complex_action_s2_18():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.3125, axis_phase_exponent=0.25)
    args = cirq.QasmArgs(version='2.0', precision=10, qubit_id_map={q: 'q[0]'})
    output = cirq.qasm(gate, args=args, qubits=(q,))
    match = re.fullmatch('\\s*u3\\(\\s*([^,]+),\\s*([^,]+),\\s*([^)]+)\\)\\s+q\\[0\\];\\s*', output)
    assert match is not None, output
    theta, phi, lam = [float(sympy.sympify(token, locals={'pi': sympy.pi})) for token in match.groups()]
    np.testing.assert_allclose([theta, phi, lam], np.pi * np.array([0.375, 0.0625, 0.25]), atol=1e-10)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    qasm_unitary = np.array([[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]])
    actual = cirq.unitary(gate)
    np.testing.assert_allclose(abs(np.trace(qasm_unitary.conj().T @ actual)) / 2, 1, atol=1e-10)
    for pauli in [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]:
        np.testing.assert_allclose(actual.conj().T @ pauli @ actual, qasm_unitary.conj().T @ pauli @ qasm_unitary, atol=1e-10)
    with pytest.raises(ValueError):
        cirq.qasm(gate, args=cirq.QasmArgs(version='9.9', qubit_id_map={q: 'q[0]'}), qubits=(q,))

@pytest.mark.parametrize('symbolic', [False, True])
def test_qsc_noobs_r1_repr_and_json_roundtrips_preserve_all_parameters_s2_19(symbolic):
    if symbolic:
        x, z, a = sympy.symbols('x z a')
        gate = PhasedXZGate(x_exponent=x + sympy.Rational(1, 7), z_exponent=z - sympy.Rational(1, 9), axis_phase_exponent=a + sympy.Rational(2, 11))
    else:
        gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.625, axis_phase_exponent=0.125)
    fields = {'x_exponent': gate.x_exponent, 'z_exponent': gate.z_exponent, 'axis_phase_exponent': gate.axis_phase_exponent}
    for field, expected in fields.items():
        assert gate._json_dict_()[field] == expected
    encoded = cirq.to_json(gate)
    payload = json.loads(encoded)
    assert payload['cirq_type'] == 'PhasedXZGate'
    assert set(fields).issubset(payload)
    if not symbolic:
        for field, expected in fields.items():
            assert payload[field] == expected
    restored_objects = [cirq.read_json(json_text=encoded), eval(repr(gate), {'cirq': cirq, 'sympy': sympy, 'np': np})]
    resolver = {'x': 0.375, 'z': -0.125, 'a': 0.625}
    reference = cirq.unitary(cirq.resolve_parameters(gate, resolver))
    for restored in restored_objects:
        assert restored == gate
        assert hash(restored) == hash(gate)
        assert cirq.parameter_names(restored) == cirq.parameter_names(gate)
        for field, expected in fields.items():
            assert getattr(restored, field) == expected
        np.testing.assert_allclose(cirq.unitary(cirq.resolve_parameters(restored, resolver)), reference, atol=1e-12)

def test_qsc_noobs_r1_string_and_diagram_display_preserve_parameter_order_s2_20():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.625, axis_phase_exponent=0.125)
    label = 'PhXZ(a=0.125,x=0.375,z=-0.625)'
    assert str(gate) == label
    info = cirq.circuit_diagram_info(gate)
    assert info.wire_symbols == (label,)
    assert info.exponent == 1
    assert repr(gate) == 'cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=0.375, z_exponent=-0.625)'

# === Segment 3 ===
import cirq
import numpy as np
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_noobs_r1_symbolic_canonicalization_respects_special_x_values_s3_1():
    x, z, a = sympy.symbols('x z a')
    cases = [((x, -2.375, 2.1875), (x, -0.375, 0.1875)), ((0, z, a), (0, z, 0)), ((1, z, a), (1, 0, a + z / 2)), ((-0.375, z, a), (0.375, z, a + 1)), ((1.625, z, a), (0.375, z, a + 1))]
    resolver = {'x': 0.375, 'z': -0.625, 'a': 0.1875}
    y = np.array([[0, -1j], [1j, 0]])
    for original, expected in cases:
        gate = PhasedXZGate(x_exponent=original[0], z_exponent=original[1], axis_phase_exponent=original[2])
        canonical = gate._canonical()
        actual = (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent)
        for value, reference in zip(actual, expected):
            difference = sympy.simplify(sympy.sympify(value) - sympy.sympify(reference))
            assert difference.free_symbols == set()
            np.testing.assert_allclose(float(difference), 0.0, rtol=0, atol=1e-14)
        before = cirq.unitary(cirq.resolve_parameters(gate, resolver))
        after = cirq.unitary(cirq.resolve_parameters(canonical, resolver))
        np.testing.assert_allclose(abs(np.trace(before.conj().T @ after)) / 2, 1, atol=1e-12)
        np.testing.assert_allclose(after.conj().T @ y @ after, before.conj().T @ y @ before, atol=1e-12)

def test_qsc_noobs_r1_symbolic_protocols_and_partial_parameter_resolution_s3_2():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x + sympy.Rational(1, 7), z_exponent=2 * z - sympy.Rational(1, 9), axis_phase_exponent=a - sympy.Rational(1, 11))
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert cirq.is_parameterized(gate)
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    assert gate._unitary_() is None
    assert gate._pauli_expansion_() is NotImplemented
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    partial = cirq.resolve_parameters(gate, {'x': 0.375})
    assert cirq.parameter_names(partial) == {'z', 'a'}
    np.testing.assert_allclose(partial.x_exponent, 0.375 + 1 / 7, atol=1e-14)
    for value, reference in ((partial.z_exponent, gate.z_exponent), (partial.axis_phase_exponent, gate.axis_phase_exponent)):
        difference = sympy.simplify(sympy.sympify(value) - sympy.sympify(reference))
        assert difference.free_symbols == set()
        np.testing.assert_allclose(float(difference), 0.0, rtol=0, atol=1e-14)
    resolver = {'x': 0.375, 'z': -0.125, 'a': 0.625}
    resolved = cirq.resolve_parameters(gate, resolver)
    staged = cirq.resolve_parameters(partial, resolver)
    expected_values = (0.375 + 1 / 7, -0.25 - 1 / 9, 0.625 - 1 / 11)
    np.testing.assert_allclose([resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent], expected_values, atol=1e-14)
    assert cirq.parameter_names(resolved) == set()
    assert not cirq.is_parameterized(resolved)
    assert cirq.has_unitary(resolved)
    numeric_x, numeric_z, numeric_a = expected_values
    phase = np.exp(1j * np.pi * numeric_x)
    x_power = np.array([[1 + phase, 1 - phase], [1 - phase, 1 + phase]]) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (numeric_z + numeric_a))]) @ x_power @ np.diag([1, np.exp(-1j * np.pi * numeric_a)])
    np.testing.assert_allclose(cirq.unitary(resolved), expected, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(staged), expected, atol=1e-12)
    inverse = gate ** (-1)
    assert sympy.simplify(inverse.x_exponent + gate.x_exponent) == 0
    assert sympy.simplify(inverse.z_exponent + gate.z_exponent) == 0
    assert sympy.simplify(inverse.axis_phase_exponent - gate.axis_phase_exponent - gate.z_exponent) == 0
    np.testing.assert_allclose(cirq.unitary(cirq.resolve_parameters(inverse, resolver)), expected.conj().T, atol=1e-12)

# === Segment 4 ===
import itertools
from fractions import Fraction
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.0, 0.73, 0.37), (2.0, -0.73, 0.19), (-2.0, 0.41, -0.27), (1.0, 0.0, 0.0), (1.0, 0.73, -0.19), (-1.0, -0.63, 0.27), (0.37, -0.73, 0.19), (-0.37, 0.63, -0.29), *[(x, 0.73, -0.19) for x in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)]])
def test_qsc_noobs_r2_unitary_and_pauli_expansion_against_spectral_formula_s4_1(x, z, a):
    identity = np.eye(2, dtype=complex)
    px = np.array([[0, 1], [1, 0]], dtype=complex)
    py = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pz = np.diag([1, -1]).astype(complex)
    paulis = {'I': identity, 'X': px, 'Y': py, 'Z': pz}
    xp = (identity + px) / 2 + np.exp(1j * np.pi * x) * (identity - px) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (z + a))]) @ xp @ np.diag([1, np.exp(-1j * np.pi * a)])
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    actual = cirq.unitary(gate)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)
    assert not cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == set()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, identity, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(actual), np.exp(1j * np.pi * (x + z)), rtol=1e-12, atol=1e-12)
    expansion = cirq.pauli_expansion(gate)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for name, pauli in paulis.items():
        coefficient = expansion.get(name, 0)
        expected_coefficient = np.trace(pauli.conj().T @ expected) / 2
        np.testing.assert_allclose(coefficient, expected_coefficient, rtol=1e-12, atol=1e-12)
        reconstructed += coefficient * pauli
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-12, atol=1e-12)
    for psi in (np.array([1, 1], dtype=complex) / np.sqrt(2), np.array([1, 1j], dtype=complex) / np.sqrt(2), np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)):
        out = actual @ psi
        ref = expected @ psi
        np.testing.assert_allclose(np.outer(out, out.conj()), np.outer(ref, ref.conj()), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.vdot(out, out), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.vdot(out, py @ out), np.vdot(ref, py @ ref), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.0, 0.73, 0.19), (0.37, -0.73, 0.19), (1.0, 0.5, -0.25), (-0.5, 0.37, -0.19)])
def test_qsc_noobs_r2_decomposition_and_inverse_s4_2(x, z, a):
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    operations = cirq.decompose_once(gate.on(q))
    assert operations == [cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z)]
    np.testing.assert_allclose([op.gate.exponent for op in operations], [-a, x, a + z], rtol=0, atol=1e-15)
    assert all((op.qubits == (q,) for op in operations))
    reference = cirq.unitary(gate)
    decomposed = cirq.unitary(cirq.Circuit(operations))
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ decomposed)) / 2, 1, rtol=0, atol=1e-12)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for p, r in itertools.product(paulis, repeat=2):
        np.testing.assert_allclose(np.trace(decomposed.conj().T @ p @ decomposed @ r).real / 2, np.trace(reference.conj().T @ p @ reference @ r).real / 2, rtol=0, atol=1e-12)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    np.testing.assert_allclose([inverse.x_exponent, inverse.z_exponent, inverse.axis_phase_exponent], [-x, -z, z + a], rtol=0, atol=1e-15)
    np.testing.assert_allclose(cirq.unitary(inverse), reference.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse) @ reference, np.eye(2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse ** (-1)), reference, rtol=1e-12, atol=1e-12)
    for unsupported in (0, 2, 0.5, -0.5):
        assert gate.__pow__(unsupported) is NotImplemented
        with pytest.raises(TypeError):
            _ = gate ** unsupported

def test_qsc_noobs_r2_from_matrix_generic_complex_and_singular_euler_cases_s4_3():
    rng = np.random.default_rng(42)
    references = [np.eye(2, dtype=complex), -np.eye(2, dtype=complex), np.diag(np.exp(1j * np.array([0.19, -0.73]))), np.array([[0, np.exp(0.37j)], [np.exp(-0.61j), 0]], dtype=complex)]
    for _ in range(3):
        ginibre = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(ginibre)
        phases = np.diag(r) / np.abs(np.diag(r))
        u = q * phases
        references.extend((u, np.exp(0.413j) * u, u.conj().T, u.conj()))
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = b @ b.conj().T
    rho /= np.trace(rho)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for reference in references:
        gate = PhasedXZGate.from_matrix(reference)
        actual = cirq.unitary(gate)
        assert 0 <= gate.x_exponent <= 1
        assert -1 < gate.z_exponent <= 1
        assert -1 < gate.axis_phase_exponent <= 1
        if gate.x_exponent == 0:
            assert gate.axis_phase_exponent == 0
        if gate.x_exponent == 1:
            assert gate.z_exponent == 0
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 2, 1, rtol=0, atol=1e-10)
        np.testing.assert_allclose(actual @ rho @ actual.conj().T, reference @ rho @ reference.conj().T, rtol=1e-10, atol=1e-10)
        for p, r in itertools.product(paulis, repeat=2):
            np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ r).real / 2, np.trace(reference.conj().T @ p @ reference @ r).real / 2, rtol=0, atol=1e-10)

@pytest.mark.parametrize('z0,y,z1', [(0.0, 0.0, 0.0), (0.37, 0.73, -0.19), (-0.63, -0.41, 0.29), (0.37, 0.0, -0.73), (-0.25, 1.0, 0.75), (2.25, -1.5, -2.75)])
def test_qsc_noobs_r2_zyz_factories_against_rotation_matrices_s4_4(z0, y, z1):
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    ry = np.array([[np.cos(np.pi * y / 2), -np.sin(np.pi * y / 2)], [np.sin(np.pi * y / 2), np.cos(np.pi * y / 2)]], dtype=complex)
    rz0 = np.diag(np.exp(1j * np.pi * z0 * np.array([-1, 1]) / 2))
    rz1 = np.diag(np.exp(1j * np.pi * z1 * np.array([-1, 1]) / 2))
    expected = np.exp(1j * np.pi * (z0 + y + z1) / 2) * (rz1 @ ry @ rz0)
    for gate in (from_exponents, from_angles):
        np.testing.assert_allclose([gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent], [y, z0 + z1, 0.5 - z0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cirq.unitary(gate), expected, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('raw,signed,mod_two', [((0, 0, 0), (0, 0, 0), (0, 0, 0)), ((0, -2.5, 0.375), (0, -0.5, 0), (0, 1.5, 0)), ((-0.375, 2.25, 0.125), (0.375, 0.25, -0.875), (0.375, 0.25, 1.125)), ((1.625, -2.25, -0.375), (0.375, -0.25, 0.625), (0.375, 1.75, 0.625)), ((-3.625, -3.25, 0.375), (0.375, 0.75, 0.375), (0.375, 0.75, 0.375)), ((1, -1.5, -0.125), (1, 0, -0.875), (1, 0, 1.125)), ((-1, 0.5, 0.125), (1, 0, -0.625), (1, 0, 1.375)), ((2, 3, -0.875), (0, 1, 0), (0, 1, 0)), ((-2, -3, 0.375), (0, 1, 0), (0, 1, 0)), ((0.5, -1, -1), (0.5, 1, 1), (0.5, 1, 1)), ((3, 2, 0.25), (1, 0, -0.75), (1, 0, 1.25))])
def test_qsc_noobs_r2_canonical_boundaries_and_physical_equivalence_s4_5(raw, signed, mod_two):
    x, z, a = raw
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == signed
    assert _canonical_xza_mod_2(*raw) == mod_two
    assert _canonical_xza_mod_2(*mod_two) == mod_two
    assert canonical._canonical() == canonical
    assert gate == canonical
    assert hash(gate) == hash(canonical)
    original_u = cirq.unitary(gate)
    canonical_u = cirq.unitary(canonical)
    np.testing.assert_allclose(abs(np.trace(original_u.conj().T @ canonical_u)) / 2, 1, rtol=0, atol=1e-12)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for p, q in itertools.product(paulis, repeat=2):
        np.testing.assert_allclose(np.trace(canonical_u.conj().T @ p @ canonical_u @ q).real / 2, np.trace(original_u.conj().T @ p @ original_u @ q).real / 2, rtol=0, atol=1e-12)

def test_qsc_noobs_r2_symbolic_canonicalization_preserves_resolved_channel_s4_6():
    x, z, a = sympy.symbols('x z a')
    cases = [((0, z, a), (0, z, 0)), ((1, z, a), (1, 0, a + z / 2)), ((-0.375, z, a), (0.375, z, a + 1)), ((x, -3.25, -1.25), (x, 0.75, 0.75))]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    py = np.array([[0, -1j], [1j, 0]], dtype=complex)
    resolver = {'x': 0.375, 'z': -0.625, 'a': 0.125}
    for raw, expected in cases:
        gate = PhasedXZGate(x_exponent=raw[0], z_exponent=raw[1], axis_phase_exponent=raw[2])
        canonical = gate._canonical()
        assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == expected
        u = cirq.unitary(cirq.resolve_parameters(gate, resolver))
        v = cirq.unitary(cirq.resolve_parameters(canonical, resolver))
        np.testing.assert_allclose(abs(np.trace(u.conj().T @ v)) / 2, 1, rtol=0, atol=1e-12)
        rho_u = u @ rho @ u.conj().T
        rho_v = v @ rho @ v.conj().T
        np.testing.assert_allclose(rho_v, rho_u, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.trace(py @ rho_v), np.trace(py @ rho_u), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_all_clifford_table_keys_and_all_24_physical_rotations_s4_7():
    expected_keys = {(0.0, z, 0.0) for z in (0.0, 0.5, 1.0, 1.5)} | {(0.5, z, a) for z, a in itertools.product((0.0, 0.5, 1.0, 1.5), repeat=2)} | {(1.0, 0.0, k / 4) for k in range(8)}
    table = _clifford_as_phasedzx_params()
    assert table == frozenset(expected_keys)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    observed_rotations = set()
    for x, z, a in sorted(table):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate
        u = cirq.unitary(gate)
        transfer = np.array([[np.trace(u.conj().T @ p @ u @ q).real / 2 for q in paulis] for p in paulis])
        integer_transfer = np.rint(transfer).astype(int)
        np.testing.assert_allclose(transfer, integer_transfer, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(integer_transfer @ integer_transfer.T, np.eye(3))
        np.testing.assert_allclose(np.linalg.det(integer_transfer), 1, rtol=0, atol=1e-12)
        observed_rotations.add(tuple(integer_transfer.ravel()))
        shifted = PhasedXZGate(x_exponent=-x - 4, z_exponent=z + 4, axis_phase_exponent=a + 1)
        assert cirq.has_stabilizer_effect(shifted)
        snapped = shifted.canonical_clifford()
        assert isinstance(snapped, PhasedXZGate)
        assert (snapped.x_exponent, snapped.z_exponent, snapped.axis_phase_exponent) == (x, z, a)
        np.testing.assert_allclose(cirq.unitary(snapped), u, rtol=0, atol=1e-12)
        shifted_u = cirq.unitary(shifted)
        np.testing.assert_allclose(abs(np.trace(u.conj().T @ shifted_u)) / 2, 1, rtol=0, atol=1e-12)
        shifted_transfer = np.array([[np.trace(shifted_u.conj().T @ p @ shifted_u @ q).real / 2 for q in paulis] for p in paulis])
        np.testing.assert_allclose(shifted_transfer, transfer, rtol=0, atol=1e-12)
    expected_rotations = set()
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = np.zeros((3, 3), dtype=int)
            rotation[np.arange(3), permutation] = signs
            if round(np.linalg.det(rotation)) == 1:
                expected_rotations.add(tuple(rotation.ravel()))
    assert len(expected_rotations) == 24
    assert observed_rotations == expected_rotations

def test_qsc_noobs_r2_clifford_classification_against_independent_pauli_action_s4_8():
    identity = np.eye(2, dtype=complex)
    px = np.array([[0, 1], [1, 0]], dtype=complex)
    py = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pz = np.diag([1, -1]).astype(complex)
    paulis = (px, py, pz)
    for x, z, a in itertools.product((0.0, 0.25, 0.5, 1.0), (0.0, 0.25, 0.5, 1.5), (0.0, 0.25, 0.5, 1.25)):
        xp = (identity + px) / 2 + np.exp(1j * np.pi * x) * (identity - px) / 2
        reference = np.diag([1, np.exp(1j * np.pi * (z + a))]) @ xp @ np.diag([1, np.exp(-1j * np.pi * a)])
        transfer = np.array([[np.trace(reference.conj().T @ p @ reference @ q).real / 2 for q in paulis] for p in paulis])
        rounded = np.rint(transfer)
        expected_clifford = bool(np.allclose(transfer, rounded, rtol=0, atol=1e-10) and np.array_equal(np.sum(np.abs(rounded), axis=0), np.ones(3)) and np.array_equal(np.sum(np.abs(rounded), axis=1), np.ones(3)) and (round(np.linalg.det(rounded)) == 1))
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert bool(cirq.has_stabilizer_effect(gate)) == expected_clifford
        snapped = gate.canonical_clifford()
        if not expected_clifford:
            assert snapped is None
        else:
            assert isinstance(snapped, PhasedXZGate)
            assert (snapped.x_exponent, snapped.z_exponent, snapped.axis_phase_exponent) == _canonical_xza_mod_2(x, z, a)
            v = cirq.unitary(snapped)
            np.testing.assert_allclose(abs(np.trace(reference.conj().T @ v)) / 2, 1, rtol=0, atol=1e-12)
            for p in paulis:
                np.testing.assert_allclose(v.conj().T @ p @ v, reference.conj().T @ p @ reference, rtol=0, atol=1e-12)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
@pytest.mark.parametrize('delta', [-2e-08, -5e-09, 5e-09, 2e-08])
def test_qsc_noobs_r2_clifford_snapping_tolerance_each_coordinate_s4_9(field, delta):
    parameters = dict(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    parameters[field] += delta
    gate = PhasedXZGate(**parameters)
    expected_acceptance = abs(delta) < 1e-08
    assert bool(cirq.has_stabilizer_effect(gate)) == expected_acceptance
    snapped = gate.canonical_clifford()
    if expected_acceptance:
        assert isinstance(snapped, PhasedXZGate)
        assert (snapped.x_exponent, snapped.z_exponent, snapped.axis_phase_exponent) == (0.5, 0.5, 0.5)
        exact = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
        np.testing.assert_allclose(cirq.unitary(snapped), cirq.unitary(exact), rtol=0, atol=1e-15)
        np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(snapped), rtol=0, atol=1e-07)
    else:
        assert snapped is None

def test_qsc_noobs_r2_parameter_protocols_recursive_resolution_and_symbolic_inverse_s4_10():
    x, z, a, u = sympy.symbols('x z a u')
    gate = PhasedXZGate(x_exponent=x + 2 * z, z_exponent=z - a, axis_phase_exponent=a / 2 + x)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert gate._value_equality_values_() == (x + 2 * z, z - a, a / 2 + x)
    assert not cirq.has_unitary(gate)
    assert gate._unitary_() is None
    assert cirq.unitary(gate, default=None) is None
    assert gate._pauli_expansion_() is NotImplemented
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    resolver = cirq.ParamResolver({'x': u, 'u': 0.375, 'z': -0.125, 'a': 0.625})
    once = cirq.resolve_parameters(gate, resolver, recursive=False)
    assert cirq.is_parameterized(once)
    assert cirq.parameter_names(once) == {'u'}
    assert sympy.simplify(once.x_exponent - (u - 0.25)) == 0
    assert once.z_exponent == -0.75
    assert sympy.simplify(once.axis_phase_exponent - (u + 0.3125)) == 0
    resolved = cirq.resolve_parameters(gate, resolver, recursive=True)
    resolved_from_once = cirq.resolve_parameters(once, resolver, recursive=True)
    expected_x, expected_z, expected_a = (0.125, -0.75, 0.6875)
    identity = np.eye(2, dtype=complex)
    px = np.array([[0, 1], [1, 0]], dtype=complex)
    xp = (identity + px) / 2 + np.exp(1j * np.pi * expected_x) * (identity - px) / 2
    expected = np.diag([1, np.exp(1j * np.pi * (expected_z + expected_a))]) @ xp @ np.diag([1, np.exp(-1j * np.pi * expected_a)])
    for actual_gate in (resolved, resolved_from_once):
        assert not cirq.is_parameterized(actual_gate)
        assert cirq.parameter_names(actual_gate) == set()
        assert cirq.has_unitary(actual_gate)
        np.testing.assert_allclose([actual_gate.x_exponent, actual_gate.z_exponent, actual_gate.axis_phase_exponent], [expected_x, expected_z, expected_a], rtol=0, atol=1e-15)
        np.testing.assert_allclose(cirq.unitary(actual_gate), expected, rtol=1e-12, atol=1e-12)
    symbolic_inverse = gate ** (-1)
    assert sympy.simplify(symbolic_inverse.x_exponent + x + 2 * z) == 0
    assert sympy.simplify(symbolic_inverse.z_exponent - (a - z)) == 0
    assert sympy.simplify(symbolic_inverse.axis_phase_exponent - (x + z - a / 2)) == 0
    resolved_inverse = cirq.resolve_parameters(symbolic_inverse, resolver)
    np.testing.assert_allclose(cirq.unitary(resolved_inverse), expected.conj().T, rtol=1e-12, atol=1e-12)
    assert gate._value_equality_values_() == (x + 2 * z, z - a, a / 2 + x)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_noobs_r2_complex_parameter_resolution_rejected_each_coordinate_s4_11(field):
    t = sympy.Symbol('t')
    parameters = dict(x_exponent=0.375, z_exponent=-0.625, axis_phase_exponent=0.125)
    parameters[field] = t
    gate = PhasedXZGate(**parameters)
    assert cirq.parameter_names(gate) == {'t'}
    assert cirq.is_parameterized(gate)
    assert not cirq.has_unitary(gate)
    assert gate._unitary_() is None
    assert gate._pauli_expansion_() is NotImplemented
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None
    with pytest.raises(ValueError, match='Complex exponent .* not allowed in cirq\\.PhasedXZGate'):
        cirq.resolve_parameters(gate, {'t': 0.25 + 0.125j})
    assert getattr(gate, field) == t
    assert cirq.parameter_names(gate) == {'t'}

def test_qsc_noobs_r2_real_numeric_resolution_converts_all_coordinates_s4_12():
    gate = PhasedXZGate(x_exponent=Fraction(3, 8), z_exponent=np.int64(-1), axis_phase_exponent=np.float32(0.625))
    resolved = gate._resolve_parameters_(cirq.ParamResolver({}), recursive=True)
    coordinates = (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent)
    assert all((type(value) is float for value in coordinates))
    assert coordinates == (0.375, -1.0, 0.625)
    identity = np.eye(2, dtype=complex)
    px = np.array([[0, 1], [1, 0]], dtype=complex)
    xp = (identity + px) / 2 + np.exp(1j * np.pi * 0.375) * (identity - px) / 2
    expected = np.diag([1, np.exp(-1j * np.pi * 0.375)]) @ xp @ np.diag([1, np.exp(-1j * np.pi * 0.625)])
    np.testing.assert_allclose(cirq.unitary(resolved), expected, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('phase_turns', [0.0, 0.173, -0.375])
def test_qsc_noobs_r2_phase_by_covariance_and_with_z_replacement_s4_13(phase_turns):
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.73, axis_phase_exponent=0.19)
    phased = cirq.phase_by(gate, phase_turns, 0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    np.testing.assert_allclose(phased.axis_phase_exponent, 0.19 + 2 * phase_turns, rtol=0, atol=1e-15)
    u = cirq.unitary(gate)
    basis_change = np.diag([1, np.exp(2j * np.pi * phase_turns)])
    np.testing.assert_allclose(cirq.unitary(phased), basis_change @ u @ basis_change.conj().T, rtol=1e-12, atol=1e-12)
    recovered = cirq.phase_by(phased, -phase_turns, 0)
    np.testing.assert_allclose(cirq.unitary(recovered), u, rtol=1e-12, atol=1e-12)
    replacement_z = 0.41
    replaced = gate.with_z_exponent(replacement_z)
    assert replaced.x_exponent == 0.37
    assert replaced.axis_phase_exponent == 0.19
    assert replaced.z_exponent == replacement_z
    expected = np.diag([1, np.exp(1j * np.pi * (replacement_z - gate.z_exponent))]) @ u
    np.testing.assert_allclose(cirq.unitary(replaced), expected, rtol=1e-12, atol=1e-12)
    assert (gate.x_exponent, gate.z_exponent, gate.axis_phase_exponent) == (0.37, -0.73, 0.19)
    with pytest.raises(AssertionError):
        gate._phase_by_(phase_turns, 1)
