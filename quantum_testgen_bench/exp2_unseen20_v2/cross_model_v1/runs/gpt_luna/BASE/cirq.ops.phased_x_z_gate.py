# === Segment 0 ===
import json
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _assert_allclose_up_to_global_phase(actual, expected, atol=1e-08):
    actual = np.asarray(actual, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    assert actual.shape == expected.shape
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > atol
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=0)

def _random_normalized_state(rng, dim=2):
    state = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return state / np.linalg.norm(state)

def test_constructor_properties_and_num_qubits_s0_1():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=-0.625, axis_phase_exponent=0.125)
    assert gate.x_exponent == 0.375
    assert gate.z_exponent == -0.625
    assert gate.axis_phase_exponent == 0.125
    assert cirq.num_qubits(gate) == 1

def test_from_zyz_exponents_has_expected_parameters_and_unitary_s0_2():
    z0 = 0.37
    y = -0.42
    z1 = 0.81
    gate = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    assert gate.axis_phase_exponent == pytest.approx(-z0 + 0.5)
    assert gate.x_exponent == pytest.approx(y)
    assert gate.z_exponent == pytest.approx(z0 + z1)
    expected = cirq.unitary(cirq.ZPowGate(exponent=z1)) @ (cirq.unitary(cirq.YPowGate(exponent=y)) @ cirq.unitary(cirq.ZPowGate(exponent=z0)))
    _assert_allclose_up_to_global_phase(cirq.unitary(gate), expected)

def test_from_zyz_angles_matches_exponent_constructor_s0_3():
    z0_rad = -0.7
    y_rad = 1.1
    z1_rad = 0.35
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0_rad / np.pi, y=y_rad / np.pi, z1=z1_rad / np.pi)
    assert from_angles == from_exponents
    np.testing.assert_allclose(cirq.unitary(from_angles), cirq.unitary(from_exponents), atol=1e-12, rtol=0)

@pytest.mark.parametrize('x,z,a,expected', [(-0.25, 0.3, 0.2, (0.25, 0.3, -0.8)), (2.0, -0.7, 0.9, (0.0, -0.7, 0.0)), (1.75, 0.3, 0.2, (0.25, 0.3, -0.8)), (0.5, 1.7, 1.8, (0.5, -0.3, -0.2)), (1.0, 0.6, 0.2, (1.0, 0.0, 0.5))])
def test_canonical_numeric_branches_s0_4(x, z, a, expected):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert canonical.x_exponent == pytest.approx(expected[0])
    assert canonical.z_exponent == pytest.approx(expected[1])
    assert canonical.axis_phase_exponent == pytest.approx(expected[2])
    _assert_allclose_up_to_global_phase(cirq.unitary(gate), cirq.unitary(canonical))

def test_canonical_preserves_symbolic_exponents_without_numeric_modulo_s0_5():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert canonical.x_exponent == x
    assert canonical.z_exponent == z
    assert canonical.axis_phase_exponent == a

def test_symbolic_value_equality_uses_raw_expressions_s0_6():
    t = sympy.Symbol('t')
    gate1 = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.5)
    gate2 = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.5)
    gate3 = PhasedXZGate(x_exponent=t + 2, z_exponent=0.25, axis_phase_exponent=0.5)
    assert gate1 == gate2
    assert gate1 != gate3

def test_with_z_exponent_only_changes_z_parameter_s0_7():
    gate = PhasedXZGate(x_exponent=0.23, z_exponent=0.41, axis_phase_exponent=-0.37)
    changed = gate.with_z_exponent(-1.25)
    assert changed.x_exponent == gate.x_exponent
    assert changed.axis_phase_exponent == gate.axis_phase_exponent
    assert changed.z_exponent == -1.25

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (-0.5, 0.25, -0.75), (1.5, -0.3, 0.2), (0.37, -0.61, 0.22), (1.0, 0.75, -0.25), (-1.3, 1.4, 2.1)])
def test_unitary_matches_decomposition_and_is_unitary_s0_8(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    actual = cirq.unitary(gate)
    expected = cirq.unitary(cirq.ZPowGate(exponent=a + z)) @ cirq.unitary(cirq.XPowGate(exponent=x)) @ cirq.unitary(cirq.ZPowGate(exponent=-a))
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-10, rtol=0)
    assert abs(abs(np.linalg.det(actual)) - 1.0) < 1e-10

def test_unitary_preserves_random_complex_state_norms_s0_9():
    rng = np.random.default_rng(42)
    gate = PhasedXZGate(x_exponent=0.371, z_exponent=-0.683, axis_phase_exponent=0.217)
    unitary = cirq.unitary(gate)
    for _ in range(8):
        state = _random_normalized_state(rng)
        evolved = unitary @ state
        assert np.linalg.norm(evolved) == pytest.approx(1.0, abs=1e-12)

def test_decomposition_has_expected_z_x_z_operations_and_unitary_s0_10():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.42, axis_phase_exponent=0.19)
    decomposed = list(cirq.decompose_once(gate.on(q)))
    assert decomposed == [cirq.Z(q) ** (-0.19), cirq.X(q) ** 0.37, cirq.Z(q) ** (-0.42 + 0.19)]
    decomposition_unitary = cirq.unitary(cirq.Circuit(decomposed))
    np.testing.assert_allclose(decomposition_unitary, cirq.unitary(gate), atol=1e-10, rtol=0)

def test_from_matrix_round_trip_for_random_phased_xz_gates_s0_11():
    rng = np.random.default_rng(42)
    for _ in range(10):
        gate = PhasedXZGate(x_exponent=float(rng.uniform(-2, 2)), z_exponent=float(rng.uniform(-2, 2)), axis_phase_exponent=float(rng.uniform(-2, 2)))
        matrix = cirq.unitary(gate)
        reconstructed = PhasedXZGate.from_matrix(matrix)
        _assert_allclose_up_to_global_phase(cirq.unitary(reconstructed), matrix, atol=1e-08)
        canonical = reconstructed._canonical()
        assert 0.0 <= canonical.x_exponent <= 1.0
        assert -1.0 <= canonical.z_exponent <= 1.0
        assert -1.0 <= canonical.axis_phase_exponent <= 1.0

def test_from_matrix_accepts_general_single_qubit_unitary_s0_12():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(raw)
    phases = np.diag(r)
    phases = np.where(np.abs(phases) > 0, phases / np.abs(phases), 1)
    target = q @ np.diag(np.conjugate(phases))
    gate = PhasedXZGate.from_matrix(target)
    recovered = cirq.unitary(gate)
    _assert_allclose_up_to_global_phase(recovered, target, atol=1e-08)
    np.testing.assert_allclose(recovered.conj().T @ recovered, np.eye(2), atol=1e-10)

def test_parameterization_names_and_resolution_s0_13():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    resolved = cirq.resolve_parameters(gate, {'x': 0.25, 'z': -0.5, 'a': 0.125})
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    assert cirq.has_unitary(resolved)
    assert resolved.x_exponent == pytest.approx(0.25)
    assert resolved.z_exponent == pytest.approx(-0.5)
    assert resolved.axis_phase_exponent == pytest.approx(0.125)
    expected = PhasedXZGate(x_exponent=0.25, z_exponent=-0.5, axis_phase_exponent=0.125)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), atol=1e-12)

def test_recursive_parameter_resolution_s0_14():
    x, y = sympy.symbols('x y')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0, axis_phase_exponent=0)
    resolver = cirq.ParamResolver({'x': y + 0.25, 'y': 0.5})
    nonrecursive = cirq.resolve_parameters(gate, resolver, recursive=False)
    recursive = cirq.resolve_parameters(gate, resolver, recursive=True)
    assert sympy.simplify(nonrecursive.x_exponent - (y + 0.25)) == 0
    assert recursive.x_exponent == pytest.approx(0.75)

def test_parameter_resolution_converts_real_numeric_types_to_float_s0_15():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': np.float64(0.25), 'z': np.int64(1), 'a': sympy.Rational(1, 2)}), recursive=True)
    assert float(resolved.x_exponent) == pytest.approx(0.25)
    assert float(resolved.z_exponent) == pytest.approx(1.0)
    assert float(resolved.axis_phase_exponent) == pytest.approx(0.5)

@pytest.mark.parametrize('parameter_name', ['x', 'z', 'a'])
def test_complex_parameter_resolution_is_rejected_s0_16(parameter_name):
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    values = {'x': 0.1, 'z': 0.2, 'a': 0.3}
    values[parameter_name] = 0.25 + 0.5j
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(cirq.ParamResolver(values), recursive=True)

def test_pow_identity_inverse_and_unsupported_exponent_s0_17():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.52, axis_phase_exponent=0.23)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    assert inverse.x_exponent == pytest.approx(-0.37)
    assert inverse.z_exponent == pytest.approx(0.52)
    assert inverse.axis_phase_exponent == pytest.approx(-0.52 + 0.23)
    unitary = cirq.unitary(gate)
    inverse_unitary = cirq.unitary(inverse)
    np.testing.assert_allclose(inverse_unitary @ unitary, np.eye(2), atol=1e-10, rtol=0)
    assert gate.__pow__(2) is NotImplemented
    with pytest.raises(TypeError):
        _ = gate ** 2

def test_phase_by_changes_axis_phase_and_matches_conjugation_s0_18():
    gate = PhasedXZGate(x_exponent=0.43, z_exponent=-0.31, axis_phase_exponent=0.17)
    turns = 0.125
    phased = cirq.phase_by(gate, turns, 0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    assert phased.axis_phase_exponent == pytest.approx(gate.axis_phase_exponent + 2 * turns)
    z_phase = cirq.unitary(cirq.ZPowGate(exponent=2 * turns))
    expected = z_phase @ cirq.unitary(gate) @ z_phase.conj().T
    _assert_allclose_up_to_global_phase(cirq.unitary(phased), expected)
    with pytest.raises(AssertionError):
        gate._phase_by_(turns, 1)

def test_pauli_expansion_reconstructs_exact_unitary_s0_19():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.58, axis_phase_exponent=0.21)
    expansion = cirq.pauli_expansion(gate)
    expected_keys = {'I', 'X', 'Y', 'Z'}
    assert set(expansion.keys()) == expected_keys
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    reconstructed = sum((expansion[k] * paulis[k] for k in expected_keys))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), atol=1e-10, rtol=0)
    coefficient_norm = sum((abs(v) ** 2 for v in expansion.values()))
    assert coefficient_norm == pytest.approx(1.0, abs=1e-12)

def test_pauli_expansion_parameterized_returns_protocol_default_s0_20():
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.1)
    sentinel = object()
    assert cirq.pauli_expansion(gate, default=sentinel) is sentinel

def test_pauli_expansion_known_special_cases_s0_21():
    identity = PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0)
    identity_expansion = cirq.pauli_expansion(identity)
    assert identity_expansion['I'] == pytest.approx(1)
    assert abs(identity_expansion['X']) < 1e-12
    assert abs(identity_expansion['Y']) < 1e-12
    assert abs(identity_expansion['Z']) < 1e-12
    x_gate = PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0)
    x_expansion = cirq.pauli_expansion(x_gate)
    assert abs(x_expansion['I']) < 1e-12
    assert x_expansion['X'] == pytest.approx(1)
    assert abs(x_expansion['Y']) < 1e-12
    assert abs(x_expansion['Z']) < 1e-12

def test_str_and_repr_contain_all_parameters_and_repr_is_evaluable_s0_22():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=-0.75, axis_phase_exponent=0.125)
    text = str(gate)
    assert text.startswith('PhXZ(')
    assert 'a=0.125' in text
    assert 'x=0.25' in text
    assert 'z=-0.75' in text
    representation = repr(gate)
    assert 'cirq.PhasedXZGate' in representation
    assert 'axis_phase_exponent=0.125' in representation
    assert 'x_exponent=0.25' in representation
    assert 'z_exponent=-0.75' in representation
    evaluated = eval(representation, {'cirq': cirq})
    assert evaluated == gate

def test_repr_supports_symbolic_parameters_s0_23():
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=sympy.Rational(1, 3), axis_phase_exponent=0.25)
    representation = repr(gate)
    assert "x_exponent=sympy.Symbol('t')" in representation
    assert 'z_exponent=sympy.Rational(1, 3)' in representation
    evaluated = eval(representation, {'cirq': cirq, 'sympy': sympy})
    assert evaluated == gate

def test_circuit_diagram_info_and_circuit_rendering_s0_24():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=-0.5, axis_phase_exponent=0.125)
    info = cirq.circuit_diagram_info(gate)
    assert len(info.wire_symbols) == 1
    assert info.wire_symbols[0].startswith('PhXZ(')
    assert 'a=0.125' in info.wire_symbols[0]
    assert 'x=0.25' in info.wire_symbols[0]
    assert 'z=-0.5' in info.wire_symbols[0]
    diagram = cirq.Circuit(gate(q)).to_text_diagram()
    assert 'PhXZ(' in diagram
    assert 'a=0.125' in diagram

def test_qasm_represents_same_single_qubit_unitary_s0_25():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    args = cirq.QasmArgs(precision=10, version='2.0', qubit_id_map={q: 'q[0]'})
    qasm = cirq.qasm(gate.on(q), args=args)
    assert isinstance(qasm, str)
    assert 'u3(' in qasm.lower() or 'u(' in qasm.lower()
    assert 'q[0]' in qasm

def test_json_dict_contains_all_public_parameters_s0_26():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    data = gate._json_dict_()
    assert data['x_exponent'] == pytest.approx(0.37)
    assert data['z_exponent'] == pytest.approx(-0.41)
    assert data['axis_phase_exponent'] == pytest.approx(0.23)
    assert set(data) >= {'x_exponent', 'z_exponent', 'axis_phase_exponent'}

def test_cirq_json_round_trip_s0_27():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    encoded = cirq.to_json(gate)
    decoded = cirq.read_json(json_text=encoded)
    assert decoded == gate
    np.testing.assert_allclose(cirq.unitary(decoded), cirq.unitary(gate), atol=1e-12, rtol=0)

@pytest.mark.parametrize('x,z,a,expected', [(-0.5, 0.25, 0.25, (0.5, 0.25, 1.25)), (0.0, 1.5, 1.75, (0.0, 1.5, 0.0)), (1.5, 0.5, 0.25, (0.5, 0.5, 1.25)), (1.0, 0.5, 0.25, (1.0, 0.0, 0.5)), (2.5, -0.5, -0.25, (0.5, 1.5, 1.75)), (4.0, 2.5, 1.5, (0.0, 0.5, 0.0))])
def test_canonical_xza_mod_2_branches_s0_28(x, z, a, expected):
    result = _canonical_xza_mod_2(x, z, a)
    assert result == pytest.approx(expected)
    assert 0.0 <= result[0] <= 1.0
    assert 0.0 <= result[1] < 2.0
    assert 0.0 <= result[2] < 2.0

def test_canonical_xza_mod_2_preserves_gate_up_to_global_phase_s0_29():
    rng = np.random.default_rng(42)
    for _ in range(12):
        x, z, a = rng.uniform(-4, 4, size=3)
        canonical = _canonical_xza_mod_2(float(x), float(z), float(a))
        original_gate = PhasedXZGate(x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a))
        canonical_gate = PhasedXZGate(x_exponent=canonical[0], z_exponent=canonical[1], axis_phase_exponent=canonical[2])
        _assert_allclose_up_to_global_phase(cirq.unitary(original_gate), cirq.unitary(canonical_gate), atol=1e-08)

def test_clifford_parameter_table_has_expected_exact_contents_properties_s0_30():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.0, 0.0, 0.0) in params
    assert (0.0, 1.5, 0.0) in params
    assert (0.5, 1.5, 1.5) in params
    assert (1.0, 0.0, 1.75) in params
    for x, z, a in params:
        assert x in {0.0, 0.5, 1.0}
        assert z in {0.0, 0.5, 1.0, 1.5}
        assert 0.0 <= a < 2.0
        assert _canonical_xza_mod_2(x, z, a) == pytest.approx((x, z, a))
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(gate)

def test_clifford_parameter_table_is_cached_s0_31():
    first = _clifford_as_phasedzx_params()
    second = _clifford_as_phasedzx_params()
    assert first is second

@pytest.mark.parametrize('gate', [PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0), PhasedXZGate(x_exponent=0, z_exponent=0.5, axis_phase_exponent=0), PhasedXZGate(x_exponent=0.5, z_exponent=1.0, axis_phase_exponent=1.5), PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.25), PhasedXZGate(x_exponent=-0.5, z_exponent=0, axis_phase_exponent=-0.5), PhasedXZGate(x_exponent=2.5, z_exponent=2.5, axis_phase_exponent=2.0)])
def test_has_stabilizer_effect_true_for_clifford_equivalents_s0_32(gate):
    assert cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    assert canonical is not None
    assert cirq.has_stabilizer_effect(canonical)
    _assert_allclose_up_to_global_phase(cirq.unitary(canonical), cirq.unitary(gate))

@pytest.mark.parametrize('gate', [PhasedXZGate(x_exponent=0.1, z_exponent=0, axis_phase_exponent=0), PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=0), PhasedXZGate(x_exponent=0.5, z_exponent=0, axis_phase_exponent=0.1), PhasedXZGate(x_exponent=1.0, z_exponent=0, axis_phase_exponent=0.1)])
def test_has_stabilizer_effect_false_for_non_cliffords_s0_33(gate):
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None

def test_parameterized_gate_has_no_stabilizer_effect_s0_34():
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0, axis_phase_exponent=0)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None

def test_canonical_clifford_returns_self_if_already_exact_canonical_s0_35():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=1.0, axis_phase_exponent=1.5)
    assert gate.canonical_clifford() is gate

def test_canonical_clifford_normalizes_modulo_two_equivalent_gate_s0_36():
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=2.5, axis_phase_exponent=-0.5)
    canonical = gate.canonical_clifford()
    assert canonical is not None
    expected_params = _canonical_xza_mod_2(-0.5, 2.5, -0.5)
    assert canonical.x_exponent == pytest.approx(expected_params[0])
    assert canonical.z_exponent == pytest.approx(expected_params[1])
    assert canonical.axis_phase_exponent == pytest.approx(expected_params[2])
    _assert_allclose_up_to_global_phase(cirq.unitary(canonical), cirq.unitary(gate))

def test_stabilizer_detection_accepts_tiny_numerical_error_but_not_larger_error_s0_37():
    exact = PhasedXZGate(x_exponent=0.5, z_exponent=1.0, axis_phase_exponent=1.5)
    tiny_error = PhasedXZGate(x_exponent=0.5 + 5e-09, z_exponent=1.0 - 5e-09, axis_phase_exponent=1.5 + 5e-09)
    larger_error = PhasedXZGate(x_exponent=0.5 + 2e-07, z_exponent=1.0, axis_phase_exponent=1.5)
    assert cirq.has_stabilizer_effect(exact)
    assert cirq.has_stabilizer_effect(tiny_error)
    assert not cirq.has_stabilizer_effect(larger_error)
    canonical = tiny_error.canonical_clifford()
    assert canonical is not None
    assert canonical.x_exponent == pytest.approx(0.5)
    assert canonical.z_exponent == pytest.approx(1.0)
    assert canonical.axis_phase_exponent == pytest.approx(1.5)

def test_canonical_clifford_for_x_equals_one_absorbs_z_into_axis_s0_38():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    assert canonical is not None
    assert canonical.x_exponent == pytest.approx(1.0)
    assert canonical.z_exponent == pytest.approx(0.0)
    assert canonical.axis_phase_exponent == pytest.approx(0.25)
    _assert_allclose_up_to_global_phase(cirq.unitary(canonical), cirq.unitary(gate))

def test_gate_action_on_entangled_two_qubit_state_matches_tensor_product_s0_39():
    rng = np.random.default_rng(42)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.52, axis_phase_exponent=0.23)
    state = _random_normalized_state(rng, dim=4)
    local_u = cirq.unitary(gate)
    expected = np.kron(local_u, np.eye(2)) @ state
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(gate(q0))
    actual = cirq.final_state_vector(circuit, initial_state=state, qubit_order=[q0, q1], dtype=np.complex128)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    assert np.linalg.norm(actual) == pytest.approx(1.0, abs=1e-12)

def test_inverse_round_trip_on_random_complex_states_s0_40():
    rng = np.random.default_rng(42)
    gate = PhasedXZGate(x_exponent=-0.73, z_exponent=0.41, axis_phase_exponent=1.17)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(gate ** (-1))
    for _ in range(6):
        state = _random_normalized_state(rng)
        round_trip = u_inv @ (u @ state)
        np.testing.assert_allclose(round_trip, state, atol=1e-10, rtol=0)

def test_period_two_parameter_shifts_preserve_unitary_up_to_global_phase_s0_41():
    base = PhasedXZGate(x_exponent=0.37, z_exponent=-0.63, axis_phase_exponent=0.28)
    shifted_gates = [PhasedXZGate(x_exponent=base.x_exponent + 2, z_exponent=base.z_exponent, axis_phase_exponent=base.axis_phase_exponent), PhasedXZGate(x_exponent=base.x_exponent, z_exponent=base.z_exponent + 2, axis_phase_exponent=base.axis_phase_exponent), PhasedXZGate(x_exponent=base.x_exponent, z_exponent=base.z_exponent, axis_phase_exponent=base.axis_phase_exponent + 2)]
    for shifted in shifted_gates:
        _assert_allclose_up_to_global_phase(cirq.unitary(shifted), cirq.unitary(base))

def test_zero_x_exponent_makes_axis_phase_physically_irrelevant_s0_42():
    gate1 = PhasedXZGate(x_exponent=0, z_exponent=0.71, axis_phase_exponent=-1.3)
    gate2 = PhasedXZGate(x_exponent=0, z_exponent=0.71, axis_phase_exponent=0.84)
    np.testing.assert_allclose(cirq.unitary(gate1), cirq.unitary(gate2), atol=1e-12, rtol=0)
    assert gate1 == gate2

def test_x_equals_one_z_is_absorbed_into_axis_phase_s0_43():
    original = PhasedXZGate(x_exponent=1, z_exponent=0.6, axis_phase_exponent=0.2)
    equivalent = PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0.5)
    _assert_allclose_up_to_global_phase(cirq.unitary(original), cirq.unitary(equivalent))
    assert original == equivalent
