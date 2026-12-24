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

# === Segment 1 ===
import json
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_pauli_expansion_reads_every_key_with_exact_complex_semantics_s1_1():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.23)
    u = cirq.unitary(gate)
    expansion = cirq.pauli_expansion(gate)
    c_i = expansion['I']
    c_x = expansion['X']
    c_y = expansion['Y']
    c_z = expansion['Z']
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected = {key: np.trace(p.conj().T @ u) / 2 for key, p in paulis.items()}
    for actual, key in [(c_i, 'I'), (c_x, 'X'), (c_y, 'Y'), (c_z, 'Z')]:
        np.testing.assert_allclose(actual, expected[key], rtol=1e-06, atol=1e-07)
        assert abs(actual) > 0.001
        assert abs(np.imag(actual)) > 0.001
    reconstructed = c_i * paulis['I'] + c_x * paulis['X'] + c_y * paulis['Y'] + c_z * paulis['Z']
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, u @ psi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_expansion_matches_closed_form_phase_sensitive_coefficients_s1_2():
    x = 0.37
    z = -0.43
    a = 0.271
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    actual = cirq.pauli_expansion(gate)
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_i = phase * cx * np.cos(z_angle)
    expected_x = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(actual['I'], expected_i, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual['X'], expected_x, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual['Y'], expected_y, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual['Z'], expected_z, rtol=1e-06, atol=1e-07)
    for key, expected_value in {'I': expected_i, 'X': expected_x, 'Y': expected_y, 'Z': expected_z}.items():
        np.testing.assert_allclose(np.real(actual[key]), np.real(expected_value), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.imag(actual[key]), np.imag(expected_value), rtol=1e-06, atol=1e-07)

def test_qsc_r1_unitary_matches_first_principles_formula_and_changes_complex_state_s1_3():
    x = 0.73
    z = -0.37
    a = 0.19
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(gate)
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    evolved = u @ psi
    assert not np.allclose(evolved, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(evolved, evolved), 1.0, atol=1e-07)

def test_qsc_r1_half_integer_unitary_branch_has_correct_exact_complex_entries_s1_4():
    x = 0.5
    z = 0.37
    a = -0.29
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(gate)
    ucx = 0.5 + 0.5j
    usx = 0.5 - 0.5j
    expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_inverse_is_nontrivial_adjoint_and_round_trips_state_and_density_matrix_s1_5():
    gate = PhasedXZGate(x_exponent=0.73, z_exponent=0.37, axis_phase_exponent=-0.21)
    inverse = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inverse)
    assert not np.allclose(u_inv, u, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(u_inv @ (u @ psi), psi, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    m = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = m @ m.conj().T
    rho /= np.trace(rho)
    evolved = u @ rho @ u.conj().T
    recovered = u_inv @ evolved @ u_inv.conj().T
    np.testing.assert_allclose(recovered, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_by_is_nontrivial_basis_conjugation_s1_6():
    gate = PhasedXZGate(x_exponent=0.61, z_exponent=-0.33, axis_phase_exponent=0.17)
    turns = 0.137
    phased = cirq.phase_by(gate, turns, qubit_index=0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    np.testing.assert_allclose(phased.axis_phase_exponent, gate.axis_phase_exponent + 2 * turns, atol=1e-12)
    u = cirq.unitary(gate)
    u_phased = cirq.unitary(phased)
    p = cirq.unitary(cirq.Z ** (2 * turns))
    expected = p @ u @ p.conj().T
    np.testing.assert_allclose(u_phased, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(u_phased, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_with_z_exponent_preserves_other_parameters_and_changes_phase_sensitive_action_s1_7():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.29)
    changed = gate.with_z_exponent(0.63)
    assert changed.x_exponent == gate.x_exponent
    assert changed.axis_phase_exponent == gate.axis_phase_exponent
    assert changed.z_exponent == 0.63
    u0 = cirq.unitary(gate)
    u1 = cirq.unitary(changed)
    assert not np.allclose(u0, u1, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out0 = u0 @ psi
    out1 = u1 @ psi
    rho0 = np.outer(out0, out0.conj())
    rho1 = np.outer(out1, out1.conj())
    assert not np.allclose(rho0, rho1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_matrix_round_trip_generic_complex_unitary_s1_8():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = diag / np.abs(diag)
    u_ref = q * phases
    gate = PhasedXZGate.from_matrix(u_ref)
    u = cirq.unitary(gate)
    overlap = abs(np.trace(u_ref.conj().T @ u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    paulis = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    for p in paulis:
        ref_h = u_ref.conj().T @ p @ u_ref
        got_h = u.conj().T @ p @ u
        np.testing.assert_allclose(got_h, ref_h, rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameterization_names_resolution_and_exact_unitary_s1_9():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert cirq.unitary(gate, default=None) is None
    assert cirq.pauli_expansion(gate, default=None) is None
    resolved = cirq.resolve_parameters(gate, {'x': 0.37, 'z': -0.41, 'a': 0.23})
    assert not cirq.is_parameterized(resolved)
    assert cirq.parameter_names(resolved) == set()
    assert cirq.has_unitary(resolved)
    expected = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('parameter_name', ['x', 'z', 'a'])
def test_qsc_r1_parameter_resolution_rejects_nonreal_complex_exponents_s1_10(parameter_name):
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    values = {'x': 0.31, 'z': -0.27, 'a': 0.19}
    values[parameter_name] = 0.25 + 0.125j
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, values)

def test_qsc_r1_parameter_resolution_accepts_numpy_real_scalars_quantitatively_s1_11():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = cirq.resolve_parameters(gate, {'x': np.float64(0.37), 'z': np.float64(-0.41), 'a': np.float64(0.23)})
    ref = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(ref), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('x,z,a,expected', [(-0.5, 0.25, 0.25, (0.5, 0.25, 1.25)), (2.0, 0.75, 1.7, (0.0, 0.75, 0.0)), (1.5, 0.25, 0.1, (0.5, 0.25, 1.1)), (1.0, 0.5, 0.25, (1.0, 0.0, 0.5)), (0.5, -0.5, -0.5, (0.5, 1.5, 1.5))])
def test_qsc_r1_canonical_xza_mod_2_branch_semantics_s1_12(x, z, a, expected):
    actual = _canonical_xza_mod_2(x, z, a)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

def test_qsc_r1_gate_canonicalization_preserves_exact_unitary_and_ranges_s1_13():
    gate = PhasedXZGate(x_exponent=-3.37, z_exponent=3.41, axis_phase_exponent=-2.29)
    canonical = gate._canonical()
    np.testing.assert_allclose(cirq.unitary(canonical), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    assert 0.0 <= canonical.x_exponent <= 1.0
    assert -1.0 <= canonical.z_exponent <= 1.0
    assert -1.0 <= canonical.axis_phase_exponent <= 1.0

def test_qsc_r1_canonicalization_x_zero_erases_irrelevant_axis_phase_s1_14():
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.37, axis_phase_exponent=0.83)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0
    assert canonical.axis_phase_exponent == 0
    np.testing.assert_allclose(cirq.unitary(canonical), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_symbolic_value_equality_does_not_incorrectly_canonicalize_symbols_s1_15():
    x = sympy.Symbol('x')
    gate0 = PhasedXZGate(x_exponent=x, z_exponent=sympy.Rational(1, 3), axis_phase_exponent=sympy.Rational(2, 7))
    gate1 = PhasedXZGate(x_exponent=x, z_exponent=sympy.Rational(1, 3), axis_phase_exponent=sympy.Rational(2, 7))
    gate2 = PhasedXZGate(x_exponent=x, z_exponent=sympy.Rational(2, 3), axis_phase_exponent=sympy.Rational(2, 7))
    assert gate0 == gate1
    assert gate0 != gate2

@pytest.mark.parametrize('x,z,a', [(0.0, 0.5, 0.0), (0.5, 1.5, 1.0), (1.0, 0.0, 0.75)])
def test_qsc_r1_clifford_members_are_recognized_and_canonical_clifford_preserves_unitary_s1_16(x, z, a):
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.has_stabilizer_effect(gate)
    canonical = gate.canonical_clifford()
    assert canonical is not None
    np.testing.assert_allclose(cirq.unitary(canonical), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonical_clifford_snaps_small_errors_quantitatively_s1_17():
    gate = PhasedXZGate(x_exponent=0.5 + 2e-10, z_exponent=1.0 - 3e-10, axis_phase_exponent=1.5 + 4e-10)
    assert cirq.has_stabilizer_effect(gate)
    snapped = gate.canonical_clifford()
    assert snapped is not None
    assert snapped is not gate
    assert snapped.x_exponent == 0.5
    assert snapped.z_exponent == 1.0
    assert snapped.axis_phase_exponent == 1.5
    overlap = abs(np.trace(cirq.unitary(gate).conj().T @ cirq.unitary(snapped))) / 2
    np.testing.assert_allclose(overlap, 1.0, atol=2e-08)

def test_qsc_r1_nonclifford_and_parameterized_gates_have_no_stabilizer_effect_s1_18():
    generic = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.23)
    assert not cirq.has_stabilizer_effect(generic)
    assert generic.canonical_clifford() is None
    s = sympy.Symbol('s')
    parameterized = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(parameterized)
    assert parameterized.canonical_clifford() is None

def test_qsc_r1_pow_contract_identity_inverse_and_unsupported_exponent_s1_19():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=-0.23)
    assert gate ** 1 is gate
    inv = gate ** (-1)
    np.testing.assert_allclose(cirq.unitary(inv), cirq.unitary(gate).conj().T, rtol=1e-06, atol=1e-07)
    assert gate.__pow__(0.5) is NotImplemented
    with pytest.raises(TypeError):
        _ = gate ** 0.5

def test_qsc_r1_num_qubits_qid_shape_and_operation_action_are_exact_s1_20():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.23)
    q = cirq.LineQubit(0)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    simulator = cirq.Simulator(dtype=np.complex128)
    simulated = simulator.simulate(cirq.Circuit(gate.on(q)), initial_state=psi, qubit_order=[q]).final_state_vector
    expected = cirq.unitary(gate) @ psi
    np.testing.assert_allclose(simulated, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_string_repr_and_json_preserve_all_three_nontrivial_parameters_s1_21():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    text = str(gate)
    assert 'PhXZ' in text
    assert 'a=0.23' in text
    assert 'x=0.37' in text
    assert 'z=-0.41' in text
    representation = repr(gate)
    assert 'cirq.PhasedXZGate' in representation
    assert 'axis_phase_exponent=0.23' in representation
    assert 'x_exponent=0.37' in representation
    assert 'z_exponent=-0.41' in representation
    recreated = eval(representation, {'cirq': cirq})
    assert recreated == gate
    np.testing.assert_allclose(cirq.unitary(recreated), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    encoded = cirq.to_json(gate)
    decoded = cirq.read_json(json_text=encoded)
    assert decoded == gate
    np.testing.assert_allclose(cirq.unitary(decoded), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_expansion_predicts_odd_y_expectation_after_gate_s1_22():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.29)
    expansion = cirq.pauli_expansion(gate)
    i = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    u_from_paulis = expansion['I'] * i + expansion['X'] * x + expansion['Y'] * y + expansion['Z'] * z
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out_expansion = u_from_paulis @ psi
    out_direct = cirq.unitary(gate) @ psi
    y_expect_expansion = np.vdot(out_expansion, y @ out_expansion)
    y_expect_direct = np.vdot(out_direct, y @ out_direct)
    np.testing.assert_allclose(y_expect_expansion, y_expect_direct, rtol=1e-06, atol=1e-07)
    assert abs(float(np.real(y_expect_direct))) > 0.001
    np.testing.assert_allclose(np.imag(y_expect_direct), 0.0, atol=1e-07)

# === Segment 2 ===
import numpy as np
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _clifford_as_phasedzx_params

def test_qsc_r1_decomposition_matches_gate_on_phase_rich_state_and_density_matrix_s2_1():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.29)
    decomposed_ops = cirq.decompose_once(gate.on(q))
    assert len(decomposed_ops) == 3
    u_gate = cirq.unitary(gate)
    u_decomp = cirq.unitary(cirq.Circuit(decomposed_ops))
    np.testing.assert_allclose(abs(np.trace(u_gate.conj().T @ u_decomp)) / 2, 1.0, rtol=1e-06, atol=1e-07)
    paulis = [cirq.unitary(p) for p in (cirq.X, cirq.Y, cirq.Z)]
    for p in paulis:
        for q_pauli in paulis:
            expected = np.real(np.trace(u_gate.conj().T @ p @ u_gate @ q_pauli)) / 2
            actual = np.real(np.trace(u_decomp.conj().T @ p @ u_decomp @ q_pauli)) / 2
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    actual_state = u_decomp @ psi
    expected_state = u_gate @ psi
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    m = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = m @ m.conj().T
    rho /= np.trace(rho)
    np.testing.assert_allclose(u_decomp @ rho @ u_decomp.conj().T, u_gate @ rho @ u_gate.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_zyz_exponents_and_angles_match_explicit_circuit_semantics_s2_2():
    z0, y, z1 = (0.31, -0.47, 0.73)
    gate_exp = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    gate_rad = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    u_exp = cirq.unitary(gate_exp)
    u_rad = cirq.unitary(gate_rad)
    np.testing.assert_allclose(u_exp, u_rad, rtol=1e-06, atol=1e-07)
    q = cirq.LineQubit(0)
    ref_circuit = cirq.Circuit((cirq.Z ** z0).on(q), (cirq.Y ** y).on(q), (cirq.Z ** z1).on(q))
    u_ref = cirq.unitary(ref_circuit)
    np.testing.assert_allclose(abs(np.trace(u_ref.conj().T @ u_exp)) / 2, 1.0, rtol=1e-06, atol=1e-07)
    for p in (cirq.X, cirq.Y, cirq.Z):
        p_matrix = cirq.unitary(p)
        for q_pauli in (cirq.X, cirq.Y, cirq.Z):
            q_matrix = cirq.unitary(q_pauli)
            actual = np.real(np.trace(u_exp.conj().T @ p_matrix @ u_exp @ q_matrix)) / 2
            expected = np.real(np.trace(u_ref.conj().T @ p_matrix @ u_ref @ q_matrix)) / 2
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonicalization_pi_pulse_absorbs_z_into_axis_s2_3():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.6, axis_phase_exponent=0.2)
    canonical = gate._canonical()
    assert canonical.x_exponent == 1.0
    assert canonical.z_exponent == 0.0
    np.testing.assert_allclose(canonical.axis_phase_exponent, 0.5, atol=1e-12)
    u_gate = cirq.unitary(gate)
    u_canonical = cirq.unitary(canonical)
    np.testing.assert_allclose(abs(np.trace(u_gate.conj().T @ u_canonical)) / 2, 1.0, rtol=1e-06, atol=1e-07)
    for p in (cirq.X, cirq.Y, cirq.Z):
        p_matrix = cirq.unitary(p)
        for q_pauli in (cirq.X, cirq.Y, cirq.Z):
            q_matrix = cirq.unitary(q_pauli)
            actual = np.real(np.trace(u_canonical.conj().T @ p_matrix @ u_canonical @ q_matrix)) / 2
            expected = np.real(np.trace(u_gate.conj().T @ p_matrix @ u_gate @ q_matrix)) / 2
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_value_equality_respects_periodicity_and_physical_difference_s2_4():
    base = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    periodic = PhasedXZGate(x_exponent=2.37, z_exponent=1.59, axis_phase_exponent=2.23)
    different = PhasedXZGate(x_exponent=0.37, z_exponent=-0.17, axis_phase_exponent=0.23)
    exact_base = PhasedXZGate(x_exponent=0.375, z_exponent=-0.5, axis_phase_exponent=0.25)
    exact_periodic = PhasedXZGate(x_exponent=2.375, z_exponent=1.5, axis_phase_exponent=2.25)
    assert exact_base == exact_periodic
    assert hash(exact_base) == hash(exact_periodic)
    assert base != different
    u0 = cirq.unitary(base)
    u_periodic = cirq.unitary(periodic)
    u_different = cirq.unitary(different)
    np.testing.assert_allclose(abs(np.trace(u0.conj().T @ u_periodic)) / 2, 1.0, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(u0.conj().T @ u_different)) / 2 < 1 - 1e-06

def test_qsc_r1_clifford_lookup_table_has_exact_expected_semantic_population_s2_5():
    table = _clifford_as_phasedzx_params()
    expected_x0 = {(0.0, z, 0.0) for z in (0.0, 0.5, 1.0, 1.5)}
    expected_xhalf = {(0.5, z, a) for z in (0.0, 0.5, 1.0, 1.5) for a in (0.0, 0.5, 1.0, 1.5)}
    expected_x1 = {(1.0, 0.0, a) for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)}
    expected = frozenset(expected_x0 | expected_xhalf | expected_x1)
    assert len(expected) == 28
    assert table == expected

def test_qsc_r1_pauli_expansion_reads_and_validates_every_pauli_coefficient_s2_6():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.29)
    expansion = cirq.pauli_expansion(gate)
    u = cirq.unitary(gate)
    matrices = {'I': np.eye(2, dtype=complex), 'X': cirq.unitary(cirq.X), 'Y': cirq.unitary(cirq.Y), 'Z': cirq.unitary(cirq.Z)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for key in ('I', 'X', 'Y', 'Z'):
        coefficient = expansion[key]
        expected = np.trace(matrices[key] @ u) / 2
        np.testing.assert_allclose(coefficient, expected, rtol=1e-06, atol=1e-07)
        assert abs(coefficient) > 1e-06
        reconstructed += coefficient * matrices[key]
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_pauli_expansion_reads_every_key_with_exact_complex_semantics_s3_1():
    x = 0.37
    z = 0.23
    a = 0.41
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    i2 = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = {'I': i2, 'X': pauli_x, 'Y': pauli_y, 'Z': pauli_z}
    z_minus_a = np.diag([1.0, np.exp(-1j * np.pi * a)])
    z_a_plus_z = np.diag([1.0, np.exp(1j * np.pi * (a + z))])
    exp_ix = np.exp(1j * np.pi * x)
    x_pow = 0.5 * np.array([[1.0 + exp_ix, 1.0 - exp_ix], [1.0 - exp_ix, 1.0 + exp_ix]], dtype=complex)
    expected_u = z_a_plus_z @ x_pow @ z_minus_a
    expected_coefficients = {key: np.trace(p.conj().T @ expected_u) / 2 for key, p in paulis.items()}
    coeff_i = expansion['I']
    coeff_x = expansion['X']
    coeff_y = expansion['Y']
    coeff_z = expansion['Z']
    np.testing.assert_allclose(coeff_i, expected_coefficients['I'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coeff_x, expected_coefficients['X'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coeff_y, expected_coefficients['Y'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coeff_z, expected_coefficients['Z'], rtol=1e-12, atol=1e-12)
    for coeff in (coeff_i, coeff_x, coeff_y, coeff_z):
        assert abs(coeff) > 0.001
        assert abs(coeff.imag) > 0.001
    reconstructed_u = coeff_i * i2 + coeff_x * pauli_x + coeff_y * pauli_y + coeff_z * pauli_z
    np.testing.assert_allclose(reconstructed_u, expected_u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), expected_u, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    expected_state = expected_u @ psi
    expansion_state = reconstructed_u @ psi
    np.testing.assert_allclose(expansion_state, expected_state, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(expansion_state, expansion_state), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_coefficients_match_trace_projection_oracle_s3_2():
    gate = PhasedXZGate(x_exponent=0.73, z_exponent=-0.31, axis_phase_exponent=-0.27)
    expansion = cirq.pauli_expansion(gate)
    unitary = cirq.unitary(gate)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for key in ('I', 'X', 'Y', 'Z'):
        actual = expansion[key]
        expected = np.trace(paulis[key].conj().T @ unitary) / 2
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        reconstructed += actual * paulis[key]
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-12, atol=1e-12)
    coefficient_norm = sum((abs(expansion[key]) ** 2 for key in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(coefficient_norm, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_resolve_parameters_converts_non_builtin_real_x_exponent_to_float_s3_3():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.19, axis_phase_exponent=-0.43)
    supplied_x = np.float32(0.375)
    assert not isinstance(supplied_x, float)
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'x': supplied_x}), recursive=True)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == float(supplied_x)
    assert resolved.z_exponent == 0.19
    assert resolved.axis_phase_exponent == -0.43
    assert not cirq.is_parameterized(resolved)
    direct = PhasedXZGate(x_exponent=float(supplied_x), z_exponent=0.19, axis_phase_exponent=-0.43)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(direct), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(resolved) @ psi, cirq.unitary(direct) @ psi, rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_close_tds_pauli_expansion_all_keys_s4_1():
    x_exponent = 0.73
    z_exponent = -0.41
    axis_phase_exponent = 0.37
    gate = PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=axis_phase_exponent)
    expansion = cirq.pauli_expansion(gate)
    x_angle = np.pi * x_exponent / 2
    z_angle = np.pi * z_exponent / 2
    axis_angle = np.pi * axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    expected = {'I': phase * np.cos(x_angle) * np.cos(z_angle), 'X': -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle), 'Y': -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle), 'Z': -1j * phase * np.cos(x_angle) * np.sin(z_angle)}
    observed_i = expansion['I']
    observed_x = expansion['X']
    observed_y = expansion['Y']
    observed_z = expansion['Z']
    np.testing.assert_allclose(observed_i, expected['I'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_x, expected['X'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_y, expected['Y'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_z, expected['Z'], rtol=1e-12, atol=1e-12)
    assert all((abs(observed) > 1e-08 for observed in (observed_i, observed_x, observed_y, observed_z)))
    assert any((abs(np.imag(observed)) > 1e-08 for observed in (observed_i, observed_x, observed_y, observed_z)))
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[key] * paulis[key] for key in ('I', 'X', 'Y', 'Z')))
    unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-12, atol=1e-12)
    for key, pauli in paulis.items():
        trace_coefficient = np.trace(pauli @ unitary) / 2
        np.testing.assert_allclose(expansion[key], trace_coefficient, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(2), rtol=1e-12, atol=1e-12)
    assert not np.allclose(unitary, unitary.conj().T, rtol=1e-08, atol=1e-08)
    assert not np.allclose(unitary @ unitary, np.eye(2), rtol=1e-08, atol=1e-08)
