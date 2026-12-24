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

def test_qsc_r1_pauli_expansion_reads_every_key_and_reconstructs_exact_unitary_s1_1():
    x = 0.37
    z = -0.41
    a = 0.23
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate, atol=0)
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    expected = {'I': phase * np.cos(x_angle) * np.cos(z_angle), 'X': -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle), 'Y': -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle), 'Z': -1j * phase * np.cos(x_angle) * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        actual = expansion[key]
        np.testing.assert_allclose(actual, expected[key], rtol=1e-12, atol=1e-12)
        assert abs(actual) > 0.001
        assert abs(actual.imag) > 0.001
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, cirq.unitary(gate) @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_matches_first_principles_trace_coefficients_s1_2():
    gate = PhasedXZGate(x_exponent=0.73, z_exponent=0.31, axis_phase_exponent=-0.27)
    u = cirq.unitary(gate)
    expansion = cirq.pauli_expansion(gate, atol=0)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for key in ('I', 'X', 'Y', 'Z'):
        expected = np.trace(paulis[key].conj().T @ u) / 2
        np.testing.assert_allclose(expansion[key], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_unitary_matches_explicit_formula_with_nontrivial_complex_phases_s1_3():
    x = 0.37
    z = 0.73
    a = -0.21
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    c = np.cos(np.pi * x / 2)
    s = np.sin(np.pi * x / 2)
    common = np.exp(1j * np.pi * x / 2)
    expected = np.array([[common * c, -1j * np.exp(1j * np.pi * (x / 2 - a)) * s], [-1j * np.exp(1j * np.pi * (x / 2 + z + a)) * s, np.exp(1j * np.pi * (x / 2 + z)) * c]], dtype=complex)
    actual = cirq.unitary(gate)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(actual - actual.conj().T) > 0.1
    assert np.linalg.norm(actual - actual.T) > 0.1
    assert np.max(np.abs(actual.imag)) > 0.1

def test_qsc_r1_half_integer_unitary_branch_has_correct_complex_entries_s1_4():
    x = 0.5
    z = 0.37
    a = -0.19
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    ucx = 0.5 + 0.5j
    usx = 0.5 - 0.5j
    expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(gate), expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_inverse_is_nontrivial_and_exactly_reverses_complex_state_and_density_s1_5():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.21)
    inv = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inv)
    assert inv != gate
    assert np.linalg.norm(u_inv - u) > 0.1
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    evolved = u @ psi
    recovered = u_inv @ evolved
    np.testing.assert_allclose(recovered, psi, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    m = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = m @ m.conj().T
    rho /= np.trace(rho)
    evolved_rho = u @ rho @ u.conj().T
    recovered_rho = u_inv @ evolved_rho @ u_inv.conj().T
    np.testing.assert_allclose(recovered_rho, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_inverse_parameters_follow_exact_gate_identity_s1_6():
    x = 0.43
    z = -0.61
    a = 0.17
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    inv = gate ** (-1)
    assert inv.x_exponent == pytest.approx(-x)
    assert inv.z_exponent == pytest.approx(-z)
    assert inv.axis_phase_exponent == pytest.approx(z + a)
    np.testing.assert_allclose(cirq.unitary(inv), cirq.unitary(gate).conj().T, rtol=1e-12, atol=1e-12)
    assert gate ** 1 is gate
    assert gate.__pow__(0.5) is NotImplemented

def test_qsc_r1_decomposition_matches_gate_on_complex_phase_state_s1_7():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.21)
    decomposed_ops = cirq.decompose_once(gate.on(q))
    decomposed_u = cirq.unitary(cirq.Circuit(decomposed_ops))
    gate_u = cirq.unitary(gate)
    np.testing.assert_allclose(decomposed_u, gate_u, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(decomposed_u @ psi, gate_u @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phase_by_changes_axis_and_obeys_z_conjugation_semantics_s1_8():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.21)
    phase_turns = 0.19
    phased = cirq.phase_by(gate, phase_turns, 0)
    assert phased.x_exponent == pytest.approx(gate.x_exponent)
    assert phased.z_exponent == pytest.approx(gate.z_exponent)
    assert phased.axis_phase_exponent == pytest.approx(gate.axis_phase_exponent + 2 * phase_turns)
    z = cirq.unitary(cirq.ZPowGate(exponent=2 * phase_turns))
    expected = z @ cirq.unitary(gate) @ z.conj().T
    np.testing.assert_allclose(cirq.unitary(phased), expected, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(cirq.unitary(phased) - cirq.unitary(gate)) > 0.05

def test_qsc_r1_from_matrix_round_trip_for_generic_complex_single_qubit_unitary_s1_9():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    u = q * phases
    gate = PhasedXZGate.from_matrix(u)
    reconstructed = cirq.unitary(gate)
    overlap = abs(np.trace(u.conj().T @ reconstructed)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)
    paulis = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    for p in paulis:
        np.testing.assert_allclose(reconstructed @ p @ reconstructed.conj().T, u @ p @ u.conj().T, rtol=1e-11, atol=1e-11)

def test_qsc_r1_from_zyz_exponents_matches_explicit_product_up_to_global_phase_s1_10():
    z0 = 0.31
    y = -0.47
    z1 = 0.73
    gate = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    actual = cirq.unitary(gate)
    expected = cirq.unitary(cirq.Z ** z1) @ cirq.unitary(cirq.Y ** y) @ cirq.unitary(cirq.Z ** z0)
    overlap = abs(np.trace(expected.conj().T @ actual)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)
    assert gate.axis_phase_exponent == pytest.approx(-z0 + 0.5)
    assert gate.x_exponent == pytest.approx(y)
    assert gate.z_exponent == pytest.approx(z0 + z1)

def test_qsc_r1_from_zyz_angles_matches_exponents_and_matrix_semantics_s1_11():
    z0_rad = 0.37
    y_rad = -0.83
    z1_rad = 1.11
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0_rad / np.pi, y=y_rad / np.pi, z1=z1_rad / np.pi)
    np.testing.assert_allclose(cirq.unitary(from_angles), cirq.unitary(from_exponents), rtol=1e-12, atol=1e-12)

def test_qsc_r1_with_z_exponent_preserves_other_params_and_changes_phase_sensitive_action_s1_12():
    gate = PhasedXZGate(x_exponent=0.43, z_exponent=-0.17, axis_phase_exponent=0.29)
    changed = gate.with_z_exponent(0.61)
    assert changed.x_exponent == pytest.approx(0.43)
    assert changed.axis_phase_exponent == pytest.approx(0.29)
    assert changed.z_exponent == pytest.approx(0.61)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    old_out = cirq.unitary(gate) @ psi
    new_out = cirq.unitary(changed) @ psi
    assert np.linalg.norm(new_out - old_out) > 0.1
    old_ratio = old_out[1] / old_out[0]
    new_ratio = new_out[1] / new_out[0]
    assert abs(new_ratio - old_ratio) > 0.1

def test_qsc_r1_canonicalization_branches_preserve_unitary_up_to_global_phase_s1_13():
    cases = [(-0.37, 0.41, 0.23), (3.37, -0.41, 2.23), (2.0, 0.41, 0.73), (1.0, 0.62, -0.37), (0.43, 1.61, 0.29), (0.43, -0.39, 1.61)]
    for x, z, a in cases:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canonical = gate._canonical()
        u = cirq.unitary(gate)
        v = cirq.unitary(canonical)
        overlap = abs(np.trace(u.conj().T @ v)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_canonicalization_produces_expected_concrete_parameters_s1_14():
    c = PhasedXZGate(x_exponent=-3.25, z_exponent=2.6, axis_phase_exponent=2.2)._canonical()
    assert c.x_exponent == pytest.approx(0.75)
    assert c.z_exponent == pytest.approx(0.6)
    assert c.axis_phase_exponent == pytest.approx(0.2)

def test_qsc_r1_parameter_resolution_real_values_matches_numeric_gate_s1_15():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    resolved = cirq.resolve_parameters(gate, {'x': np.float64(0.37), 'z': sympy.Rational(3, 10), 'a': 0.23})
    expected = PhasedXZGate(x_exponent=0.37, z_exponent=0.3, axis_phase_exponent=0.23)
    assert not cirq.is_parameterized(resolved)
    assert cirq.has_unitary(resolved)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('which', ['x', 'z', 'a'])
def test_qsc_r1_parameter_resolution_rejects_nonreal_complex_exponents_s1_16(which):
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    values = {'x': 0.37, 'z': 0.41, 'a': -0.23}
    values[which] = 0.37 + 0.19j
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        cirq.resolve_parameters(gate, values)

def test_qsc_r1_parameterized_pauli_expansion_has_documented_public_failure_s1_17():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.31, axis_phase_exponent=-0.27)
    sentinel = object()
    assert cirq.pauli_expansion(gate, default=sentinel) is sentinel

def test_qsc_r1_canonical_xza_mod_2_exercises_all_nontrivial_branches_s1_18():
    actual = _canonical_xza_mod_2(-3.25, -0.4, 2.2)
    np.testing.assert_allclose(actual, (0.75, 1.6, 0.2), atol=1e-12)
    assert _canonical_xza_mod_2(4.0, 2.5, 1.37) == pytest.approx((0.0, 0.5, 0.0))
    actual = _canonical_xza_mod_2(1.0, 0.6, 0.2)
    np.testing.assert_allclose(actual, (1.0, 0.0, 0.5), atol=1e-12)

def test_qsc_r1_clifford_lookup_table_contains_exact_expected_32_canonical_elements_s1_19():
    params = _clifford_as_phasedzx_params()
    expected = {(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0), (0.0, 1.5, 0.0)}
    expected |= {(0.5, z, a) for z in (0.0, 0.5, 1.0, 1.5) for a in (0.0, 0.5, 1.0, 1.5)}
    expected |= {(1.0, 0.0, a) for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)}
    assert params == frozenset(expected)
    assert len(params) == 28
    assert _clifford_as_phasedzx_params() is params

def test_qsc_r1_clifford_detection_and_canonical_clifford_snap_quantitatively_s1_20():
    exact = PhasedXZGate(x_exponent=0.5, z_exponent=1.0, axis_phase_exponent=1.5)
    assert cirq.has_stabilizer_effect(exact)
    assert exact.canonical_clifford() is exact
    noisy = PhasedXZGate(x_exponent=0.500000001, z_exponent=0.999999999, axis_phase_exponent=1.500000001)
    assert cirq.has_stabilizer_effect(noisy)
    snapped = noisy.canonical_clifford()
    assert snapped is not None
    assert snapped.x_exponent == pytest.approx(0.5)
    assert snapped.z_exponent == pytest.approx(1.0)
    assert snapped.axis_phase_exponent == pytest.approx(1.5)
    overlap = abs(np.trace(cirq.unitary(noisy).conj().T @ cirq.unitary(snapped))) / 2
    assert overlap > 1 - 1e-14
    non_clifford = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.23)
    assert not cirq.has_stabilizer_effect(non_clifford)
    assert non_clifford.canonical_clifford() is None

def test_qsc_r1_parameterized_gate_has_no_stabilizer_effect_s1_21():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.0)
    assert not cirq.has_unitary(gate)
    assert not cirq.has_stabilizer_effect(gate)
    assert gate.canonical_clifford() is None

def test_qsc_r1_symbolic_value_equality_keeps_symbolic_parameters_distinct_s1_22():
    x = sympy.Symbol('x')
    y = sympy.Symbol('y')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.2)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.2)
    g3 = PhasedXZGate(x_exponent=y, z_exponent=0.3, axis_phase_exponent=0.2)
    assert g1 == g2
    assert g1 != g3

def test_qsc_r1_json_round_trip_preserves_parameters_and_complex_unitary_semantics_s1_23():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    text = cirq.to_json(gate)
    restored = cirq.read_json(json_text=text)
    assert restored == gate
    assert restored.x_exponent == pytest.approx(0.37)
    assert restored.z_exponent == pytest.approx(-0.41)
    assert restored.axis_phase_exponent == pytest.approx(0.23)
    np.testing.assert_allclose(cirq.unitary(restored), cirq.unitary(gate), rtol=1e-12, atol=1e-12)

def test_qsc_r1_repr_round_trip_and_string_preserve_parameters_s1_24():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    restored = eval(repr(gate), {'cirq': cirq})
    assert restored == gate
    assert 'PhXZ(' in str(gate)
    assert 'a=0.23' in str(gate)
    assert 'x=0.37' in str(gate)
    assert 'z=-0.41' in str(gate)

def test_qsc_r1_qid_shape_and_num_qubits_have_exact_single_qubit_contract_s1_25():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.23)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)

def test_qsc_r1_global_phase_free_matrix_action_matches_decomposition_on_density_matrix_s1_26():
    rng = np.random.default_rng(42)
    m = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = m @ m.conj().T
    rho /= np.trace(rho)
    gate = PhasedXZGate(x_exponent=0.73, z_exponent=-0.39, axis_phase_exponent=0.17)
    q = cirq.LineQubit(0)
    u = cirq.unitary(gate)
    v = cirq.unitary(cirq.Circuit(cirq.decompose_once(gate.on(q))))
    expected = u @ rho @ u.conj().T
    actual = v @ rho @ v.conj().T
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(actual), np.linalg.eigvalsh(rho), rtol=1e-12, atol=1e-12)

# === Segment 2 ===
import numpy as np
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r1_value_equality_is_periodic_but_phase_sensitive_off_period_s2_1():
    base = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    shifted = PhasedXZGate(x_exponent=2.37, z_exponent=1.59, axis_phase_exponent=2.23)
    different = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.31)
    assert base != different
    np.testing.assert_allclose(cirq.unitary(base), cirq.unitary(shifted), rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(cirq.unitary(base) - cirq.unitary(different)) > 0.05

def test_phased_xz_pauli_expansion_reads_every_coefficient_s2_2():
    x, z, a = (0.37, -0.41, 0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    identity = np.eye(2, dtype=complex)
    paulis = {'I': identity, 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

    def z_power(exponent):
        return np.diag([1, np.exp(1j * np.pi * exponent)])
    theta = np.pi * x / 2
    x_power = np.exp(1j * theta) * (np.cos(theta) * identity - 1j * np.sin(theta) * paulis['X'])
    reference = z_power(z) @ z_power(a) @ x_power @ z_power(-a)
    expansion = cirq.pauli_expansion(gate)
    reconstructed = np.zeros((2, 2), dtype=complex)
    for key in ('I', 'X', 'Y', 'Z'):
        coefficient = expansion[key]
        expected = np.trace(paulis[key] @ reference) / 2
        np.testing.assert_allclose(coefficient, expected, rtol=1e-12, atol=1e-12)
        assert abs(coefficient) > 0.0001
        reconstructed += coefficient * paulis[key]
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), reference, rtol=1e-12, atol=1e-12)

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_pauli_expansion_reads_every_key_with_exact_analytic_coefficients_s3_1():
    x = 0.37
    z = -0.41
    a = 0.23
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    expected = {'I': phase * np.cos(x_angle) * np.cos(z_angle), 'X': -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle), 'Y': -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle), 'Z': -1j * phase * np.cos(x_angle) * np.sin(z_angle)}
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    for key in ('I', 'X', 'Y', 'Z'):
        actual = expansion[key]
        np.testing.assert_allclose(actual, expected[key], rtol=1e-12, atol=1e-12)
        assert abs(actual) > 0.001

def test_qsc_r2_pauli_expansion_reconstructs_public_unitary_exactly_s3_2():
    x = 0.37
    z = 0.73
    a = -0.29
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    i2 = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = expansion['I'] * i2 + expansion['X'] * pauli_x + expansion['Y'] * pauli_y + expansion['Z'] * pauli_z
    actual_u = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, actual_u, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, actual_u @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_coefficients_match_trace_projection_oracle_s3_3():
    gate = PhasedXZGate(x_exponent=0.61, z_exponent=-0.34, axis_phase_exponent=0.27)
    expansion = cirq.pauli_expansion(gate)
    u = cirq.unitary(gate)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for key in ('I', 'X', 'Y', 'Z'):
        projected = np.trace(paulis[key].conj().T @ u) / 2
        np.testing.assert_allclose(expansion[key], projected, rtol=1e-12, atol=1e-12)
        assert abs(expansion[key]) > 0.001

def test_qsc_r2_unitary_matches_explicit_zxz_product_on_generic_parameters_s3_4():
    x = 0.37
    z = 0.73
    a = -0.29
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expected = cirq.unitary(cirq.Z ** (a + z)) @ cirq.unitary(cirq.X ** x) @ cirq.unitary(cirq.Z ** (-a))
    actual = cirq.unitary(gate)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(actual @ psi, expected @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_decomposition_matches_gate_on_phase_rich_state_s3_5():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.41, axis_phase_exponent=0.23)
    direct_u = cirq.unitary(gate)
    decomposed_ops = cirq.decompose_once(gate.on(q))
    decomposed_u = cirq.unitary(cirq.Circuit(decomposed_ops))
    np.testing.assert_allclose(decomposed_u, direct_u, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(decomposed_u @ psi, direct_u @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_inverse_is_exact_matrix_inverse_and_round_trips_complex_state_s3_6():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=-0.29)
    inverse_gate = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inverse_gate)
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    recovered = u_inv @ (u @ psi)
    np.testing.assert_allclose(recovered, psi, rtol=1e-12, atol=1e-12)

def test_qsc_r2_from_matrix_round_trip_for_generic_complex_single_qubit_unitary_s3_7():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = diag / np.abs(diag)
    generic_u = q * phases
    gate = PhasedXZGate.from_matrix(generic_u)
    recovered_u = cirq.unitary(gate)
    overlap = abs(np.trace(generic_u.conj().T @ recovered_u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-10)
    paulis = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    for p in paulis:
        expected = generic_u @ p @ generic_u.conj().T
        actual = recovered_u @ p @ recovered_u.conj().T
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_expansion_parameterized_gate_is_not_available_s3_8():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.31, axis_phase_exponent=-0.22)
    assert cirq.pauli_expansion(gate, default=None) is None
    resolved = cirq.resolve_parameters(gate, {'x': 0.47})
    expansion = cirq.pauli_expansion(resolved)
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    reconstructed = expansion['I'] * np.eye(2, dtype=complex) + expansion['X'] * np.array([[0, 1], [1, 0]], dtype=complex) + expansion['Y'] * np.array([[0, -1j], [1j, 0]], dtype=complex) + expansion['Z'] * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(reconstructed, cirq.unitary(resolved), rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_resolve_parameters_converts_numpy_real_x_exponent_to_builtin_float_s4_1():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': np.float64(0.37), 'z': 0.21, 'a': -0.43})
    resolved = cirq.resolve_parameters(gate, resolver, recursive=False)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    assert resolved.x_exponent == pytest.approx(0.37)
    assert resolved.z_exponent == pytest.approx(0.21)
    assert resolved.axis_phase_exponent == pytest.approx(-0.43)
    expected = PhasedXZGate(x_exponent=0.37, z_exponent=0.21, axis_phase_exponent=-0.43)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-12, atol=1e-12)

def test_qsc_r2_resolve_parameters_numpy_real_x_preserves_phase_rich_state_action_s4_2():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=-0.31, axis_phase_exponent=0.22)
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'x': np.float64(0.73)}), recursive=False)
    expected = PhasedXZGate(x_exponent=0.73, z_exponent=-0.31, axis_phase_exponent=0.22)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    actual_out = cirq.unitary(resolved) @ psi
    expected_out = cirq.unitary(expected) @ psi
    np.testing.assert_allclose(actual_out, expected_out, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual_out, actual_out), 1.0, atol=1e-12)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    assert resolved.x_exponent == pytest.approx(0.73)

def test_phased_xz_pauli_expansion_reads_and_matches_all_pauli_coefficients_s4_3():
    gate = PhasedXZGate(axis_phase_exponent=0.137, x_exponent=0.631, z_exponent=-0.284)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    paulis = {'I': np.array([[1, 0], [0, 1]], dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    unitary = cirq.unitary(gate)
    coefficients = {key: expansion[key] for key in ('I', 'X', 'Y', 'Z')}
    expected_coefficients = {key: np.trace(pauli @ unitary) / 2 for key, pauli in paulis.items()}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(coefficients[key], expected_coefficients[key], rtol=1e-12, atol=1e-12)
    reconstructed = sum((coefficients[key] * paulis[key] for key in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-12, atol=1e-12)
