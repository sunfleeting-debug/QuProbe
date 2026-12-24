# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.circuits import qasm_output
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _manual_z_pow(exponent):
    return np.diag([1.0, np.exp(1j * np.pi * exponent)])

def _manual_x_pow(exponent):
    angle = np.pi * exponent / 2
    phase = np.exp(1j * angle)
    return phase * np.array([[np.cos(angle), -1j * np.sin(angle)], [-1j * np.sin(angle), np.cos(angle)]], dtype=np.complex128)

def _manual_phased_xz_unitary(x_exponent, z_exponent, axis_phase_exponent):
    return _manual_z_pow(axis_phase_exponent + z_exponent) @ _manual_x_pow(x_exponent) @ _manual_z_pow(-axis_phase_exponent)

def test_constructor_properties_qubit_shape_and_with_z_exponent_s0_1():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=-0.75, axis_phase_exponent=0.125)
    assert gate.x_exponent == 0.25
    assert gate.z_exponent == -0.75
    assert gate.axis_phase_exponent == 0.125
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    changed = gate.with_z_exponent(sympy.Symbol('z'))
    assert changed.x_exponent == 0.25
    assert changed.axis_phase_exponent == 0.125
    assert changed.z_exponent == sympy.Symbol('z')
    assert gate.z_exponent == -0.75
    with pytest.raises(ValueError):
        gate.on(cirq.LineQubit(0), cirq.LineQubit(1))
    with pytest.raises(ValueError):
        gate.on(cirq.LineQid(0, dimension=3))

def test_unitary_matches_independent_formula_and_preserves_complex_states_s0_2():
    rng = np.random.default_rng(42)
    parameter_sets = [(0.0, 0.0, 0.0), (0.5, -0.3, 0.2), (-0.5, 0.7, -0.4), (1.5, -1.1, 1.3), (0.37, 0.23, -0.61), (-1.27, 2.2, 0.83)]
    for x_exponent, z_exponent, axis_phase_exponent in parameter_sets:
        gate = PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=axis_phase_exponent)
        actual = cirq.unitary(gate)
        expected = _manual_phased_xz_unitary(x_exponent, z_exponent, axis_phase_exponent)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12, rtol=1e-12)
        assert abs(abs(np.linalg.det(actual)) - 1.0) < 1e-12
        for _ in range(3):
            state = rng.normal(size=2) + 1j * rng.normal(size=2)
            state /= np.linalg.norm(state)
            result = actual @ state
            assert np.linalg.norm(result) == pytest.approx(1.0, abs=1e-12)
        composite_state = rng.normal(size=4) + 1j * rng.normal(size=4)
        composite_state /= np.linalg.norm(composite_state)
        composite_result = np.kron(actual, np.eye(2)) @ composite_state
        assert np.linalg.norm(composite_result) == pytest.approx(1.0, abs=1e-12)

def test_decomposition_has_expected_operations_and_exact_unitary_action_s0_3():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.16)
    decomposition = tuple(cirq.decompose_once(gate.on(q)))
    expected_operations = (cirq.Z(q) ** (-0.16), cirq.X(q) ** 0.37, cirq.Z(q) ** (-0.05))
    assert decomposition == expected_operations
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(decomposition)), cirq.unitary(gate), atol=1e-12, rtol=1e-12)

def test_from_zyz_exponents_and_angles_match_zyz_circuit_s0_4():
    q = cirq.LineQubit(0)
    parameter_sets = [(0.2, -0.4, 0.7), (-0.75, 0.5, 1.25), (1.1, -0.3, -0.6)]
    for z0, y, z1 in parameter_sets:
        from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
        from_angles = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
        assert from_exponents.x_exponent == y
        assert from_exponents.z_exponent == pytest.approx(z0 + z1, abs=1e-15)
        assert from_exponents.axis_phase_exponent == pytest.approx(-z0 + 0.5, abs=1e-15)
        assert from_angles.x_exponent == pytest.approx(y, abs=1e-15)
        assert from_angles.z_exponent == pytest.approx(z0 + z1, abs=1e-15)
        assert from_angles.axis_phase_exponent == pytest.approx(-z0 + 0.5, abs=1e-15)
        zyz_circuit = cirq.Circuit(cirq.Z(q) ** z0, cirq.Y(q) ** y, cirq.Z(q) ** z1)
        assert cirq.linalg.allclose_up_to_global_phase(cirq.unitary(from_exponents), cirq.unitary(zyz_circuit), atol=1e-12)
        assert cirq.linalg.allclose_up_to_global_phase(cirq.unitary(from_angles), cirq.unitary(zyz_circuit), atol=1e-12)

def test_from_matrix_reconstructs_known_and_random_unitaries_up_to_global_phase_s0_5():
    rng = np.random.default_rng(42)
    matrices = [np.eye(2, dtype=np.complex128), np.array([[0, 1], [1, 0]], dtype=np.complex128), np.array([[1, 0], [0, 1j]], dtype=np.complex128), np.exp(0.37j) * _manual_phased_xz_unitary(x_exponent=0.43, z_exponent=-0.72, axis_phase_exponent=0.19)]
    for _ in range(4):
        raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q_matrix, r_matrix = np.linalg.qr(raw)
        diagonal = np.diag(r_matrix)
        phases = diagonal / np.abs(diagonal)
        matrices.append(q_matrix @ np.diag(phases))
    for matrix in matrices:
        reconstructed = PhasedXZGate.from_matrix(matrix)
        reconstructed_matrix = cirq.unitary(reconstructed)
        assert cirq.linalg.allclose_up_to_global_phase(reconstructed_matrix, matrix, atol=1e-10)
        np.testing.assert_allclose(reconstructed_matrix.conj().T @ reconstructed_matrix, np.eye(2), atol=1e-12, rtol=1e-12)
        assert 0.0 <= reconstructed.x_exponent <= 1.0
        assert -1.0 <= reconstructed.z_exponent <= 1.0
        assert -1.0 <= reconstructed.axis_phase_exponent <= 1.0

def test_canonicalization_exercises_sign_period_and_special_x_branches_s0_6():
    cases = [(PhasedXZGate(x_exponent=-0.25, z_exponent=2.3, axis_phase_exponent=0.2), (0.25, 0.3, -0.8)), (PhasedXZGate(x_exponent=3.5, z_exponent=-1.4, axis_phase_exponent=0.3), (0.5, 0.6, -0.7)), (PhasedXZGate(x_exponent=-2.0, z_exponent=3.5, axis_phase_exponent=0.6), (0.0, -0.5, 0.0)), (PhasedXZGate(x_exponent=1.0, z_exponent=0.6, axis_phase_exponent=0.1), (1.0, 0.0, 0.4))]
    for gate, expected in cases:
        canonical = gate._canonical()
        assert canonical.x_exponent == pytest.approx(expected[0], abs=1e-12)
        assert canonical.z_exponent == pytest.approx(expected[1], abs=1e-12)
        assert canonical.axis_phase_exponent == pytest.approx(expected[2], abs=1e-12)
        assert cirq.linalg.allclose_up_to_global_phase(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-12)
    x, z, a = sympy.symbols('x z a')
    symbolic = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)._canonical()
    assert symbolic.x_exponent == x
    assert symbolic.z_exponent == z
    assert symbolic.axis_phase_exponent == a
    folded_symbolic_z = PhasedXZGate(x_exponent=1.0, z_exponent=z, axis_phase_exponent=0.25)._canonical()
    assert folded_symbolic_z.x_exponent == 1.0
    assert folded_symbolic_z.z_exponent == 0.0
    assert sympy.simplify(folded_symbolic_z.axis_phase_exponent - (z / 2 + 0.25)) == 0

def test_value_equality_periodicity_approximation_and_symbolic_behavior_s0_7():
    gate = PhasedXZGate(x_exponent=-0.25, z_exponent=0.5, axis_phase_exponent=0.25)
    canonical = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=-0.75)
    periodic = PhasedXZGate(x_exponent=2.25, z_exponent=2.5, axis_phase_exponent=1.25)
    assert gate == canonical
    assert canonical == periodic
    assert hash(gate) == hash(canonical) == hash(periodic)
    assert cirq.linalg.allclose_up_to_global_phase(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-12)
    perturbed = PhasedXZGate(x_exponent=0.25 + 1e-09, z_exponent=0.5 - 1e-09, axis_phase_exponent=-0.75 + 1e-09)
    assert canonical != perturbed
    assert cirq.approx_eq(canonical, perturbed, atol=1e-08)
    assert not cirq.approx_eq(canonical, perturbed, atol=1e-11)
    t = sympy.Symbol('t')
    symbolic = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.25)
    symbolic_shifted = PhasedXZGate(x_exponent=t + 2, z_exponent=0.5, axis_phase_exponent=0.25)
    assert symbolic != symbolic_shifted

def test_power_inverse_identity_and_unsupported_exponents_s0_8():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.16)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    assert inverse.x_exponent == -0.37
    assert inverse.z_exponent == 0.21
    assert inverse.axis_phase_exponent == pytest.approx(-0.05, abs=1e-15)
    assert cirq.inverse(gate) == inverse
    np.testing.assert_allclose(cirq.unitary(inverse) @ cirq.unitary(gate), np.eye(2), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate) @ cirq.unitary(inverse), np.eye(2), atol=1e-12, rtol=1e-12)
    with pytest.raises(TypeError):
        _ = gate ** 2

def test_parameterization_names_partial_and_recursive_resolution_s0_9():
    x, z, a, u = sympy.symbols('x z a u')
    gate = PhasedXZGate(x_exponent=x + 1, z_exponent=z, axis_phase_exponent=2 * a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(gate)
    assert gate._unitary_() is None
    partial = cirq.resolve_parameters(gate, {'z': -0.25})
    assert cirq.is_parameterized(partial)
    assert cirq.parameter_names(partial) == {'x', 'a'}
    assert partial.z_exponent == -0.25
    recursive_gate = PhasedXZGate(x_exponent=x + 1, z_exponent=u, axis_phase_exponent=2 * x)
    resolved = cirq.resolve_parameters(recursive_gate, cirq.ParamResolver({'x': u, 'u': 0.25}), recursive=True)
    assert not cirq.is_parameterized(resolved)
    assert resolved.x_exponent == pytest.approx(1.25, abs=1e-15)
    assert resolved.z_exponent == pytest.approx(0.25, abs=1e-15)
    assert resolved.axis_phase_exponent == pytest.approx(0.5, abs=1e-15)
    np.testing.assert_allclose(cirq.unitary(resolved), _manual_phased_xz_unitary(1.25, 0.25, 0.5), atol=1e-12, rtol=1e-12)

def test_parameter_resolution_converts_real_numbers_and_rejects_complex_values_s0_10():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': np.int64(1), 'z': np.int32(-2), 'a': np.float32(0.5)}), recursive=True)
    assert type(resolved.x_exponent) is float
    assert type(resolved.z_exponent) is float
    assert type(resolved.axis_phase_exponent) is float
    assert (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent) == (1.0, -2.0, 0.5)
    for parameter_name in ('x', 'z', 'a'):
        kwargs = {'x_exponent': 0.0, 'z_exponent': 0.0, 'axis_phase_exponent': 0.0}
        key = {'x': 'x_exponent', 'z': 'z_exponent', 'a': 'axis_phase_exponent'}[parameter_name]
        kwargs[key] = sympy.Symbol('t')
        parameterized_gate = PhasedXZGate(**kwargs)
        with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
            parameterized_gate._resolve_parameters_(cirq.ParamResolver({'t': 0.25 + 0.5j}), recursive=True)

def test_phase_by_changes_axis_and_matches_z_conjugation_s0_11():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.16)
    phase_turns = 0.125
    phased = cirq.phase_by(gate, phase_turns, 0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    assert phased.axis_phase_exponent == pytest.approx(0.41, abs=1e-15)
    conjugating_z = _manual_z_pow(2 * phase_turns)
    expected = conjugating_z @ cirq.unitary(gate) @ conjugating_z.conj().T
    np.testing.assert_allclose(cirq.unitary(phased), expected, atol=1e-12, rtol=1e-12)
    with pytest.raises(AssertionError):
        gate._phase_by_(phase_turns, 1)

def test_pauli_expansion_matches_trace_coefficients_and_reconstructs_unitary_s0_12():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.16)
    unitary = cirq.unitary(gate)
    expansion = cirq.pauli_expansion(gate)
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    reconstructed = np.zeros((2, 2), dtype=np.complex128)
    for name, pauli in paulis.items():
        expected_coefficient = np.trace(pauli.conj().T @ unitary) / 2
        assert expansion[name] == pytest.approx(expected_coefficient, abs=1e-12)
        reconstructed += expansion[name] * pauli
    np.testing.assert_allclose(reconstructed, unitary, atol=1e-12, rtol=1e-12)
    parameterized = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert parameterized._pauli_expansion_() is NotImplemented

def test_qasm_uses_expected_u_gate_parameter_mapping_s0_13():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=-0.375, axis_phase_exponent=0.125)
    args = cirq.QasmArgs(precision=10, version='2.0', qubit_id_map={q: 'q[0]'})
    actual = cirq.qasm(gate, args=args, qubits=(q,))
    expected_gate = qasm_output.QasmUGate(lmda=0.375, theta=0.25, phi=-0.75)
    expected = cirq.qasm(expected_gate, args=args, qubits=(q,))
    assert actual == expected
    assert actual.startswith('u3(')
    assert actual.endswith(' q[0];\n')

def test_string_repr_diagram_and_json_round_trip_s0_14():
    gate = PhasedXZGate(x_exponent=-0.25, z_exponent=1.5, axis_phase_exponent=0.125)
    expected_text = 'PhXZ(a=0.125,x=-0.25,z=1.5)'
    assert str(gate) == expected_text
    assert cirq.circuit_diagram_info(gate).wire_symbols == (expected_text,)
    expected_repr = 'cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=-0.25, z_exponent=1.5)'
    assert repr(gate) == expected_repr
    assert eval(repr(gate), {'cirq': cirq}) == gate
    assert gate._json_dict_() == {'axis_phase_exponent': 0.125, 'x_exponent': -0.25, 'z_exponent': 1.5}
    json_text = cirq.to_json(gate)
    restored = cirq.read_json(json_text=json_text)
    assert restored == gate
    assert restored.x_exponent == -0.25
    assert restored.z_exponent == 1.5
    assert restored.axis_phase_exponent == 0.125
    x, z, a = sympy.symbols('x z a')
    symbolic = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    restored_symbolic = eval(repr(symbolic), {'cirq': cirq, 'sympy': sympy})
    assert restored_symbolic == symbolic
    assert cirq.parameter_names(restored_symbolic) == {'x', 'z', 'a'}

def test_canonical_xza_mod_2_all_major_branches_s0_15():
    cases = [((-0.5, 2.5, -0.5), (0.5, 0.5, 0.5)), ((2.0, 3.0, 0.7), (0.0, 1.0, 0.0)), ((1.0, 0.5, 0.25), (1.0, 0.0, 0.5)), ((1.0, -0.5, 0.25), (1.0, 0.0, 0.0)), ((1.5, -0.5, 0.2), (0.5, 1.5, 1.2)), ((0.0, -3.5, 1.75), (0.0, 0.5, 0.0))]
    for inputs, expected in cases:
        assert _canonical_xza_mod_2(*inputs) == pytest.approx(expected, abs=1e-12)

def test_clifford_parameter_cache_and_all_listed_cliffords_s0_16():
    expected = {(0.0, z, 0.0) for z in (0.0, 0.5, 1.0, 1.5)}
    expected |= {(0.5, z, a) for z in (0.0, 0.5, 1.0, 1.5) for a in (0.0, 0.5, 1.0, 1.5)}
    expected |= {(1.0, 0.0, a) for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)}
    first = _clifford_as_phasedzx_params()
    second = _clifford_as_phasedzx_params()
    assert first is second
    assert first == frozenset(expected)
    assert len(first) == 28
    for x_exponent, z_exponent, axis_phase_exponent in expected:
        gate = PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=axis_phase_exponent)
        assert cirq.has_stabilizer_effect(gate)
        assert gate.canonical_clifford() is gate

def test_canonical_clifford_rounding_aliases_and_rejection_paths_s0_17():
    near_alias = PhasedXZGate(x_exponent=0.500000001, z_exponent=2.500000001, axis_phase_exponent=-1.499999999)
    assert cirq.has_stabilizer_effect(near_alias)
    canonical = near_alias.canonical_clifford()
    assert canonical == PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.5
    assert canonical.axis_phase_exponent == 0.5
    assert cirq.linalg.allclose_up_to_global_phase(cirq.unitary(near_alias), cirq.unitary(canonical), atol=2e-08)
    non_clifford = PhasedXZGate(x_exponent=0.25, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(non_clifford)
    assert non_clifford.canonical_clifford() is None
    outside_tolerance = PhasedXZGate(x_exponent=0.50000002, z_exponent=0.5, axis_phase_exponent=0.5)
    assert not cirq.has_stabilizer_effect(outside_tolerance)
    assert outside_tolerance.canonical_clifford() is None
    parameterized = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(parameterized)
    assert parameterized.canonical_clifford() is None
